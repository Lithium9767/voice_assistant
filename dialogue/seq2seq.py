"""CPU-friendly adapter for the course's GRU and Luong-dot Seq2Seq model."""

from __future__ import annotations

import json
import math
from pathlib import Path
from threading import Lock
from typing import Iterator, Sequence

import jieba
import torch
from torch import nn

from core.interfaces import Dialogue, TurnMessage

PAD, SOS, EOS, UNK = range(4)
SPECIAL_TOKENS = ("PAD", "SOS", "EOS", "UNK")
DEFAULT_CONFIG = {"hidden_size": 500, "encoder_layers": 2, "decoder_layers": 2, "dropout": 0.1}


def tokenize(text: str) -> list[str]:
    """Use the same full text segmentation for the raw corpus and live ASR."""
    return [word for word in jieba.cut(text.strip()) if word.strip()]


class Encoder(nn.Module):
    def __init__(self, embedding: nn.Embedding, hidden_size: int, layers: int, dropout: float):
        super().__init__()
        self.embedding = embedding
        self.hidden_size = hidden_size
        self.gru = nn.GRU(hidden_size, hidden_size, layers, bidirectional=True,
                          dropout=dropout if layers > 1 else 0)

    def forward(self, tokens: torch.Tensor, lengths: torch.Tensor):
        packed = nn.utils.rnn.pack_padded_sequence(self.embedding(tokens), lengths)
        packed_outputs, hidden = self.gru(packed)
        outputs, _ = nn.utils.rnn.pad_packed_sequence(packed_outputs)
        return outputs[..., :self.hidden_size] + outputs[..., self.hidden_size:], hidden


class Decoder(nn.Module):
    def __init__(self, embedding: nn.Embedding, hidden_size: int, layers: int, dropout: float):
        super().__init__()
        self.n_layers = layers
        self.embedding = embedding
        self.embedding_dropout = nn.Dropout(dropout)
        self.gru = nn.GRU(hidden_size, hidden_size, layers, dropout=dropout if layers > 1 else 0)
        self.concat = nn.Linear(2 * hidden_size, hidden_size)
        self.out = nn.Linear(hidden_size, embedding.num_embeddings)

    def forward(self, tokens: torch.Tensor, hidden: torch.Tensor, encoder_outputs: torch.Tensor):
        # Dot attention takes one query per decoder time step, independent of
        # other attention steps. In training the gold tokens are already known.
        outputs, hidden = self.gru(self.embedding_dropout(self.embedding(tokens)), hidden)
        queries = outputs.transpose(0, 1)
        keys = encoder_outputs.transpose(0, 1)
        weights = torch.bmm(queries, keys.transpose(1, 2)).softmax(dim=-1)
        context = torch.bmm(weights, keys).transpose(0, 1)
        logits = self.out(torch.tanh(self.concat(torch.cat((outputs, context), dim=-1))))
        return logits, hidden


def make_model(vocab_size: int, config: dict):
    embedding = nn.Embedding(vocab_size, config["hidden_size"])
    encoder = Encoder(embedding, config["hidden_size"], config["encoder_layers"], config["dropout"])
    decoder = Decoder(embedding, config["hidden_size"], config["decoder_layers"], config["dropout"])
    return encoder, decoder


class Seq2SeqDialogue(Dialogue):
    """Stream course-model tokens, with optional beam search and cancellation.

    The corpus contains single-turn pairs, so this backend uses the current
    user message. A multi-turn backend can use the same Dialogue interface.
    """

    def __init__(self, checkpoint_path: str | Path, vocab_path: str | Path | None = None,
                 device: str = "cpu", *, beam_width: int = 1, repetition_penalty: float = 1.18):
        if beam_width < 1:
            raise ValueError("beam_width must be at least 1")
        if not math.isfinite(repetition_penalty) or repetition_penalty < 1:
            raise ValueError("repetition_penalty must be finite and at least 1")
        checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
        self.vocabulary = checkpoint["vocabulary"]
        if vocab_path is not None:
            external = json.loads(Path(vocab_path).read_text(encoding="utf-8"))
            if external != self.vocabulary:
                raise ValueError("Vocabulary does not match the checkpoint")
        self.tokens = self.vocabulary["tokens"]
        self.word_ids = {word: index for index, word in enumerate(self.tokens)}
        self.max_tokens = checkpoint["max_tokens"]
        self.device = torch.device(device)
        self.encoder, self.decoder = make_model(len(self.tokens), checkpoint["config"])
        self.encoder.load_state_dict(checkpoint["en"])
        self.decoder.load_state_dict(checkpoint["de"])
        self.encoder.to(self.device).eval()
        self.decoder.to(self.device).eval()
        self.beam_width = beam_width
        self.repetition_penalty = repetition_penalty
        self._lock = Lock()
        self._generation = 0

    def cancel(self) -> None:
        with self._lock:
            self._generation += 1

    def stream(self, history: Sequence[TurnMessage], text: str) -> Iterator[str]:
        # Reserve the generation here, before the caller's first next().
        with self._lock:
            self._generation += 1
            generation = self._generation
        return self._generate(text, generation)

    def _generate(self, text: str, generation: int) -> Iterator[str]:
        def cancelled() -> bool:
            with self._lock:
                return generation != self._generation

        if cancelled() or not text.strip():
            return
        tokens = tokenize(text)[:self.max_tokens - 1]
        ids = [self.word_ids.get(word, UNK) for word in tokens]
        if not ids or all(token == UNK for token in ids):
            if not cancelled():
                yield "我没听明白，能换个说法吗？"
            return
        ids.append(EOS)
        inputs = torch.tensor(ids, device=self.device).unsqueeze(1)
        with torch.inference_mode():
            lengths = torch.tensor([len(ids)], device="cpu")
            encoder_outputs, hidden = self.encoder(inputs, lengths)
            hidden = hidden[:self.decoder.n_layers].contiguous()

        if self.beam_width > 1:
            from .beam_search import beam_decode

            def step(input_ids: torch.Tensor, state: torch.Tensor):
                context = encoder_outputs.expand(-1, input_ids.size(1), -1)
                logits, next_state = self.decoder(input_ids, state, context)
                log_probs = logits.squeeze(0).log_softmax(dim=-1)
                log_probs[:, UNK] = -math.inf
                return log_probs, next_state

            with torch.inference_mode():
                result = beam_decode(step, hidden, beam_width=self.beam_width,
                                     repetition_penalty=self.repetition_penalty,
                                     max_tokens=self.max_tokens, cancelled=cancelled)
            for token in result:
                if cancelled():
                    return
                yield self.tokens[token]
            return

        decoder_input = torch.full((1, 1), SOS, device=self.device)
        for _ in range(self.max_tokens):
            if cancelled():
                return
            with torch.inference_mode():
                logits, hidden = self.decoder(decoder_input, hidden, encoder_outputs)
                decoder_input = logits.argmax(dim=-1)
                token = decoder_input.item()
            if cancelled() or token == EOS:
                return
            if token not in (PAD, SOS, UNK):
                yield self.tokens[token]
