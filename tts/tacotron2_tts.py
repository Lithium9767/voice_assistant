"""CUDA Tacotron2 baseline adapter for the project's TTS interface.

The teacher repository is kept outside this project.  Pass its directory and
checkpoint explicitly when constructing :class:`Tacotron2TTS` so the adapter
does not depend on a machine-specific path.
"""

from __future__ import annotations

import argparse
import os
import sys
import threading
from pathlib import Path
from typing import Iterator

import numpy as np
import torch

from core.interfaces import TTS


class Tacotron2TTS(TTS):
    """Teacher Tacotron2 inference running the acoustic model on CUDA."""

    def __init__(
        self,
        repo_dir: str | os.PathLike[str],
        checkpoint_path: str | os.PathLike[str],
        *,
        speaker_id: int = 0,
        speaker_num: int = 1,
        decoder_rnn_dim: int = 1024,
        decoder_n_lstms: int = 2,
        max_decoder_steps: int = 1000,
        griffin_lim_iters: int = 50,
        chunk_ms: int = 100,
    ) -> None:
        if not torch.cuda.is_available():
            raise RuntimeError("Tacotron2TTS requires a CUDA-capable PyTorch installation")
        if chunk_ms <= 0:
            raise ValueError("chunk_ms must be positive")
        if griffin_lim_iters < 1:
            raise ValueError("griffin_lim_iters must be positive")

        self.repo_dir = Path(repo_dir).resolve()
        self.checkpoint_path = Path(checkpoint_path).resolve()
        if not self.repo_dir.is_dir():
            raise FileNotFoundError(f"Tacotron2 repository not found: {self.repo_dir}")
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Tacotron2 checkpoint not found: {self.checkpoint_path}")
        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))

        from tacotron2.loader import get_tacotron2_model, parse_tacotron2_args
        from train import parse_training_args

        parser = argparse.ArgumentParser()
        parser = parse_training_args(parser)
        parser = parse_tacotron2_args(parser, add_help=False)
        args = parser.parse_args(
            [
                "-o",
                str(self.repo_dir / "outputs"),
                "--decoder-rnn-dim",
                str(decoder_rnn_dim),
                "--decoder-n-lstms",
                str(decoder_n_lstms),
                "--max-decoder-steps",
                str(max_decoder_steps),
            ]
        )
        if speaker_num < 1:
            raise ValueError("speaker_num must be positive")
        if speaker_id < 0 or speaker_id >= speaker_num:
            raise ValueError("speaker_id must be in [0, speaker_num)")

        self._device = torch.device("cuda")
        self._speaker_id = speaker_id
        self._griffin_lim_iters = griffin_lim_iters
        self._chunk_ms = chunk_ms
        self._cancel = threading.Event()
        self._model = get_tacotron2_model(args, speaker_num, is_training=False)
        self._model.restore_checkpoint(str(self.checkpoint_path))
        self._model = self._model.to(self._device).eval()
        self._sample_rate = int(args.sampling_rate)

        from common.layers import TacotronSTFT

        self._stft_args = (
            args.filter_length,
            args.hop_length,
            args.win_length,
            args.n_mel_channels,
            args.sampling_rate,
            args.mel_fmin,
            args.mel_fmax,
        )
        # Griffin-Lim is kept on CPU because the teacher implementation uses
        # scipy's de-emphasis filter.  The Tacotron acoustic model stays on GPU.
        self._stft = TacotronSTFT(*self._stft_args)

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def _phoneme_text(self, sentence: str) -> str:
        from pypinyin import Style, lazy_pinyin

        tokens = lazy_pinyin(sentence.strip(), style=Style.TONE3)
        output: list[str] = []
        for token in tokens:
            if token in {"，", ",", "、", "；", ";", "：", ":"}:
                output.append("#1")
            elif token in {"。", "！", "!", "？", "?", "…"}:
                output.extend(["#3", "."])
            else:
                output.append(token)
        if not output or output[-1] != ".":
            output.extend(["#3", "."])
        return " ".join(output)

    def _sequence(self, sentence: str) -> torch.Tensor:
        from tacotron2.text import text_to_sequence

        phoneme_text = self._phoneme_text(sentence)
        sequence = text_to_sequence(phoneme_text, self._speaker_id, ["basic_cleaners"])
        if not sequence:
            raise ValueError("Tacotron2 received an empty sentence")
        return torch.tensor([sequence], dtype=torch.long, device=self._device)

    def _griffin_lim(self, mel: torch.Tensor) -> np.ndarray:
        from common.audio_processing import griffin_lim

        mel_cpu = mel.detach().float().cpu()
        magnitudes = self._stft.inv_mel_spectrogram(mel_cpu)
        waveform = griffin_lim(
            magnitudes,
            self._stft.stft_fn,
            n_iters=self._griffin_lim_iters,
        )
        return np.asarray(waveform, dtype=np.float32)

    def synth(self, sentence: str, sid: int = -1) -> Iterator[np.ndarray]:
        del sid  # The baseline checkpoint is single-speaker.
        self._cancel.clear()
        sequence = self._sequence(sentence)
        lengths = torch.tensor([sequence.shape[1]], dtype=torch.int32, device=self._device)
        with torch.inference_mode():
            outputs = self._model.infer(sequence, lengths)
        if self._cancel.is_set():
            return

        mel_lengths = int(outputs[4][0].detach().cpu().item())
        mel = outputs[1][0, :, :mel_lengths]
        waveform = self._griffin_lim(mel)
        chunk_len = max(1, int(self.sample_rate * self._chunk_ms / 1000))
        for start in range(0, len(waveform), chunk_len):
            if self._cancel.is_set():
                return
            yield waveform[start : start + chunk_len]

    def cancel(self) -> None:
        self._cancel.set()
