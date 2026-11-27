"""Inference-only adapter for the course Tacotron2 model and the D4 checkpoint."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import sys
import threading
from typing import Iterator

import numpy as np
import torch

from core.interfaces import TTS


class Tacotron2TTS(TTS):
    def __init__(
        self,
        repo_dir: str | os.PathLike[str],
        checkpoint_path: str | os.PathLike[str],
        *,
        device: str = "auto",
        speaker_id: int = 0,
        speaker_num: int = 1,
        decoder_rnn_dim: int = 1024,
        decoder_n_lstms: int = 2,
        max_decoder_steps: int = 1000,
        griffin_lim_iters: int = 50,
        chunk_ms: int = 100,
    ) -> None:
        if chunk_ms <= 0 or griffin_lim_iters < 1:
            raise ValueError("chunk_ms and griffin_lim_iters must be positive")
        if speaker_num < 1 or not 0 <= speaker_id < speaker_num:
            raise ValueError("speaker_id must be in [0, speaker_num)")
        self.repo_dir = Path(repo_dir).expanduser().resolve()
        self.checkpoint_path = Path(checkpoint_path).expanduser().resolve()
        if not (self.repo_dir / "tacotron2" / "loader.py").is_file():
            raise FileNotFoundError(f"Teacher Tacotron2 source not found: {self.repo_dir}")
        if not self.checkpoint_path.is_file():
            raise FileNotFoundError(f"Tacotron2 checkpoint not found: {self.checkpoint_path}")

        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self._device = torch.device(device)
        if self._device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("CUDA is unavailable; use device='cpu' or 'auto'")
        if str(self.repo_dir) not in sys.path:
            sys.path.insert(0, str(self.repo_dir))

        import librosa
        from tacotron2 import loader

        # The teacher parser assigns an argparse group to its global symbols variable.
        teacher_symbols = loader.symbols
        try:
            parser = loader.parse_tacotron2_args(argparse.ArgumentParser(add_help=False))
        finally:
            loader.symbols = teacher_symbols
        args = parser.parse_args([
            "--decoder-rnn-dim", str(decoder_rnn_dim),
            "--decoder-n-lstms", str(decoder_n_lstms),
            "--max-decoder-steps", str(max_decoder_steps),
        ])

        self._speaker_id = speaker_id
        self._griffin_lim_iters = griffin_lim_iters
        self._chunk_ms = chunk_ms
        self._cancel = threading.Event()
        self._cancel_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._model = loader.get_tacotron2_model(args, speaker_num, is_training=False).to(self._device).eval()
        checkpoint = torch.load(self.checkpoint_path, map_location=self._device, weights_only=True)
        state = {key.removeprefix("module."): value for key, value in checkpoint["model"].items()}
        self._model.load_state_dict(state)

        # Fixed signal parameters used by the teacher checkpoint.
        self._sample_rate = 22050
        self._fft_length = 1024
        self._hop_length = 256
        self._win_length = 1024
        mel_basis = librosa.filters.mel(
            sr=self._sample_rate, n_fft=self._fft_length, n_mels=args.n_mel_channels, fmin=50.0, fmax=7600.0
        )
        self._inverse_mel = np.linalg.pinv(mel_basis)

    @property
    def sample_rate(self) -> int:
        return self._sample_rate

    def synth(self, sentence: str, sid: int = -1) -> Iterator[np.ndarray]:
        del sid  # The teacher speaker is selected when the checkpoint is constructed.
        with self._cancel_lock:
            self._cancel.set()
            self._cancel = cancelled = threading.Event()
        return self._synthesize(sentence, cancelled)

    def _synthesize(self, sentence: str, cancelled: threading.Event) -> Iterator[np.ndarray]:
        import librosa
        from common.utils import de_emphasize
        from tacotron2.text import text_to_sequence

        from tts.prosody import text_to_tacotron_phonemes

        phonemes = text_to_tacotron_phonemes(sentence)
        if not phonemes or cancelled.is_set():
            return
        ids = text_to_sequence(phonemes, self._speaker_id, ["basic_cleaners"])
        if not ids:
            return
        sequence = torch.tensor([ids], dtype=torch.long, device=self._device)
        lengths = torch.tensor([len(ids)], dtype=torch.int32, device=self._device)
        with self._model_lock, torch.inference_mode():
            if cancelled.is_set():
                return
            output = self._model.infer(sequence, lengths)
            mel_frames = int(output[4][0].item())
            mel = output[1][0, :, :mel_frames].float().cpu().numpy()

        if cancelled.is_set() or mel_frames == 0:
            return
        magnitude = np.maximum(self._inverse_mel @ np.exp(mel), 1e-10)
        waveform = librosa.griffinlim(
            magnitude ** 1.5,
            n_iter=self._griffin_lim_iters,
            n_fft=self._fft_length,
            hop_length=self._hop_length,
            win_length=self._win_length,
        )
        waveform = de_emphasize(waveform).astype(np.float32)
        chunk_length = max(1, self.sample_rate * self._chunk_ms // 1000)
        for start in range(0, len(waveform), chunk_length):
            if cancelled.is_set():
                return
            yield waveform[start : start + chunk_length]

    def cancel(self) -> None:
        with self._cancel_lock:
            self._cancel.set()
