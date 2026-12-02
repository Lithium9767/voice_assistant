"""成员 2：基于 sherpa-onnx VITS aishell3 的快速中文 TTS 与播放队列（实机 / 离线录音双模）。"""

from __future__ import annotations

import glob
import os
import queue
import threading
import time
from typing import Callable, Iterator, List, Optional

import numpy as np
import sherpa_onnx
import soundfile as sf

from core.interfaces import Player, TTS


def _find_one(pattern: str) -> str:
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"TTS file not found for pattern: {pattern}")
    return hits[0]


class _SherpaTTS(TTS):
    def __init__(self, cfg, default_sid: int, speed: float):
        self._tts = sherpa_onnx.OfflineTts(cfg)
        self._sr = int(self._tts.sample_rate)
        self.default_sid = default_sid
        self.speed = speed
        self._cancel = threading.Event()
        self._generation_lock = threading.Lock()
        self._generation = 0

    @property
    def sample_rate(self) -> int:
        return self._sr

    def warmup(self, text: str = "你好") -> None:
        text = text.strip()
        if text:
            self._tts.generate(text, sid=self.default_sid, speed=self.speed)

    def synth(self, sentence: str, sid: int = -1) -> Iterator[np.ndarray]:
        # A cancelled worker may still be returning from sherpa's blocking
        # ``generate`` call when the next turn starts.  A generation token
        # prevents that stale worker from emitting audio after a new turn has
        # reset the shared cancellation event.
        with self._generation_lock:
            self._generation += 1
            generation = self._generation
            self._cancel.clear()

        def cancelled() -> bool:
            with self._generation_lock:
                stale = generation != self._generation
            return stale or self._cancel.is_set()

        text = sentence.strip()
        if not text or cancelled():
            return
        spk = self.default_sid if sid < 0 else sid
        audio = self._tts.generate(text, sid=spk, speed=self.speed)
        if cancelled() or len(audio.samples) == 0:
            return
        samples = np.asarray(audio.samples, dtype=np.float32)
        # 按 100ms 切块送入播放队列，保证打断时句内也能立刻停播
        chunk_len = max(1, int(self._sr * 0.10))
        for i in range(0, len(samples), chunk_len):
            if cancelled():
                return
            yield samples[i : i + chunk_len]

    def cancel(self) -> None:
        with self._generation_lock:
            self._generation += 1
            self._cancel.set()


class SherpaVitsTTS(_SherpaTTS):
    """基于 vits-icefall-zh-aishell3 的快速中文合成（Pi 4 实测 4 线程 RTF=0.227，短首块 0.38s）。"""

    def __init__(self, model_dir: str, num_threads: int = 4, default_sid: int = 21, speed: float = 1.0):
        model = _find_one(os.path.join(model_dir, "*.onnx"))
        lexicon = _find_one(os.path.join(model_dir, "lexicon.txt"))
        tokens = _find_one(os.path.join(model_dir, "tokens.txt"))

        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                vits=sherpa_onnx.OfflineTtsVitsModelConfig(
                    model=model,
                    lexicon=lexicon,
                    tokens=tokens,
                ),
                provider="cpu",
                num_threads=num_threads,
            ),
            max_num_sentences=1,
        )
        super().__init__(cfg, default_sid, speed)


class SherpaMatchaTTS(_SherpaTTS):
    """Chinese single-speaker Matcha-Baker with the 22.05 kHz Vocos vocoder."""

    MODEL_FILES = ("model-steps-3.onnx", "vocos-22khz-univ.onnx", "lexicon.txt", "tokens.txt")

    def __init__(self, model_dir, num_threads: int = 4, speed: float = 1.0):
        acoustic_model, vocoder, lexicon, tokens = (
            os.path.join(model_dir, name) for name in self.MODEL_FILES
        )
        cfg = sherpa_onnx.OfflineTtsConfig(
            model=sherpa_onnx.OfflineTtsModelConfig(
                matcha=sherpa_onnx.OfflineTtsMatchaModelConfig(
                    acoustic_model=acoustic_model, vocoder=vocoder, lexicon=lexicon, tokens=tokens,
                ),
                provider="cpu",
                num_threads=num_threads,
            ),
            max_num_sentences=1,
        )
        super().__init__(cfg, default_sid=0, speed=speed)


class SoundDevicePlayer(Player):
    """实机低延迟音频播放队列（经 PipeWire 输出，支持打断瞬间 flush 停播）。"""

    def __init__(self, sample_rate: int, device: int | str | None = None):
        import sounddevice as sd

        self._sd = sd
        self.sample_rate = sample_rate
        self.device = device
        self._q: queue.Queue = queue.Queue()
        self._cb: Optional[Callable[[int, str], None]] = None
        self._flush_event = threading.Event()
        self._stop_event = threading.Event()
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._stream = sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            blocksize=int(sample_rate * 0.02),
            device=device,
        )
        self._stream.start()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def on_sentence_done(self, cb: Callable[[int, str], None]) -> None:
        self._cb = cb

    def play(self, chunk: np.ndarray, sentence_id: int | None = None, sentence_text: str = "") -> None:
        self._idle_event.clear()
        self._flush_event.clear()
        self._q.put(("chunk", chunk.astype(np.float32), sentence_id, sentence_text))

    def mark_sentence_end(self, sentence_id: int, sentence_text: str) -> None:
        self._idle_event.clear()
        self._q.put(("end", None, sentence_id, sentence_text))

    def flush(self) -> None:
        self._flush_event.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._idle_event.set()

    def wait_idle(self, timeout: float | None = None) -> None:
        self._idle_event.wait(timeout=timeout)

    def close(self) -> None:
        self._stop_event.set()
        self.flush()
        self._q.put(("quit", None, None, ""))
        self._thread.join(timeout=2.0)
        self._stream.stop()
        self._stream.close()

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                kind, payload, sid, stext = self._q.get(timeout=0.05)
            except queue.Empty:
                if self._q.empty():
                    self._idle_event.set()
                continue
            if kind == "quit":
                break
            if kind == "chunk":
                if self._flush_event.is_set():
                    continue
                self._stream.write(payload.reshape(-1, 1))
            elif kind == "end":
                if not self._flush_event.is_set() and self._cb is not None:
                    self._cb(sid, stext)
                if self._q.empty():
                    self._idle_event.set()


class OfflineRecordingPlayer(Player):
    """无音箱离线实测播放器：按真实时长模拟播放、支持瞬间 flush()，并将实际播出的语音保存为 WAV。"""

    def __init__(self, sample_rate: int, save_wav_path: str | None = None):
        self.sample_rate = sample_rate
        self.save_wav_path = save_wav_path
        self._recorded: List[np.ndarray] = []
        self._q: queue.Queue = queue.Queue()
        self._cb: Optional[Callable[[int, str], None]] = None
        self._flush_event = threading.Event()
        self._stop_event = threading.Event()
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def on_sentence_done(self, cb: Callable[[int, str], None]) -> None:
        self._cb = cb

    def play(self, chunk: np.ndarray, sentence_id: int | None = None, sentence_text: str = "") -> None:
        self._idle_event.clear()
        self._flush_event.clear()
        self._q.put(("chunk", chunk.astype(np.float32), sentence_id, sentence_text))

    def mark_sentence_end(self, sentence_id: int, sentence_text: str) -> None:
        self._idle_event.clear()
        self._q.put(("end", None, sentence_id, sentence_text))

    def flush(self) -> None:
        self._flush_event.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._idle_event.set()

    def wait_idle(self, timeout: float | None = None) -> None:
        self._idle_event.wait(timeout=timeout)

    def close(self) -> None:
        self._stop_event.set()
        self.flush()
        self._q.put(("quit", None, None, ""))
        self._thread.join(timeout=2.0)
        if self.save_wav_path and self._recorded:
            parent = os.path.dirname(self.save_wav_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            full = np.concatenate(self._recorded)
            sf.write(self.save_wav_path, full, self.sample_rate)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                kind, payload, sid, stext = self._q.get(timeout=0.05)
            except queue.Empty:
                if self._q.empty():
                    self._idle_event.set()
                continue
            if kind == "quit":
                break
            if kind == "chunk":
                if self._flush_event.is_set():
                    continue
                played = 0
                step = max(1, int(self.sample_rate * 0.01))
                while played < len(payload):
                    if self._flush_event.is_set() or self._stop_event.is_set():
                        break
                    current = min(step, len(payload) - played)
                    time.sleep(current / float(self.sample_rate))
                    if self._flush_event.is_set() or self._stop_event.is_set():
                        break
                    played += current
                if played:
                    self._recorded.append(payload[:played].copy())
            elif kind == "end":
                if not self._flush_event.is_set() and self._cb is not None:
                    self._cb(sid, stext)
                if self._q.empty():
                    self._idle_event.set()
