"""成员 1：基于 sherpa-onnx 的真实 Silero VAD、Zipformer 流式中文 ASR 与麦克风/WAV 采集源。"""

from __future__ import annotations

import glob
import os
import queue
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np
import sherpa_onnx
import soundfile as sf

from core.interfaces import ASR, AudioSource, FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE, VAD


def _find_one(pattern: str) -> str:
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"Model file not found for pattern: {pattern}")
    return hits[0]


def _resample_to_16k_int16(samples: np.ndarray, orig_sr: int) -> np.ndarray:
    if samples.ndim > 1:
        samples = samples[:, 0]
    if samples.dtype != np.float32:
        if np.issubdtype(samples.dtype, np.integer):
            samples = samples.astype(np.float32) / 32768.0
        else:
            samples = samples.astype(np.float32)
    if orig_sr != SAMPLE_RATE:
        n_out = int(round(len(samples) * SAMPLE_RATE / float(orig_sr)))
        x_old = np.linspace(0.0, 1.0, len(samples), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_out, endpoint=False)
        samples = np.interp(x_new, x_old, samples).astype(np.float32)
    samples = np.clip(samples, -1.0, 1.0)
    return (samples * 32767.0).astype(np.int16)


class SileroVAD(VAD):
    """基于 sherpa-onnx 的轻量 Silero VAD（1 线程，Pi 4 实测 RTF=0.042）。"""

    WINDOW_SAMPLES = 512  # 32ms @ 16kHz (Silero VAD 原生窗口)

    def __init__(self, model_path: str, threshold: float = 0.5, num_threads: int = 1):
        cfg = sherpa_onnx.VadModelConfig()
        cfg.silero_vad.model = model_path
        cfg.silero_vad.threshold = threshold
        cfg.silero_vad.min_silence_duration = 0.25
        cfg.silero_vad.min_speech_duration = 0.08
        cfg.sample_rate = SAMPLE_RATE
        cfg.num_threads = num_threads
        self._vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=10)
        self._buf = np.zeros(0, dtype=np.float32)
        self._last_prob = 0.0

    def is_speech(self, frame: np.ndarray) -> float:
        f32 = frame.astype(np.float32) / 32768.0
        self._buf = np.concatenate([self._buf, f32])
        while len(self._buf) >= self.WINDOW_SAMPLES:
            chunk = self._buf[: self.WINDOW_SAMPLES]
            self._buf = self._buf[self.WINDOW_SAMPLES :]
            self._vad.accept_waveform(chunk)
            self._last_prob = 0.95 if self._vad.is_speech_detected() else 0.05
            # 及时清空已完成片段，避免长时间运行累积内存
            while not self._vad.empty():
                self._vad.pop()
        return self._last_prob

    def reset(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)
        self._last_prob = 0.0
        self._vad.reset()


class SherpaStreamingASR(ASR):
    """基于 sherpa-onnx Zipformer-zh-14M (int8) 的真实流式中文 ASR（Pi 4 实测 2 线程 RTF=0.141）。"""

    def __init__(
        self,
        model_dir: str,
        num_threads: int = 2,
        rule1_min_trailing_silence: float = 1.4,
        rule2_min_trailing_silence: float = 0.7,
        rule3_min_utterance_length: float = 15.0,
    ):
        encoder = _find_one(os.path.join(model_dir, "encoder*int8*.onnx"))
        decoder = _find_one(os.path.join(model_dir, "decoder*.onnx"))
        joiner = _find_one(os.path.join(model_dir, "joiner*int8*.onnx"))
        tokens = _find_one(os.path.join(model_dir, "tokens.txt"))

        self._rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=tokens,
            encoder=encoder,
            decoder=decoder,
            joiner=joiner,
            num_threads=num_threads,
            sample_rate=SAMPLE_RATE,
            feature_dim=80,
            enable_endpoint_detection=True,
            rule1_min_trailing_silence=rule1_min_trailing_silence,
            rule2_min_trailing_silence=rule2_min_trailing_silence,
            rule3_min_utterance_length=rule3_min_utterance_length,
            decoding_method="greedy_search",
            provider="cpu",
        )
        self._stream = self._rec.create_stream()

    def feed(self, frame: np.ndarray) -> None:
        f32 = frame.astype(np.float32) / 32768.0
        self._stream.accept_waveform(SAMPLE_RATE, f32)
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)

    def partial(self) -> str:
        return self._rec.get_result(self._stream).strip()

    def endpoint(self) -> bool:
        if self._rec.is_endpoint(self._stream):
            return len(self.partial()) > 0
        return False

    def final(self) -> str:
        # 补少量尾静音，把流式编码器尾部残留字符吐干净
        tail = np.zeros(int(0.25 * SAMPLE_RATE), dtype=np.float32)
        self._stream.accept_waveform(SAMPLE_RATE, tail)
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)
        return self._rec.get_result(self._stream).strip()

    def reset(self) -> None:
        self._rec.reset(self._stream)


class TimelineWavMic(AudioSource):
    """按时间轴回放真实 WAV 语音片段（支持零麦克风测试真实全链路 + 真实中途插话打断）。"""

    def __init__(
        self,
        clips: Sequence[Tuple[float, np.ndarray, int]],
        total_sec: float,
        realtime: bool = True,
    ):
        """clips: list of (start_sec, samples, sample_rate)"""
        self.realtime = realtime
        total_samples = int(round(total_sec * SAMPLE_RATE))
        buf = np.zeros(total_samples, dtype=np.int32)
        for start_sec, samples, sr in clips:
            pcm = _resample_to_16k_int16(samples, sr)
            s = int(round(start_sec * SAMPLE_RATE))
            e = min(total_samples, s + len(pcm))
            if e > s:
                buf[s:e] += pcm[: e - s].astype(np.int32)
        self._pcm = np.clip(buf, -32768, 32767).astype(np.int16)
        self._pos = 0
        self._t_next: Optional[float] = None

    @classmethod
    def from_wav_paths(
        cls,
        items: Sequence[Tuple[float, str]],
        total_sec: float,
        realtime: bool = True,
    ) -> "TimelineWavMic":
        clips: List[Tuple[float, np.ndarray, int]] = []
        for start_sec, path in items:
            wav, sr = sf.read(path, dtype="float32")
            clips.append((start_sec, wav, sr))
        return cls(clips, total_sec=total_sec, realtime=realtime)

    def read(self) -> Optional[np.ndarray]:
        if self._pos + FRAME_SAMPLES > len(self._pcm):
            return None
        if self.realtime:
            now = time.perf_counter()
            if self._t_next is None:
                self._t_next = now
            else:
                sleep_s = self._t_next - now
                if sleep_s > 0:
                    time.sleep(sleep_s)
            self._t_next += FRAME_MS / 1000.0
        frame = self._pcm[self._pos : self._pos + FRAME_SAMPLES]
        self._pos += FRAME_SAMPLES
        return frame


class SoundDeviceMic(AudioSource):
    """实机麦克风采集（通过 PipeWire / PortAudio，16kHz 单声道 int16，20ms 一帧）。"""

    def __init__(self, device: int | str | None = None):
        import sounddevice as sd

        self._q: queue.Queue[np.ndarray] = queue.Queue(maxsize=200)
        self._closed = False

        def _cb(indata, frames, time_info, status):
            if self._closed:
                return
            try:
                self._q.put_nowait(indata[:, 0].copy())
            except queue.Full:
                pass

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME_SAMPLES,
            device=device,
            callback=_cb,
        )
        self._stream.start()

    def read(self) -> Optional[np.ndarray]:
        if self._closed:
            return None
        try:
            return self._q.get(timeout=1.0)
        except queue.Empty:
            return np.zeros(FRAME_SAMPLES, dtype=np.int16)

    def close(self) -> None:
        if not self._closed:
            self._closed = True
            self._stream.stop()
            self._stream.close()
