"""成员 1：基于 sherpa-onnx 的真实 Silero VAD（支持连续概率）、多模型流式中文 ASR 与麦克风/WAV 采集源。"""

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


def _find_onnx(model_dir: str, prefix: str, prefer_int8: bool = True) -> str:
    """Resolve an ONNX model file in model_dir, supporting both int8 and fp32 variants."""
    all_hits = sorted(glob.glob(os.path.join(model_dir, f"{prefix}*.onnx")))
    if not all_hits:
        raise FileNotFoundError(f"No {prefix}*.onnx found in {model_dir}")
    int8_hits = [p for p in all_hits if "int8" in os.path.basename(p).lower()]
    fp32_hits = [p for p in all_hits if "int8" not in os.path.basename(p).lower()]
    if prefer_int8:
        return int8_hits[0] if int8_hits else all_hits[0]
    return fp32_hits[0] if fp32_hits else all_hits[0]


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
    """基于 Silero VAD 的轻量人声检测（1 线程，Pi 4 实测 RTF ≈ 0.041）。

    阶段二改进：
    - 默认 `continuous_prob=True`：直接通过 ONNX Runtime 读取 Silero v4/v5 的真实连续概率 [0.0, 1.0]，
      消除 sherpa_onnx.VoiceActivityDetector 二值输出（0.05/0.95）和 250 ms 尾挂延迟，
      使 config.yaml 中的 `vad_threshold` 真正平滑可控，且 single 模式附和语恢复更快。
    - 若 ONNX 签名未知或显式传入 `continuous_prob=False`，自动回退至 sherpa-onnx 原生封装。
    """

    WINDOW_SAMPLES = 512  # 32ms @ 16kHz (Silero VAD 原生窗口)
    CONTEXT_SAMPLES = 64  # Silero v5 上下文采样点

    def __init__(
        self,
        model_path: str,
        threshold: float = 0.5,
        num_threads: int = 1,
        *,
        min_silence_duration: float = 0.25,
        min_speech_duration: float = 0.08,
        continuous_prob: bool = True,
    ):
        self.model_path = os.path.expanduser(model_path)
        self.threshold = float(threshold)
        self.num_threads = int(num_threads)
        self._buf = np.zeros(0, dtype=np.float32)
        self._last_prob = 0.0

        self._ort_sess = None
        self._ort_version = ""
        self._vad = None

        if continuous_prob:
            self._try_init_ort(self.model_path, self.num_threads)

        if self._ort_sess is None:
            cfg = sherpa_onnx.VadModelConfig()
            cfg.silero_vad.model = self.model_path
            cfg.silero_vad.threshold = self.threshold
            cfg.silero_vad.min_silence_duration = min_silence_duration
            cfg.silero_vad.min_speech_duration = min_speech_duration
            cfg.sample_rate = SAMPLE_RATE
            cfg.num_threads = self.num_threads
            self._vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=10)

        self.reset()

    def _try_init_ort(self, model_path: str, num_threads: int) -> None:
        try:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = num_threads
            opts.inter_op_num_threads = 1
            opts.log_severity_level = 3
            sess = ort.InferenceSession(model_path, sess_options=opts, providers=["CPUExecutionProvider"])
            in_names = [inp.name for inp in sess.get_inputs()]
            if "x" in in_names and "h" in in_names and "c" in in_names:
                self._ort_sess = sess
                self._ort_version = "v4-sherpa"
            elif "state" in in_names and "input" in in_names:
                self._ort_sess = sess
                self._ort_version = "v5"
            elif "h" in in_names and "c" in in_names and "input" in in_names:
                self._ort_sess = sess
                self._ort_version = "v4"
        except Exception:
            self._ort_sess = None
            self._ort_version = ""

    def _ort_step(self, chunk: np.ndarray) -> float:
        assert self._ort_sess is not None
        if self._ort_version == "v4-sherpa":
            x = chunk[None, :].astype(np.float32)
            out, h, c = self._ort_sess.run(
                None,
                {"x": x, "h": self._ort_h, "c": self._ort_c},
            )
            self._ort_h = h
            self._ort_c = c
            return float(np.asarray(out).reshape(-1)[0])
        sr_arr = np.array(SAMPLE_RATE, dtype=np.int64)
        if self._ort_version == "v5":
            x = np.concatenate([self._ort_context, chunk])[None, :].astype(np.float32)
            out, state = self._ort_sess.run(
                None,
                {"input": x, "state": self._ort_state, "sr": sr_arr},
            )
            self._ort_state = state
            self._ort_context = chunk[-self.CONTEXT_SAMPLES :].copy()
            return float(np.asarray(out).reshape(-1)[0])
        # Official Silero v4
        x = chunk[None, :].astype(np.float32)
        out, h, c = self._ort_sess.run(
            None,
            {"input": x, "h": self._ort_h, "c": self._ort_c, "sr": sr_arr},
        )
        self._ort_h = h
        self._ort_c = c
        return float(np.asarray(out).reshape(-1)[0])

    @property
    def backend(self) -> str:
        return f"onnxruntime-{self._ort_version}" if self._ort_sess is not None else "sherpa-onnx"

    def is_speech(self, frame: np.ndarray) -> float:
        f32 = frame.astype(np.float32) / 32768.0
        self._buf = np.concatenate([self._buf, f32])
        while len(self._buf) >= self.WINDOW_SAMPLES:
            chunk = self._buf[: self.WINDOW_SAMPLES]
            self._buf = self._buf[self.WINDOW_SAMPLES :]
            if self._ort_sess is not None:
                self._last_prob = self._ort_step(chunk)
            else:
                assert self._vad is not None
                self._vad.accept_waveform(chunk)
                self._last_prob = 0.95 if self._vad.is_speech_detected() else 0.05
                # 及时清空已完成片段，避免长时间运行累积内存
                while not self._vad.empty():
                    self._vad.pop()
        return self._last_prob

    def reset(self) -> None:
        self._buf = np.zeros(0, dtype=np.float32)
        self._last_prob = 0.0
        if self._ort_sess is not None:
            if self._ort_version == "v5":
                self._ort_state = np.zeros((2, 1, 128), dtype=np.float32)
                self._ort_context = np.zeros(self.CONTEXT_SAMPLES, dtype=np.float32)
            else:
                self._ort_h = np.zeros((2, 1, 64), dtype=np.float32)
                self._ort_c = np.zeros((2, 1, 64), dtype=np.float32)
        elif self._vad is not None:
            self._vad.reset()


class SherpaStreamingASR(ASR):
    """基于 sherpa-onnx 的多模型流式中文 ASR（支持 Zipformer int8/fp32、Paraformer 与热词增强）。"""

    def __init__(
        self,
        model_dir: str,
        num_threads: int = 2,
        rule1_min_trailing_silence: float = 1.4,
        rule2_min_trailing_silence: float = 0.7,
        rule3_min_utterance_length: float = 15.0,
        *,
        use_int8: bool = True,
        model_type: str = "auto",
        decoding_method: str = "greedy_search",
        hotwords_file: str = "",
        hotwords_score: float = 1.5,
        tail_padding_sec: float = 0.25,
    ):
        self.model_dir = os.path.expanduser(model_dir)
        self.num_threads = int(num_threads)
        self.use_int8 = bool(use_int8)
        self.tail_padding_sec = float(tail_padding_sec)

        tokens = _find_one(os.path.join(self.model_dir, "tokens.txt"))
        encoder = _find_onnx(self.model_dir, "encoder", prefer_int8=use_int8)
        # Official sherpa-onnx recipe: keep decoder in FP32 when available (int8 decoder
        # in 2023 bilingual Zipformer models causes severe token-repetition stuttering).
        decoder = _find_onnx(self.model_dir, "decoder", prefer_int8=False)

        joiner_hits = sorted(glob.glob(os.path.join(self.model_dir, "joiner*.onnx")))
        resolved_type = model_type
        if resolved_type == "auto":
            resolved_type = "transducer" if joiner_hits else "paraformer"
        self.model_type = resolved_type

        if resolved_type == "paraformer":
            self.loaded_model_files = [encoder, decoder, tokens]
            self._rec = sherpa_onnx.OnlineRecognizer.from_paraformer(
                tokens=tokens,
                encoder=encoder,
                decoder=decoder,
                num_threads=self.num_threads,
                sample_rate=SAMPLE_RATE,
                feature_dim=80,
                enable_endpoint_detection=True,
                rule1_min_trailing_silence=rule1_min_trailing_silence,
                rule2_min_trailing_silence=rule2_min_trailing_silence,
                rule3_min_utterance_length=rule3_min_utterance_length,
                decoding_method="greedy_search",
                provider="cpu",
            )
        else:
            joiner = _find_onnx(self.model_dir, "joiner", prefer_int8=use_int8)
            self.loaded_model_files = [encoder, decoder, joiner, tokens]
            use_hotwords = bool(hotwords_file and os.path.isfile(os.path.expanduser(hotwords_file)))
            dec_method = "modified_beam_search" if use_hotwords else decoding_method
            kwargs = dict(
                tokens=tokens,
                encoder=encoder,
                decoder=decoder,
                joiner=joiner,
                num_threads=self.num_threads,
                sample_rate=SAMPLE_RATE,
                feature_dim=80,
                enable_endpoint_detection=True,
                rule1_min_trailing_silence=rule1_min_trailing_silence,
                rule2_min_trailing_silence=rule2_min_trailing_silence,
                rule3_min_utterance_length=rule3_min_utterance_length,
                decoding_method=dec_method,
                provider="cpu",
            )
            if use_hotwords:
                kwargs["hotwords_file"] = os.path.expanduser(hotwords_file)
                kwargs["hotwords_score"] = float(hotwords_score)
            self._rec = sherpa_onnx.OnlineRecognizer.from_transducer(**kwargs)

        self.reset()

    def model_size_mb(self) -> float:
        """返回当前实际加载的模型文件总大小（MB），不混入同目录未加载的 fp32 副本。"""
        total = sum(os.path.getsize(p) for p in self.loaded_model_files if os.path.isfile(p))
        return total / (1024.0 * 1024.0)

    def feed(self, frame: np.ndarray) -> None:
        # Beam search can decode digital silence as “不”. Start the stream on
        # the first nonzero sample; subsequent quiet frames still drive endpointing.
        if not self._has_input_signal:
            if not np.any(frame):
                return
            self._has_input_signal = True
        f32 = frame.astype(np.float32) / 32768.0
        self._stream.accept_waveform(SAMPLE_RATE, f32)
        while self._rec.is_ready(self._stream):
            self._rec.decode_stream(self._stream)

    def partial(self) -> str:
        if not self._has_input_signal:
            return ""
        return self._rec.get_result(self._stream).strip()

    def endpoint(self) -> bool:
        if self._has_input_signal and self._rec.is_endpoint(self._stream):
            return len(self.partial()) > 0
        return False

    def final(self) -> str:
        if not self._has_input_signal:
            return ""
        # 补少量尾静音，把流式编码器尾部残留字符吐干净
        if self.tail_padding_sec > 0:
            tail = np.zeros(int(self.tail_padding_sec * SAMPLE_RATE), dtype=np.float32)
            self._stream.accept_waveform(SAMPLE_RATE, tail)
            while self._rec.is_ready(self._stream):
                self._rec.decode_stream(self._stream)
        return self._rec.get_result(self._stream).strip()

    def reset(self) -> None:
        # Ducking and barge-in also reset mid-utterance, before an ASR endpoint.
        # Discard queued audio/features; keep the expensive recognizer loaded.
        self._stream = self._rec.create_stream()
        self._has_input_signal = False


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
            frame = indata[:, 0].copy()
            try:
                self._q.put_nowait(frame)
            except queue.Full:
                # Only this callback produces frames. Prefer current speech over stale audio.
                try:
                    self._q.get_nowait()
                except queue.Empty:
                    pass  # The consumer has already drained the backlog.
                self._q.put_nowait(frame)

        self._stream = sd.InputStream(
            samplerate=SAMPLE_RATE,
            channels=1,
            dtype="int16",
            blocksize=FRAME_SAMPLES,
            device=device,
            callback=_cb,
        )
        self._stream.start()

    def discard_pending(self) -> None:
        """Drop capture frames queued before the live assistant starts listening."""
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                return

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
