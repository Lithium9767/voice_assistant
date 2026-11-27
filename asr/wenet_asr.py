"""成员 1：基于课程基线 WeNet Conformer PKD 的离线语音识别封装（支持麦克风实时采集、多解码模式与 INT8 动态量化）。

Usage:
    # 1. 测试单条 WAV 文件
    python -m asr.wenet_asr --wav models/wenet/examples/s1/data/BAC009S0724W0121.wav --mode attention

    # 2. 连接本机麦克风实时录音识别（说话停顿约 0.7s 自动出字，Ctrl+C 退出）
    python -m asr.wenet_asr --live --mode ctc_greedy_search
"""

from __future__ import annotations

import argparse
from collections import deque
import io
import os
import platform
import sys
import time
from typing import Deque, Dict, List, Literal, Optional, Tuple

import numpy as np
import soundfile as sf
import torch
# IMPORTANT: import the environment's torchaudio BEFORE adding wenet_dir to sys.path,
# because the course wenet_expri/examples/s1 directory contains an outdated bundled torchaudio/.
import torchaudio.compliance.kaldi as kaldi
import yaml

from core.interfaces import ASR, FRAME_MS, SAMPLE_RATE, VAD

DecodeMode = Literal[
    "attention",
    "ctc_greedy_search",
    "ctc_prefix_beam_search",
    "attention_rescoring",
]


def resolve_wenet_dir(wenet_dir: str | None = None) -> str:
    """Resolve the WeNet runnable directory containing pkd/train.yaml across PC and Pi."""
    candidates: List[str] = []
    if wenet_dir:
        candidates.append(os.path.expanduser(wenet_dir))
    env_dir = os.environ.get("WENET_DIR")
    if env_dir:
        candidates.append(os.path.expanduser(env_dir))
    candidates.extend(
        [
            os.path.expanduser("~/baselines/wenet"),
            os.path.join("models", "wenet"),
            os.path.join("models", "wenet", "examples", "s1"),
        ]
    )

    for base in candidates:
        if not base:
            continue
        if os.path.isfile(os.path.join(base, "pkd", "train.yaml")):
            return os.path.abspath(base)
        nested = os.path.join(base, "examples", "s1")
        if os.path.isfile(os.path.join(nested, "pkd", "train.yaml")):
            return os.path.abspath(nested)

    raise FileNotFoundError(
        "Could not locate WeNet directory containing pkd/train.yaml. "
        "Pass --wenet-dir or place wenet_expri at ~/baselines/wenet or models/wenet."
    )


def _import_wenet_modules(wenet_dir: str):
    """Import wenet.transformer.asr_model without shadowing system torchaudio."""
    # Prefer parent root (e.g. models/wenet) if it contains wenet/ without a stale torchaudio/
    parent_two = os.path.abspath(os.path.join(wenet_dir, "..", ".."))
    search_paths = []
    if os.path.isdir(os.path.join(parent_two, "wenet")) and not os.path.isdir(
        os.path.join(parent_two, "torchaudio")
    ):
        search_paths.append(parent_two)
    if os.path.isdir(os.path.join(wenet_dir, "wenet")):
        search_paths.append(wenet_dir)

    for p in search_paths:
        if p not in sys.path:
            # Append (not insert at 0) so installed packages take priority
            sys.path.append(p)

    from wenet.transformer.asr_model import init_asr_model

    return init_asr_model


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


def select_quantized_engine() -> str:
    """Select PyTorch quantized backend for current CPU architecture (Pi ARM64 vs PC x86)."""
    arch = platform.machine().lower()
    if arch in ("aarch64", "arm64", "armv7l"):
        engine = "qnnpack"
    else:
        engine = "fbgemm"
    supported = torch.backends.quantized.supported_engines
    if engine in supported:
        torch.backends.quantized.engine = engine
        return engine
    if "qnnpack" in supported:
        torch.backends.quantized.engine = "qnnpack"
        return "qnnpack"
    return torch.backends.quantized.engine


class _EnergyVAD(VAD):
    """Lightweight fallback RMS energy VAD when no external SileroVAD is provided."""

    def __init__(self, rms_threshold: float = 450.0):
        self.rms_threshold = rms_threshold

    def is_speech(self, frame: np.ndarray) -> float:
        rms = float(np.sqrt(np.mean(frame.astype(np.float32) ** 2)))
        return 0.95 if rms >= self.rms_threshold else 0.05


class WeNetASR(ASR):
    """课程基线 WeNet Conformer PKD 语音识别封装，符合 core.interfaces.ASR 接口。

    特点：
    - 支持通过 SoundDeviceMic / VoiceAssistantEngine 逐帧（20ms int16）实时输入，内置判停逻辑；
    - 支持 4 种解码模式：attention / ctc_greedy_search / ctc_prefix_beam_search / attention_rescoring；
    - 支持 PyTorch 动态 INT8 量化（自动适配 PC x86 fbgemm 与树莓派 ARM64 qnnpack）；
    - 纯 CPU 兼容，无硬编码路径。
    """

    def __init__(
        self,
        wenet_dir: str | None = None,
        *,
        config_rel: str = os.path.join("pkd", "train.yaml"),
        checkpoint_rel: str = os.path.join("pkd", "avg_20.pt"),
        dict_rel: str = os.path.join("data", "lang_char.txt"),
        decode_mode: DecodeMode = "attention",
        beam_size: int = 10,
        ctc_weight: float = 0.3,
        num_threads: int = 4,
        quantized: bool = False,
        vad: Optional[VAD] = None,
        vad_threshold: float = 0.5,
        energy_rms_threshold: float = 450.0,
        min_speech_sec: float = 0.12,
        endpoint_silence_sec: float = 0.70,
        preroll_sec: float = 0.30,
        max_utterance_sec: float = 15.0,
    ):
        self.wenet_dir = resolve_wenet_dir(wenet_dir)
        self.decode_mode: DecodeMode = decode_mode
        self.beam_size = beam_size
        self.ctc_weight = ctc_weight
        self.num_threads = num_threads
        self.quantized = quantized
        self.quantized_engine: Optional[str] = None

        torch.set_num_threads(num_threads)
        init_asr_model = _import_wenet_modules(self.wenet_dir)

        config_path = os.path.join(self.wenet_dir, config_rel)
        self.checkpoint_path = os.path.join(self.wenet_dir, checkpoint_rel)
        dict_path = os.path.join(self.wenet_dir, dict_rel)

        with open(config_path, "r", encoding="utf-8") as fin:
            configs = yaml.load(fin, Loader=yaml.FullLoader)

        # Resolve relative cmvn_file against wenet_dir so we never need os.chdir()
        if configs.get("cmvn_file") and not os.path.isabs(configs["cmvn_file"]):
            configs["cmvn_file"] = os.path.join(self.wenet_dir, configs["cmvn_file"])

        model = init_asr_model(configs)
        # Always force CPU loading (safe on both PC and Raspberry Pi)
        try:
            state = torch.load(self.checkpoint_path, map_location="cpu", weights_only=True)
        except TypeError:
            state = torch.load(self.checkpoint_path, map_location="cpu")
        model.load_state_dict(state)
        model.eval()

        if quantized:
            self.quantized_engine = select_quantized_engine()
            model = torch.ao.quantization.quantize_dynamic(
                model, {torch.nn.Linear}, dtype=torch.qint8
            )
            model.eval()

        self.model = model

        # Load character dictionary
        self.char_dict: Dict[int, str] = {}
        with open(dict_path, "r", encoding="utf-8") as fin:
            for line in fin:
                arr = line.strip().split()
                if len(arr) >= 2:
                    self.char_dict[int(arr[1])] = arr[0]
        self.eos = len(self.char_dict) - 1

        # Utterance buffering & endpointing state
        self._vad: VAD = vad if vad is not None else _EnergyVAD(rms_threshold=energy_rms_threshold)
        self._vad_threshold = vad_threshold
        self._min_speech_frames = max(1, int(round(min_speech_sec * 1000.0 / FRAME_MS)))
        self._endpoint_silence_frames = max(1, int(round(endpoint_silence_sec * 1000.0 / FRAME_MS)))
        self._preroll_frames = max(1, int(round(preroll_sec * 1000.0 / FRAME_MS)))
        self._max_frames = max(10, int(round(max_utterance_sec * 1000.0 / FRAME_MS)))

        self._prebuf: Deque[np.ndarray] = deque(maxlen=self._preroll_frames)
        self._frames: List[np.ndarray] = []
        self._speech_streak = 0
        self._in_speech = False
        self._silence_frames = 0
        self.reset()

    def estimate_state_dict_mb(self) -> float:
        """Return serialized state_dict size in MB (for FP32 vs INT8 size comparison)."""
        buf = io.BytesIO()
        torch.save(self.model.state_dict(), buf)
        return buf.tell() / (1024.0 * 1024.0)

    def _decode_ids(self, ids) -> str:
        out: List[str] = []
        for w in ids:
            idx = int(w)
            if idx == self.eos:
                break
            if idx in self.char_dict:
                tok = self.char_dict[idx]
                if tok not in ("<blank>", "<unk>", "<sos/eos>"):
                    out.append(tok)
        return "".join(out)

    def transcribe_pcm16(
        self,
        pcm16: np.ndarray,
        sample_rate: int = SAMPLE_RATE,
        decode_mode: DecodeMode | None = None,
    ) -> Tuple[str, float, float]:
        """Transcribe 1D int16 PCM audio. Returns (text, feat_sec, decode_sec)."""
        mode = decode_mode or self.decode_mode
        if sample_rate != SAMPLE_RATE or pcm16.dtype != np.int16 or pcm16.ndim > 1:
            pcm16 = _resample_to_16k_int16(pcm16, sample_rate)

        if len(pcm16) < int(0.10 * SAMPLE_RATE):
            return "", 0.0, 0.0

        torch.set_num_threads(self.num_threads)
        with torch.no_grad():
            t0 = time.perf_counter()
            # int16 cast to float32 is already in [-32768, 32767] scale expected by Kaldi fbank
            waveform = torch.from_numpy(pcm16.astype(np.float32)).unsqueeze(0)
            mat = kaldi.fbank(
                waveform,
                num_mel_bins=80,
                dither=0.0,
                energy_floor=0.0,
                sample_frequency=SAMPLE_RATE,
            )
            feats = mat.unsqueeze(0)
            feats_lengths = torch.tensor([feats.shape[1]], dtype=torch.int32)
            t_feat = time.perf_counter() - t0

            t1 = time.perf_counter()
            if mode == "attention":
                hyps = self.model.recognize(
                    feats, feats_lengths, beam_size=self.beam_size, decoding_chunk_size=-1
                )
                token_ids = hyps[0].tolist()
            elif mode == "ctc_greedy_search":
                hyps = self.model.ctc_greedy_search(
                    feats, feats_lengths, decoding_chunk_size=-1
                )
                token_ids = hyps[0]
            elif mode == "ctc_prefix_beam_search":
                hyps = self.model.ctc_prefix_beam_search(
                    feats, feats_lengths, beam_size=self.beam_size, decoding_chunk_size=-1
                )
                # Note: course wenet_expri returns List[List[int]] (N-best), standard WeNet returns List[int]
                if hyps and isinstance(hyps[0], (list, tuple)):
                    token_ids = hyps[0]
                else:
                    token_ids = hyps
            elif mode == "attention_rescoring":
                hyps = self.model.attention_rescoring(
                    feats,
                    feats_lengths,
                    beam_size=self.beam_size,
                    decoding_chunk_size=-1,
                    ctc_weight=self.ctc_weight,
                )
                token_ids = list(hyps)
            else:
                raise ValueError(f"Unsupported decode_mode: {mode}")
            t_dec = time.perf_counter() - t1

        return self._decode_ids(token_ids), t_feat, t_dec

    def transcribe_wav(
        self,
        wav_path: str,
        decode_mode: DecodeMode | None = None,
    ) -> Tuple[str, float, float, float]:
        """Transcribe a WAV file. Returns (text, audio_dur_sec, feat_sec, decode_sec)."""
        samples, sr = sf.read(wav_path, dtype="float32")
        if samples.ndim > 1:
            samples = samples[:, 0]
        dur = len(samples) / float(sr)
        pcm16 = _resample_to_16k_int16(samples, sr)
        text, t_feat, t_dec = self.transcribe_pcm16(pcm16, SAMPLE_RATE, decode_mode=decode_mode)
        return text, dur, t_feat, t_dec

    # --- core.interfaces.ASR methods ---

    def feed(self, frame: np.ndarray) -> None:
        frame_copy = frame.copy()
        is_sp = self._vad.is_speech(frame_copy) >= self._vad_threshold

        if not self._in_speech:
            self._prebuf.append(frame_copy)
            if is_sp:
                self._speech_streak += 1
                if self._speech_streak >= self._min_speech_frames:
                    self._in_speech = True
                    self._silence_frames = 0
                    self._frames = list(self._prebuf)
                    self._prebuf.clear()
            else:
                self._speech_streak = 0
        else:
            self._frames.append(frame_copy)
            if is_sp:
                self._silence_frames = 0
            else:
                self._silence_frames += 1

    def partial(self) -> str:
        # WeNet Conformer PKD is an offline whole-utterance baseline
        return ""

    def endpoint(self) -> bool:
        if not self._in_speech:
            return False
        return (
            self._silence_frames >= self._endpoint_silence_frames
            or len(self._frames) >= self._max_frames
        )

    def final(self) -> str:
        if not self._frames:
            return ""
        pcm = np.concatenate(self._frames).astype(np.int16)
        text, _, _ = self.transcribe_pcm16(pcm, SAMPLE_RATE)
        return text.strip()

    def reset(self) -> None:
        self._prebuf.clear()
        self._frames = []
        self._speech_streak = 0
        self._in_speech = False
        self._silence_frames = 0
        self._vad.reset()


def run_live_mic(asr: WeNetASR, device: int | str | None = None) -> None:
    """Interactive live microphone recognition demo for Step 2 verification."""
    from asr.sherpa_asr import SoundDeviceMic

    mic = SoundDeviceMic(device=device)
    print(
        f"\n>>> [WeNet Live Mic] mode={asr.decode_mode}, quantized={asr.quantized}, "
        f"threads={asr.num_threads}"
    )
    print(">>> Speak into your microphone (pause ~0.7s after a sentence to decode, Ctrl+C to quit)...\n")
    turn = 0
    try:
        while True:
            frame = mic.read()
            if frame is None:
                break
            was_speaking = asr._in_speech
            asr.feed(frame)
            if not was_speaking and asr._in_speech:
                print("  [Listening...] speech detected...", flush=True)
            if asr.endpoint():
                turn += 1
                t0 = time.perf_counter()
                audio_sec = len(asr._frames) * FRAME_MS / 1000.0
                text = asr.final()
                dt = time.perf_counter() - t0
                asr.reset()
                rtf = dt / audio_sec if audio_sec > 0 else 0.0
                print(
                    f"  [Turn {turn}] ({audio_sec:.2f}s audio -> {dt:.2f}s decode, RTF={rtf:.3f}): {text}\n",
                    flush=True,
                )
    except KeyboardInterrupt:
        print("\n>>> Stopped live microphone mode.")
    finally:
        mic.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="WeNet Conformer PKD ASR (WAV & Live Mic)")
    parser.add_argument("--wenet-dir", default=None, help="Path to wenet_expri or examples/s1")
    parser.add_argument(
        "--mode",
        choices=["attention", "ctc_greedy_search", "ctc_prefix_beam_search", "attention_rescoring"],
        default="attention",
        help="WeNet decoding mode",
    )
    parser.add_argument("--beam-size", type=int, default=10)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--quantized", action="store_true", help="Enable PyTorch dynamic INT8 quantization")
    parser.add_argument("--wav", default=None, help="Transcribe a single WAV file")
    parser.add_argument("--live", action="store_true", help="Run live microphone recognition")
    parser.add_argument("--device", default=None, help="Microphone device index or name")
    parser.add_argument("--energy-rms", type=float, default=450.0, help="Fallback energy VAD RMS threshold")
    parser.add_argument("--silence-sec", type=float, default=0.70, help="Trailing silence seconds for endpoint")
    args = parser.parse_args()

    t0 = time.perf_counter()
    asr = WeNetASR(
        wenet_dir=args.wenet_dir,
        decode_mode=args.mode,
        beam_size=args.beam_size,
        num_threads=args.threads,
        quantized=args.quantized,
        energy_rms_threshold=args.energy_rms,
        endpoint_silence_sec=args.silence_sec,
    )
    t_load = time.perf_counter() - t0
    size_mb = asr.estimate_state_dict_mb()
    print(
        f"[WeNetASR] Loaded from {asr.wenet_dir} in {t_load:.2f}s | "
        f"mode={args.mode}, quantized={args.quantized} (engine={asr.quantized_engine}), "
        f"state_dict={size_mb:.2f} MB"
    )

    if args.wav:
        text, dur, t_feat, t_dec = asr.transcribe_wav(args.wav)
        total = t_feat + t_dec
        print(
            f"[WAV] {args.wav}\n"
            f"  text   = {text}\n"
            f"  audio  = {dur:.3f}s | feat = {t_feat*1000:.1f}ms | decode = {t_dec:.3f}s | "
            f"total = {total:.3f}s | RTF = {total / dur:.3f}"
        )
    elif args.live:
        dev = int(args.device) if (args.device is not None and args.device.isdigit()) else args.device
        run_live_mic(asr, device=dev)
    else:
        default_wav = os.path.join(asr.wenet_dir, "data", "BAC009S0724W0121.wav")
        text, dur, t_feat, t_dec = asr.transcribe_wav(default_wav)
        total = t_feat + t_dec
        print(
            f"[Sample WAV] {default_wav}\n"
            f"  text   = {text}\n"
            f"  audio  = {dur:.3f}s | feat = {t_feat*1000:.1f}ms | decode = {t_dec:.3f}s | "
            f"total = {total:.3f}s | RTF = {total / dur:.3f}"
        )


if __name__ == "__main__":
    main()
