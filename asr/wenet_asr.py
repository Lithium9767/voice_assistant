"""成员 1：课程 WeNet Conformer 基线封装（支持实时麦克风输入、3 种解码模式与 INT8 动态量化）。"""

from __future__ import annotations

import argparse
import io
import os
import sys
import time
from pathlib import Path
from typing import Callable, Literal, Sequence

import numpy as np

from core.interfaces import ASR, FRAME_MS, SAMPLE_RATE, VAD

DecodeMode = Literal["attention", "ctc_greedy_search", "ctc_prefix_beam_search"]


def compute_rms(frame: np.ndarray) -> float:
    """Compute normalized RMS amplitude in [0.0, 1.0] for an int16 PCM frame."""
    if frame.size == 0:
        return 0.0
    x = frame.astype(np.float32) / 32768.0
    return float(np.sqrt(np.mean(x * x)))


class WeNetASR(ASR):
    """课程 WeNet 基线适配器，完整实现冻结接口 core.interfaces.ASR。

    - 支持通过 `feed(frame)` 接入实时麦克风流（配合外部 VAD 或内置能量阈值自动判停）；
    - 支持 `transcribe_wav()` / `transcribe_pcm()` 离线整句识别；
    - 支持 3 种解码模式：`attention`、`ctc_greedy_search`、`ctc_prefix_beam_search`；
    - 支持 PyTorch INT8 动态量化（`quantize_int8=True`），显著减小线性层体积并加速 CPU 推理。
    """

    def __init__(
        self,
        wenet_dir: str | os.PathLike[str] = "~/baselines/wenet",
        config_path: str | os.PathLike[str] | None = None,
        checkpoint_path: str | os.PathLike[str] | None = None,
        dict_path: str | os.PathLike[str] | None = None,
        *,
        mode: DecodeMode = "ctc_greedy_search",
        beam_size: int = 10,
        num_threads: int = 4,
        quantize_int8: bool = False,
        vad: VAD | None = None,
        vad_threshold: float = 0.5,
        energy_threshold: float = 0.015,
        min_speech_ms: int = 200,
        silence_ms: int = 600,
        max_utterance_sec: float = 15.0,
        _decoder_fn: Callable[[np.ndarray], str] | None = None,
    ) -> None:
        if mode not in ("attention", "ctc_greedy_search", "ctc_prefix_beam_search"):
            raise ValueError(f"Unsupported WeNet decode mode: {mode}")

        self.mode: DecodeMode = mode
        self.beam_size = int(beam_size)
        self.num_threads = int(num_threads)
        self.quantize_int8 = bool(quantize_int8)
        self._vad = vad
        self._vad_threshold = float(vad_threshold)
        self._energy_threshold = float(energy_threshold)
        self._min_speech_frames = max(1, int(min_speech_ms // FRAME_MS))
        self._silence_frames_req = max(1, int(silence_ms // FRAME_MS))
        self._max_frames = max(1, int(max_utterance_sec * 1000 // FRAME_MS))

        self._decoder_fn = _decoder_fn
        self._model = None
        self._char_dict: dict[int, str] = {}
        self._eos_id = 0
        self._kaldi = None
        self._torch = None

        if self._decoder_fn is None:
            self._load_wenet(wenet_dir, config_path, checkpoint_path, dict_path)

        # Streaming frame buffer & endpointing state
        self._frames: list[np.ndarray] = []
        self._speech_frames = 0
        self._silence_frames = 0
        self._speech_started = False
        self._ended = False
        self._last_text = ""

    def _load_wenet(
        self,
        wenet_dir: str | os.PathLike[str],
        config_path: str | os.PathLike[str] | None,
        checkpoint_path: str | os.PathLike[str] | None,
        dict_path: str | os.PathLike[str] | None,
    ) -> None:
        base = Path(os.path.expanduser(str(wenet_dir))).resolve()
        if not base.is_dir():
            raise FileNotFoundError(f"WeNet directory not found: {base}")
        if str(base) not in sys.path:
            sys.path.insert(0, str(base))

        cfg = Path(config_path) if config_path else base / "pkd" / "train.yaml"
        ckpt = Path(checkpoint_path) if checkpoint_path else base / "pkd" / "avg_20.pt"
        dic = Path(dict_path) if dict_path else base / "data" / "lang_char.txt"

        import torch
        import torchaudio.compliance.kaldi as kaldi
        import yaml
        from wenet.transformer.asr_model import init_asr_model
        from wenet.utils.checkpoint import load_checkpoint

        torch.set_num_threads(self.num_threads)
        with open(cfg, "r", encoding="utf-8") as fin:
            configs = yaml.load(fin, Loader=yaml.FullLoader)

        cmvn = configs.get("cmvn_file")
        if cmvn and not os.path.isabs(cmvn):
            configs["cmvn_file"] = str(base / cmvn)

        model = init_asr_model(configs)
        load_checkpoint(model, str(ckpt))
        model.eval()

        if self.quantize_int8:
            model = self._apply_int8_quantization(torch, model)

        char_dict: dict[int, str] = {}
        with open(dic, "r", encoding="utf-8") as fin:
            for line in fin:
                arr = line.strip().split()
                if len(arr) >= 2:
                    char_dict[int(arr[1])] = arr[0]

        self._torch = torch
        self._kaldi = kaldi
        self._model = model
        self._char_dict = char_dict
        self._eos_id = len(char_dict) - 1

    @staticmethod
    def _apply_int8_quantization(torch_mod, model):
        # Prefer qnnpack on ARM64 (Raspberry Pi) when available, fbgemm on x86
        supported = getattr(torch_mod.backends.quantized, "supported_engines", [])
        if "qnnpack" in supported and os.uname().machine.startswith("aarch64") if hasattr(os, "uname") else False:
            torch_mod.backends.quantized.engine = "qnnpack"
        elif "fbgemm" in supported:
            torch_mod.backends.quantized.engine = "fbgemm"
        elif "qnnpack" in supported:
            torch_mod.backends.quantized.engine = "qnnpack"

        quant_fn = getattr(getattr(torch_mod, "ao", None), "quantization", None)
        if quant_fn is not None and hasattr(quant_fn, "quantize_dynamic"):
            return quant_fn.quantize_dynamic(model, {torch_mod.nn.Linear}, dtype=torch_mod.qint8)
        return torch_mod.quantization.quantize_dynamic(model, {torch_mod.nn.Linear}, dtype=torch_mod.qint8)

    def model_size_mb(self) -> float:
        """Return serialized state_dict size in MB (accurately reflects INT8 compression)."""
        if self._model is None or self._torch is None:
            return 0.0
        buf = io.BytesIO()
        self._torch.save(self._model.state_dict(), buf)
        return buf.tell() / (1024.0 * 1024.0)

    def _ids_to_text(self, ids: Sequence[int]) -> str:
        out = []
        for w in ids:
            idx = int(w)
            if idx == self._eos_id:
                break
            tok = self._char_dict.get(idx, "")
            if tok and tok not in ("<blank>", "<unk>", "<sos/eos>"):
                out.append(tok)
        return "".join(out)

    def transcribe_pcm(self, pcm16: np.ndarray, sample_rate: int = SAMPLE_RATE, mode: DecodeMode | None = None) -> str:
        """Transcribe a 1D int16 PCM array using WeNet."""
        if pcm16.size == 0:
            return ""
        if self._decoder_fn is not None:
            return self._decoder_fn(pcm16)

        decode_mode = mode or self.mode
        torch = self._torch
        assert torch is not None and self._model is not None and self._kaldi is not None

        # WeNet kaldi.fbank expects float tensor scaled to int16 range ([-32768, 32767])
        waveform = torch.from_numpy(pcm16.astype(np.float32)).unsqueeze(0)
        with torch.no_grad():
            mat = self._kaldi.fbank(
                waveform,
                num_mel_bins=80,
                dither=0.0,
                energy_floor=0.0,
                sample_frequency=float(sample_rate),
            )
            feats = mat.unsqueeze(0)
            feats_lengths = torch.tensor([feats.shape[1]], dtype=torch.int32)

            if decode_mode == "attention":
                hyps = self._model.recognize(
                    feats, feats_lengths, beam_size=self.beam_size, decoding_chunk_size=-1
                )
                return self._ids_to_text(hyps[0].tolist())
            if decode_mode == "ctc_greedy_search":
                hyps = self._model.ctc_greedy_search(
                    feats, feats_lengths, decoding_chunk_size=-1
                )
                return self._ids_to_text(hyps[0])
            if decode_mode == "ctc_prefix_beam_search":
                hyp = self._model.ctc_prefix_beam_search(
                    feats, feats_lengths, beam_size=self.beam_size, decoding_chunk_size=-1
                )
                # WeNet returns (hyp_ids, score) tuple or list[int] depending on version
                ids = hyp[0] if isinstance(hyp, tuple) else hyp
                if ids and isinstance(ids[0], (list, tuple)):
                    ids = ids[0]
                return self._ids_to_text(ids)
            raise ValueError(f"Unsupported decode mode: {decode_mode}")

    def transcribe_wav(self, wav_path: str | os.PathLike[str], mode: DecodeMode | None = None) -> tuple[str, float]:
        """Transcribe a WAV file and return (text, audio_duration_sec)."""
        import soundfile as sf

        data, sr = sf.read(str(wav_path), dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != SAMPLE_RATE:
            new_len = int(round(len(data) * SAMPLE_RATE / sr))
            x_old = np.linspace(0.0, 1.0, len(data), endpoint=False)
            x_new = np.linspace(0.0, 1.0, new_len, endpoint=False)
            data = np.interp(x_new, x_old, data).astype(np.float32)
            sr = SAMPLE_RATE
        pcm16 = np.clip(data * 32767.0, -32768, 32767).astype(np.int16)
        dur = len(pcm16) / float(sr)
        return self.transcribe_pcm(pcm16, sample_rate=sr, mode=mode), dur

    # --- core.interfaces.ASR implementation (live microphone & engine compatible) ---
    def _is_speech_frame(self, frame: np.ndarray) -> bool:
        if self._vad is not None:
            return self._vad.is_speech(frame) >= self._vad_threshold
        return compute_rms(frame) >= self._energy_threshold

    def feed(self, frame: np.ndarray) -> None:
        if self._ended:
            return
        is_speech = self._is_speech_frame(frame)
        if is_speech:
            self._speech_started = True
            self._speech_frames += 1
            self._silence_frames = 0
            self._frames.append(frame.copy())
        elif self._speech_started:
            self._frames.append(frame.copy())
            self._silence_frames += 1
            if self._speech_frames >= self._min_speech_frames and self._silence_frames >= self._silence_frames_req:
                self._ended = True

        if len(self._frames) >= self._max_frames and self._speech_started:
            self._ended = True

    def partial(self) -> str:
        # WeNet baseline is non-streaming (utterance-level), so partial returns last finalized text
        return self._last_text

    def endpoint(self) -> bool:
        return self._ended

    def final(self) -> str:
        if not self._frames:
            return ""
        pcm = np.concatenate(self._frames)
        self._last_text = self.transcribe_pcm(pcm, sample_rate=SAMPLE_RATE)
        return self._last_text

    def reset(self) -> None:
        self._frames.clear()
        self._speech_frames = 0
        self._silence_frames = 0
        self._speech_started = False
        self._ended = False
        self._last_text = ""
        if self._vad is not None:
            self._vad.reset()


def main() -> None:
    parser = argparse.ArgumentParser(description="WeNet 基线识别（支持实时麦克风与 WAV 文件）")
    parser.add_argument("--wenet-dir", default="~/baselines/wenet")
    parser.add_argument("--mode", default="ctc_greedy_search", choices=["attention", "ctc_greedy_search", "ctc_prefix_beam_search"])
    parser.add_argument("--int8", action="store_true", help="启用 PyTorch INT8 动态量化")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--wav", default="", help="离线识别单个 WAV 文件")
    parser.add_argument("--mic", action="store_true", help="开启实时麦克风采集识别")
    args = parser.parse_args()

    asr = WeNetASR(
        wenet_dir=args.wenet_dir,
        mode=args.mode,
        num_threads=args.threads,
        quantize_int8=args.int8,
    )
    print(f"[WeNetASR] mode={args.mode}, int8={args.int8}, model_size={asr.model_size_mb():.2f} MB")

    if args.wav:
        t0 = time.perf_counter()
        text, dur = asr.transcribe_wav(args.wav)
        dt = time.perf_counter() - t0
        print(f"WAV={args.wav} ({dur:.2f}s) -> '{text}' | time={dt:.3f}s, RTF={dt/max(dur,1e-6):.3f}")
        return

    if args.mic:
        from asr.sherpa_asr import SoundDeviceMic

        mic = SoundDeviceMic()
        print("[WeNetASR] 请对着麦克风说话（Ctrl+C 退出）...")
        try:
            while True:
                frame = mic.read()
                if frame is None:
                    break
                asr.feed(frame)
                if asr.endpoint():
                    t0 = time.perf_counter()
                    text = asr.final()
                    dt = time.perf_counter() - t0
                    if text:
                        print(f"[识别结果 | {dt:.2f}s] {text}")
                    asr.reset()
        except KeyboardInterrupt:
            pass
        finally:
            mic.close()


if __name__ == "__main__":
    main()
