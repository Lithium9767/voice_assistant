import os
import platform
import struct
import sys
import time


def main():
    print("=== 1. SYSTEM & PYTHON ===")
    print(f"Python:   {sys.version.split()[0]} ({sys.executable})")
    print(f"Arch:     {platform.machine()} ({struct.calcsize('P') * 8}-bit)")
    print(f"PULSE:    {os.environ.get('PULSE_SERVER', '(unset)')}")

    print("\n=== 2. PACKAGE IMPORTS ===")
    mods = [
        "numpy", "scipy", "torch", "torchaudio", "onnxruntime",
        "sherpa_onnx", "sounddevice", "soundfile", "librosa",
        "gensim", "jieba", "pypinyin", "rank_bm25", "yaml", "openai",
    ]
    loaded = {}
    for m in mods:
        mod = __import__(m)
        loaded[m] = mod
        ver = getattr(mod, "__version__", "ok")
        print(f"  [OK] {m:14s} {ver}")

    print("\n=== 3. PYTORCH & TORCHAUDIO COMPUTE TEST ===")
    torch = loaded["torch"]
    torchaudio = loaded["torchaudio"]
    torch.set_num_threads(4)
    x = torch.randn(512, 512)
    t0 = time.perf_counter()
    y = x @ x
    dt_matmul = (time.perf_counter() - t0) * 1000
    print(f"  512x512 matmul (4 threads): {dt_matmul:.1f} ms, mean={y.mean().item():.4f}")

    # Test WeNet-style fbank extraction
    wav = torch.randn(1, 16000)
    t0 = time.perf_counter()
    feat = torchaudio.compliance.kaldi.fbank(wav, num_mel_bins=80, sample_frequency=16000)
    dt_fbank = (time.perf_counter() - t0) * 1000
    print(f"  1s Kaldi fbank (WeNet feat): shape={tuple(feat.shape)}, time={dt_fbank:.1f} ms")

    print("\n=== 4. SHERPA-ONNX NATIVE RUNTIME CHECK ===")
    sherpa = loaded["sherpa_onnx"]
    for attr in ("OnlineRecognizer", "OfflineTts", "VoiceActivityDetector", "KeywordSpotter"):
        assert hasattr(sherpa, attr), f"Missing {attr}"
        print(f"  [OK] sherpa_onnx.{attr}")

    print("\n=== 5. AUDIO DEVICES (PORTAUDIO -> PIPEWIRE) ===")
    sd = loaded["sounddevice"]
    devs = sd.query_devices()
    print(f"  Found {len(devs)} audio device(s); default={sd.default.device}")
    for i, d in enumerate(devs):
        print(f"    [{i}] {d['name']} (in={d['max_input_channels']}, out={d['max_output_channels']}, sr={int(d['default_samplerate'])})")

    print("\nALL CHECKS PASSED!")


if __name__ == "__main__":
    main()
