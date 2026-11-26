"""实测 sherpa-onnx 在树莓派 4B (pi64) 上的真实速度：
1. Silero VAD 单帧耗时与 RTF
2. 流式中文 Zipformer-14M (int8) 在同一条测试音频 BAC009S0724W0121.wav 上的识别文本与 RTF（1/2/4 线程）
3. 中文 VITS aishell3 在与 Tacotron2 相同例句上的合成耗时与 RTF（1/2/4 线程）
"""

import glob
import os
import time
import numpy as np
import soundfile as sf
import sherpa_onnx


MODEL_ROOT = os.path.expanduser("~/models/sherpa")
TEST_WAV = os.path.expanduser("~/baselines/wenet/data/BAC009S0724W0121.wav")


def find_one(pattern: str) -> str:
    hits = sorted(glob.glob(pattern))
    if not hits:
        raise FileNotFoundError(f"No match for {pattern}")
    return hits[0]


def bench_vad():
    print("\n================ [1/3] SILERO VAD ================")
    vad_path = os.path.join(MODEL_ROOT, "silero_vad.onnx")
    cfg = sherpa_onnx.VadModelConfig()
    cfg.silero_vad.model = vad_path
    cfg.silero_vad.threshold = 0.5
    cfg.silero_vad.min_silence_duration = 0.25
    cfg.silero_vad.min_speech_duration = 0.1
    cfg.sample_rate = 16000
    cfg.num_threads = 1

    t0 = time.perf_counter()
    vad = sherpa_onnx.VoiceActivityDetector(cfg, buffer_size_in_seconds=30)
    t_load = (time.perf_counter() - t0) * 1000

    samples, sr = sf.read(TEST_WAV, dtype="float32")
    if samples.ndim > 1:
        samples = samples[:, 0]
    dur = len(samples) / float(sr)
    win = 512  # 32ms @ 16kHz (Silero VAD native window)
    n_frames = len(samples) // win

    speech_frames = 0
    t1 = time.perf_counter()
    for i in range(n_frames):
        chunk = samples[i * win : (i + 1) * win]
        vad.accept_waveform(chunk)
        if vad.is_speech_detected():
            speech_frames += 1
    dt = time.perf_counter() - t1
    print(f"  Model load: {t_load:.1f} ms")
    print(f"  Audio: {dur:.3f}s ({n_frames} frames x 32ms), speech_frames={speech_frames}")
    print(f"  Total VAD time: {dt*1000:.1f} ms ({dt*1000/n_frames:.3f} ms/frame), RTF={dt/dur:.4f}")


def bench_streaming_asr():
    print("\n================ [2/3] STREAMING ASR (Zipformer-zh-14M int8) ================")
    asr_dir = os.path.join(MODEL_ROOT, "sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23")
    encoder = find_one(os.path.join(asr_dir, "encoder*int8*.onnx"))
    decoder = find_one(os.path.join(asr_dir, "decoder*.onnx"))
    joiner = find_one(os.path.join(asr_dir, "joiner*int8*.onnx"))
    tokens = find_one(os.path.join(asr_dir, "tokens.txt"))
    print(f"  Files: {os.path.basename(encoder)}, {os.path.basename(decoder)}, {os.path.basename(joiner)}")

    samples, sr = sf.read(TEST_WAV, dtype="float32")
    if samples.ndim > 1:
        samples = samples[:, 0]
    dur = len(samples) / float(sr)
    chunk_samples = int(0.02 * sr)  # 20ms streaming frames

    for num_threads in (1, 2, 4):
        t0 = time.perf_counter()
        rec = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=tokens,
            encoder=encoder,
            decoder=decoder,
            joiner=joiner,
            num_threads=num_threads,
            sample_rate=sr,
            feature_dim=80,
            enable_endpoint_detection=True,
            decoding_method="greedy_search",
            provider="cpu",
        )
        t_load = time.perf_counter() - t0

        stream = rec.create_stream()
        t1 = time.perf_counter()
        for pos in range(0, len(samples), chunk_samples):
            stream.accept_waveform(sr, samples[pos : pos + chunk_samples])
            while rec.is_ready(stream):
                rec.decode_stream(stream)
        # Tail padding to flush final frames
        tail = np.zeros(int(0.5 * sr), dtype=np.float32)
        stream.accept_waveform(sr, tail)
        stream.input_finished()
        while rec.is_ready(stream):
            rec.decode_stream(stream)
        text = rec.get_result(stream)
        dt = time.perf_counter() - t1
        print(
            f"  [threads={num_threads}] load={t_load:.2f}s | decode={dt:.3f}s | "
            f"RTF={dt/dur:.3f} | text='{text}'"
        )


def bench_tts():
    print("\n================ [3/3] FAST TTS (vits-icefall-zh-aishell3) ================")
    tts_dir = os.path.join(MODEL_ROOT, "vits-icefall-zh-aishell3")
    model = find_one(os.path.join(tts_dir, "*.onnx"))
    lexicon = find_one(os.path.join(tts_dir, "lexicon.txt"))
    tokens = find_one(os.path.join(tts_dir, "tokens.txt"))
    print(f"  Model: {os.path.basename(model)}")

    # 与 Tacotron2 相同例句 + 一句短首块（测逗号切分首包延迟！）
    sentences = [
        ("短首块(逗号切分)", "当然可以，"),
        ("标准例句(同Tacotron2)", "母熊直立着，一副随时要扑过来的样子。"),
    ]
    out_dir = os.path.expanduser("~/models/sherpa/tts_outputs")
    os.makedirs(out_dir, exist_ok=True)

    for num_threads in (1, 2, 4):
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
        t0 = time.perf_counter()
        tts = sherpa_onnx.OfflineTts(cfg)
        t_load = time.perf_counter() - t0
        print(f"  --- threads={num_threads} (load={t_load:.2f}s) ---")
        for label, text in sentences:
            t1 = time.perf_counter()
            audio = tts.generate(text, sid=21, speed=1.0)
            dt = time.perf_counter() - t1
            dur = len(audio.samples) / float(audio.sample_rate)
            rtf = dt / dur if dur > 0 else 0.0
            print(f"    [{label}] '{text}' -> synth={dt:.3f}s, audio={dur:.2f}s, RTF={rtf:.3f}")
            if num_threads == 4 and "标准例句" in label:
                wav_out = os.path.join(out_dir, "aishell3_test.wav")
                sf.write(wav_out, audio.samples, audio.sample_rate)
                print(f"    Saved wav: {wav_out}")


if __name__ == "__main__":
    bench_vad()
    bench_streaming_asr()
    bench_tts()
