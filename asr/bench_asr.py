"""成员 1：ASR 与 VAD 一键评测脚本（输出标准 CSV + Markdown 对比表）。

评测维度：
1. WeNet FP32 三种解码模式（attention / ctc_greedy_search / ctc_prefix_beam_search）的 CER、RTF、体积；
2. WeNet INT8 动态量化（ctc_greedy_search / attention）压缩前后的模型体积、CER、RTF；
3. sherpa-onnx 流式 Zipformer-zh-14M int8（2 线程）的 CER 与 RTF；
4. Silero VAD（1 线程）的单帧推理耗时与 RTF。
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path
from typing import List, Sequence, Tuple

import numpy as np


_PUNCT_RE = re.compile(r"[\s，。！？、；：“”‘’（）()《》【】\[\],.!?;:'\"\-—_]+")


def normalize_text(text: str) -> str:
    """Strip whitespace & punctuation and lowercase for Chinese CER calculation."""
    return _PUNCT_RE.sub("", (text or "").strip()).lower()


def levenshtein_distance(ref: Sequence[str], hyp: Sequence[str]) -> int:
    """Standard Levenshtein edit distance."""
    n, m = len(ref), len(hyp)
    if n == 0:
        return m
    if m == 0:
        return n
    prev = list(range(m + 1))
    for i in range(1, n + 1):
        curr = [i] + [0] * m
        rc = ref[i - 1]
        for j in range(1, m + 1):
            cost = 0 if rc == hyp[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev = curr
    return prev[m]


def compute_cer(ref: str, hyp: str) -> Tuple[float, int, int]:
    """Return (cer, edit_distance, ref_char_count)."""
    r = normalize_text(ref)
    h = normalize_text(hyp)
    if not r:
        return (0.0 if not h else 1.0), len(h), 0
    dist = levenshtein_distance(r, h)
    return dist / len(r), dist, len(r)


@dataclass
class UtteranceItem:
    wav_path: str
    ref_text: str
    scene: str


def load_manifest(manifest_path: str | os.PathLike[str], extra_wav: str = "", extra_ref: str = "") -> List[UtteranceItem]:
    mp = Path(manifest_path).resolve()
    base_dir = mp.parent
    items: List[UtteranceItem] = []
    with open(mp, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) < 2:
                continue
            wav_file = base_dir / parts[0].strip()
            ref_text = parts[1].strip()
            scene = parts[2].strip() if len(parts) >= 3 else "default"
            if wav_file.is_file():
                items.append(UtteranceItem(str(wav_file), ref_text, scene))
    if extra_wav and os.path.isfile(extra_wav):
        items.append(UtteranceItem(extra_wav, extra_ref, "course_sample"))
    return items


def eval_wenet_variant(
    items: Sequence[UtteranceItem],
    wenet_dir: str,
    mode: str,
    quantize_int8: bool,
    threads: int,
) -> dict:
    from asr.wenet_asr import WeNetASR

    label = f"WeNet-{'INT8' if quantize_int8 else 'FP32'} ({mode})"
    print(f"\n[Bench] Loading {label} (threads={threads})...", flush=True)
    t_load0 = time.perf_counter()
    asr = WeNetASR(
        wenet_dir=wenet_dir,
        mode=mode,  # type: ignore[arg-type]
        num_threads=threads,
        quantize_int8=quantize_int8,
    )
    load_sec = time.perf_counter() - t_load0
    size_mb = asr.model_size_mb()

    total_dur = 0.0
    total_time = 0.0
    total_edits = 0
    total_chars = 0
    details = []

    for it in items:
        t0 = time.perf_counter()
        hyp, dur = asr.transcribe_wav(it.wav_path)
        dt = time.perf_counter() - t0
        cer, edits, nchars = compute_cer(it.ref_text, hyp)
        total_dur += dur
        total_time += dt
        total_edits += edits
        total_chars += nchars
        details.append((os.path.basename(it.wav_path), it.ref_text, hyp, cer, dt, dur))
        print(f"  {os.path.basename(it.wav_path):22s} | CER={cer:.3f} | RTF={dt/dur:.3f} | hyp={hyp}", flush=True)

    avg_cer = total_edits / max(total_chars, 1)
    avg_rtf = total_time / max(total_dur, 1e-6)
    return {
        "system": label,
        "threads": threads,
        "size_mb": round(size_mb, 2),
        "load_sec": round(load_sec, 2),
        "utterances": len(items),
        "total_audio_sec": round(total_dur, 2),
        "total_infer_sec": round(total_time, 2),
        "rtf": round(avg_rtf, 4),
        "cer": round(avg_cer, 4),
        "details": details,
    }


def eval_sherpa_streaming(items: Sequence[UtteranceItem], model_dir: str, threads: int = 2) -> dict:
    import soundfile as sf
    from asr.sherpa_asr import SherpaStreamingASR
    from core.interfaces import FRAME_SAMPLES, SAMPLE_RATE

    model_dir = os.path.expanduser(model_dir)
    label = f"Zipformer-zh-14M int8 (streaming, {threads}T)"
    print(f"\n[Bench] Loading {label}...", flush=True)
    t_load0 = time.perf_counter()
    asr = SherpaStreamingASR(model_dir=model_dir, num_threads=threads)
    load_sec = time.perf_counter() - t_load0

    size_bytes = sum(
        p.stat().st_size for p in Path(os.path.expanduser(model_dir)).rglob("*") if p.is_file()
    )
    size_mb = size_bytes / (1024.0 * 1024.0)

    total_dur = 0.0
    total_time = 0.0
    total_edits = 0
    total_chars = 0
    details = []

    for it in items:
        data, sr = sf.read(it.wav_path, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        if sr != SAMPLE_RATE:
            new_len = int(round(len(data) * SAMPLE_RATE / sr))
            data = np.interp(
                np.linspace(0.0, 1.0, new_len, endpoint=False),
                np.linspace(0.0, 1.0, len(data), endpoint=False),
                data,
            ).astype(np.float32)
        pcm16 = np.clip(data * 32767.0, -32768, 32767).astype(np.int16)
        dur = len(pcm16) / float(SAMPLE_RATE)

        asr.reset()
        t0 = time.perf_counter()
        for off in range(0, len(pcm16), FRAME_SAMPLES):
            chunk = pcm16[off : off + FRAME_SAMPLES]
            if len(chunk) < FRAME_SAMPLES:
                chunk = np.pad(chunk, (0, FRAME_SAMPLES - len(chunk)))
            asr.feed(chunk)
        # Feed 0.4s tail silence to flush final streaming tokens
        zero_frame = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        for _ in range(20):
            asr.feed(zero_frame)
        hyp = asr.final()
        dt = time.perf_counter() - t0

        cer, edits, nchars = compute_cer(it.ref_text, hyp)
        total_dur += dur
        total_time += dt
        total_edits += edits
        total_chars += nchars
        details.append((os.path.basename(it.wav_path), it.ref_text, hyp, cer, dt, dur))
        print(f"  {os.path.basename(it.wav_path):22s} | CER={cer:.3f} | RTF={dt/dur:.3f} | hyp={hyp}", flush=True)

    avg_cer = total_edits / max(total_chars, 1)
    avg_rtf = total_time / max(total_dur, 1e-6)
    return {
        "system": label,
        "threads": threads,
        "size_mb": round(size_mb, 2),
        "load_sec": round(load_sec, 2),
        "utterances": len(items),
        "total_audio_sec": round(total_dur, 2),
        "total_infer_sec": round(total_time, 2),
        "rtf": round(avg_rtf, 4),
        "cer": round(avg_cer, 4),
        "details": details,
    }


def eval_silero_vad(items: Sequence[UtteranceItem], vad_path: str) -> dict:
    import soundfile as sf
    from asr.sherpa_asr import SileroVAD
    from core.interfaces import FRAME_SAMPLES, SAMPLE_RATE

    vad = SileroVAD(os.path.expanduser(vad_path), num_threads=1)
    n_frames = 0
    t0 = time.perf_counter()
    for it in items:
        data, sr = sf.read(it.wav_path, dtype="float32")
        if data.ndim > 1:
            data = data.mean(axis=1)
        pcm16 = np.clip(data * 32767.0, -32768, 32767).astype(np.int16)
        vad.reset()
        for off in range(0, len(pcm16) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
            vad.is_speech(pcm16[off : off + FRAME_SAMPLES])
            n_frames += 1
    dt = time.perf_counter() - t0
    ms_per_frame = (dt * 1000.0) / max(n_frames, 1)
    audio_sec = n_frames * 0.02
    return {
        "frames": n_frames,
        "ms_per_20ms_frame": round(ms_per_frame, 3),
        "rtf": round(dt / max(audio_sec, 1e-6), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="成员 1 ASR/VAD 一键评测（输出 CSV 与 Markdown 表）")
    parser.add_argument("--manifest", required=True, help="D1 manifest.tsv 路径")
    parser.add_argument("--wenet-dir", default="~/baselines/wenet")
    parser.add_argument("--sherpa-dir", default="~/models/sherpa/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23")
    parser.add_argument("--vad-model", default="~/models/sherpa/silero_vad.onnx")
    parser.add_argument("--extra-wav", default="~/baselines/wenet/data/BAC009S0724W0121.wav")
    parser.add_argument("--extra-ref", default="广州市房地产中介协会分析")
    parser.add_argument("--out-csv", default="asr/results/bench_asr_pi4b.csv")
    parser.add_argument("--out-md", default="asr/results/bench_asr_pi4b.md")
    args = parser.parse_args()

    items = load_manifest(
        args.manifest,
        extra_wav=os.path.expanduser(args.extra_wav),
        extra_ref=args.extra_ref,
    )
    if not items:
        raise RuntimeError(f"No valid wav files found from {args.manifest}")
    print(f"Loaded {len(items)} evaluation utterances.", flush=True)

    rows = [
        eval_wenet_variant(items, args.wenet_dir, "attention", quantize_int8=False, threads=4),
        eval_wenet_variant(items, args.wenet_dir, "ctc_greedy_search", quantize_int8=False, threads=4),
        eval_wenet_variant(items, args.wenet_dir, "ctc_prefix_beam_search", quantize_int8=False, threads=4),
        eval_wenet_variant(items, args.wenet_dir, "ctc_greedy_search", quantize_int8=True, threads=4),
        eval_wenet_variant(items, args.wenet_dir, "attention", quantize_int8=True, threads=4),
        eval_sherpa_streaming(items, args.sherpa_dir, threads=2),
    ]
    vad_stats = eval_silero_vad(items, args.vad_model)
    print(f"\n[VAD] Silero VAD (1T): {vad_stats}", flush=True)

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = ["system", "threads", "size_mb", "load_sec", "utterances", "total_audio_sec", "total_infer_sec", "rtf", "cer"]
    with open(out_csv, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in rows:
            writer.writerow({k: r[k] for k in fieldnames})

    out_md = Path(args.out_md)
    lines = [
        "# 成员 1：树莓派 4B ASR / VAD 系统对比实测报告",
        "",
        f"- **测试集**：D1 真人录音 + 课程样例（共 {len(items)} 条，总时长 {rows[0]['total_audio_sec']} s）",
        f"- **Silero VAD（单线程）**：每 20 ms 帧平均耗时 **{vad_stats['ms_per_20ms_frame']} ms**，实测 RTF = **{vad_stats['rtf']}**（共测 {vad_stats['frames']} 帧）",
        "",
        "| 识别方案 | 线程 | 模型体积 (MB) | 加载耗时 (s) | 总推理耗时 (s) | 平均 RTF | 字错率 CER |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['system']} | {r['threads']} | {r['size_mb']:.2f} | {r['load_sec']:.2f} | "
            f"{r['total_infer_sec']:.2f} | **{r['rtf']:.3f}** | **{r['cer']*100:.2f}%** |"
        )
    out_md.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nSaved CSV -> {out_csv}\nSaved MD  -> {out_md}", flush=True)


if __name__ == "__main__":
    main()
