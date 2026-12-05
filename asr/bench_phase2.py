"""成员 1（阶段二）：流式 ASR 大小模型对比、单人模式附和语门控评测与 Silero VAD 阈值取舍曲线一键脚本。

支持在 PC 本机与树莓派 4B (`pi64`) 上零改动直接运行，输出标准 CSV 与 Markdown 汇报表格：
1. `--mode streaming`  : 对比小模型 (Zipformer-zh-14M) vs 更大精度中文流式模型 (Zipformer-bilingual-zh-en) (+ 可选热词增强)
2. `--mode backchannel`: 在 D6-A (附和) / D6-B (实质插话) 上用真实 VAD+流式ASR 仿真 single 两级软打断，输出误打断率、真打断召回率与决策延迟
3. `--mode vad`        : 扫描 Silero VAD 连续概率阈值 × trigger_frames，输出误触发率 vs 触发延迟取舍曲线 CSV
4. `--mode all`        : 一键运行全部可用评测

用法示例：
    python asr/bench_phase2.py --mode streaming --manifest outputs/d1_recordings_m1/manifest.tsv --d1-dir outputs/d1_recordings
    python asr/bench_phase2.py --mode all --manifest data/d1/manifest.tsv --d6-dir data/d6_phase2
"""

from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import soundfile as sf

from asr.backchannel import RuleBackchannelFilter
from asr.bench_asr import UtteranceItem, compute_cer, load_manifest
from asr.sherpa_asr import SherpaStreamingASR, SileroVAD
from core.interfaces import BackchannelFilter, FRAME_MS, FRAME_SAMPLES, SAMPLE_RATE


def load_audio_16k_int16(wav_path: str) -> Tuple[np.ndarray, float]:
    data, sr = sf.read(wav_path, dtype="float32")
    if data.ndim > 1:
        data = data.mean(axis=1)
    if sr != SAMPLE_RATE:
        new_len = int(round(len(data) * SAMPLE_RATE / float(sr)))
        data = np.interp(
            np.linspace(0.0, 1.0, new_len, endpoint=False),
            np.linspace(0.0, 1.0, len(data), endpoint=False),
            data,
        ).astype(np.float32)
    pcm16 = np.clip(data * 32767.0, -32768, 32767).astype(np.int16)
    return pcm16, len(pcm16) / float(SAMPLE_RATE)


def load_script_txt_dataset(folder: str) -> List[UtteranceItem]:
    """Also support numbered 1.wav..N.wav + script.txt layout."""
    base = Path(folder)
    script = base / "script.txt"
    items: List[UtteranceItem] = []
    if not script.is_file():
        return items
    for line in script.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or "." not in line:
            continue
        idx_s, text = line.split(".", 1)
        idx_s = idx_s.strip()
        if idx_s.isdigit():
            wp = base / f"{idx_s}.wav"
            if wp.is_file():
                items.append(UtteranceItem(str(wp), text.strip(), "d1"))
    return items


def load_d6_subset(d6_root: str, subset_prefix: str) -> List[UtteranceItem]:
    """Collect all `<subset_prefix>_*` folders (or direct `<subset_prefix>/`) under d6_root."""
    root = Path(os.path.expanduser(d6_root))
    if not root.is_dir():
        return []
    items: List[UtteranceItem] = []
    for sub in sorted(root.iterdir()):
        if not sub.is_dir():
            continue
        if sub.name == subset_prefix or sub.name.startswith(f"{subset_prefix}_"):
            mp = sub / "manifest.tsv"
            if mp.is_file():
                items.extend(load_manifest(mp))
    return items


def eval_streaming_model(
    items: Sequence[UtteranceItem],
    label: str,
    model_dir: str,
    *,
    threads: int = 2,
    use_int8: bool = True,
    hotwords_file: str = "",
    hotwords_score: float = 1.5,
) -> dict:
    model_dir = os.path.expanduser(model_dir)
    print(f"\n[Streaming Bench] Loading {label} (threads={threads}, int8={use_int8})...", flush=True)
    t_load0 = time.perf_counter()
    asr = SherpaStreamingASR(
        model_dir=model_dir,
        num_threads=threads,
        use_int8=use_int8,
        hotwords_file=hotwords_file,
        hotwords_score=hotwords_score,
    )
    load_sec = time.perf_counter() - t_load0
    size_mb = asr.model_size_mb()

    total_dur = 0.0
    total_time = 0.0
    total_edits = 0
    total_chars = 0
    details = []
    zero_frame = np.zeros(FRAME_SAMPLES, dtype=np.int16)

    for it in items:
        pcm16, dur = load_audio_16k_int16(it.wav_path)
        asr.reset()
        t0 = time.perf_counter()
        for off in range(0, len(pcm16), FRAME_SAMPLES):
            chunk = pcm16[off : off + FRAME_SAMPLES]
            if len(chunk) < FRAME_SAMPLES:
                chunk = np.pad(chunk, (0, FRAME_SAMPLES - len(chunk)))
            asr.feed(chunk)
        for _ in range(20):  # 0.4s tail silence
            asr.feed(zero_frame)
        hyp = asr.final()
        dt = time.perf_counter() - t0

        cer, edits, nchars = compute_cer(it.ref_text, hyp)
        total_dur += dur
        total_time += dt
        total_edits += edits
        total_chars += nchars
        details.append((os.path.basename(it.wav_path), it.ref_text, hyp, cer, dt, dur))
        print(
            f"  {os.path.basename(it.wav_path):24s} | CER={cer*100:5.1f}% | RTF={dt/dur:.3f} | hyp={hyp}",
            flush=True,
        )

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


def simulate_single_mode_gate(
    pcm16: np.ndarray,
    vad: SileroVAD,
    asr: SherpaStreamingASR,
    bc_filter: BackchannelFilter,
    *,
    vad_threshold: float = 0.5,
    trigger_frames: int = 6,
    preroll_frames: int = 40,
    max_ms: float = 700.0,
) -> Tuple[str, float, str]:
    """Mirror core/engine.py Stage 1+2 soft barge-in on a single clip.

    Returns: (outcome: 'barge_in' | 'backchannel' | 'no_trigger', decision_latency_ms, partial_text)
    """
    vad.reset()
    asr.reset()
    bc_filter.reset()

    # Pad 0.6s trailing silence so endpoint/silence recovery can settle
    padded = np.concatenate([pcm16, np.zeros(int(0.6 * SAMPLE_RATE), dtype=np.int16)])
    ring: List[np.ndarray] = []

    vad_hits = 0
    ducking = False
    duck_start_frame = 0
    ducking_speech_ms = 0
    ducking_silence_frames = 0
    first_speech_frame: Optional[int] = None

    n_frames = len(padded) // FRAME_SAMPLES
    for fi in range(n_frames):
        frame = padded[fi * FRAME_SAMPLES : (fi + 1) * FRAME_SAMPLES]
        ring.append(frame)
        if len(ring) > preroll_frames:
            ring.pop(0)

        prob = vad.is_speech(frame)
        if prob >= vad_threshold and first_speech_frame is None:
            first_speech_frame = fi

        if not ducking:
            if prob >= vad_threshold:
                vad_hits += 1
            else:
                vad_hits = 0
            if vad_hits >= trigger_frames:
                vad_hits = 0
                ducking = True
                duck_start_frame = fi
                ducking_speech_ms = trigger_frames * FRAME_MS
                ducking_silence_frames = 0
                asr.reset()
                bc_filter.reset()
                for pf in ring:
                    asr.feed(pf)
        else:
            asr.feed(frame)
            if prob >= vad_threshold:
                ducking_speech_ms += FRAME_MS
                ducking_silence_frames = 0
            else:
                ducking_silence_frames += 1

            partial = asr.partial()
            decision = bc_filter.classify(partial, float(ducking_speech_ms))
            if decision == "barge_in" or ducking_speech_ms >= max_ms:
                lat_ms = (fi - (first_speech_frame or duck_start_frame) + 1) * FRAME_MS
                return "barge_in", float(lat_ms), partial
            if decision == "backchannel" and (ducking_silence_frames >= 4 or asr.endpoint()):
                lat_ms = (fi - (first_speech_frame or duck_start_frame) + 1) * FRAME_MS
                return "backchannel", float(lat_ms), partial
            # Recovery guard if noise triggered ducking with empty ASR text
            if not partial.strip() and ducking_silence_frames >= 15:
                lat_ms = (fi - (first_speech_frame or duck_start_frame) + 1) * FRAME_MS
                return "backchannel", float(lat_ms), ""

    if ducking:
        partial = asr.partial()
        decision = bc_filter.classify(partial, float(ducking_speech_ms))
        lat_ms = (n_frames - (first_speech_frame or duck_start_frame)) * FRAME_MS
        return ("barge_in" if decision == "barge_in" else "backchannel"), float(lat_ms), partial
    return "no_trigger", 0.0, ""


def run_backchannel_bench(
    bc_items: Sequence[UtteranceItem],
    bi_items: Sequence[UtteranceItem],
    vad_path: str,
    asr_dir: str,
    *,
    threads: int = 2,
    vad_threshold: float = 0.5,
    trigger_frames: int = 6,
    max_ms: float = 700.0,
) -> List[dict]:
    from mocks.mock_modules import MockBackchannelFilter

    vad = SileroVAD(vad_path, threshold=vad_threshold, num_threads=1, continuous_prob=True)
    asr = SherpaStreamingASR(asr_dir, num_threads=threads)
    filters: List[Tuple[str, BackchannelFilter]] = [
        ("MockBackchannelFilter (exact-13)", MockBackchannelFilter(max_ms=max_ms)),
        ("RuleBackchannelFilter (no-homophone)", RuleBackchannelFilter(max_ms=max_ms, enable_homophone_norm=False)),
        ("RuleBackchannelFilter (full)", RuleBackchannelFilter(max_ms=max_ms, enable_homophone_norm=True)),
    ]

    summary_rows: List[dict] = []
    for fname, filt in filters:
        print(f"\n[Backchannel Bench] Filter = {fname}", flush=True)
        bc_false_barge = 0
        bc_total = len(bc_items)
        for it in bc_items:
            pcm, _ = load_audio_16k_int16(it.wav_path)
            out, lat, ptxt = simulate_single_mode_gate(
                pcm, vad, asr, filt, vad_threshold=vad_threshold, trigger_frames=trigger_frames, max_ms=max_ms
            )
            if out == "barge_in":
                bc_false_barge += 1
            print(f"  [D6-A] {os.path.basename(it.wav_path):24s} ref={it.ref_text:8s} -> {out:11s} ({lat:4.0f}ms) hyp={ptxt}")

        bi_hits = 0
        bi_latencies: List[float] = []
        bi_total = len(bi_items)
        for it in bi_items:
            pcm, _ = load_audio_16k_int16(it.wav_path)
            out, lat, ptxt = simulate_single_mode_gate(
                pcm, vad, asr, filt, vad_threshold=vad_threshold, trigger_frames=trigger_frames, max_ms=max_ms
            )
            if out == "barge_in":
                bi_hits += 1
                bi_latencies.append(lat)
            print(f"  [D6-B] {os.path.basename(it.wav_path):24s} ref={it.ref_text:14s} -> {out:11s} ({lat:4.0f}ms) hyp={ptxt}")

        false_rate = bc_false_barge / max(bc_total, 1)
        recall = bi_hits / max(bi_total, 1)
        mean_lat = float(np.mean(bi_latencies)) if bi_latencies else 0.0
        p95_lat = float(np.percentile(bi_latencies, 95)) if bi_latencies else 0.0
        summary_rows.append(
            {
                "filter": fname,
                "asr_model": Path(asr_dir).name,
                "d6a_total": bc_total,
                "d6a_false_barge_in": bc_false_barge,
                "d6a_false_barge_in_rate": round(false_rate, 4),
                "d6b_total": bi_total,
                "d6b_barge_in_hits": bi_hits,
                "d6b_barge_in_recall": round(recall, 4),
                "barge_in_mean_ms": round(mean_lat, 1),
                "barge_in_p95_ms": round(p95_lat, 1),
            }
        )
    return summary_rows


def run_vad_threshold_sweep(
    speech_items: Sequence[UtteranceItem],
    vad_path: str,
    *,
    thresholds: Sequence[float] = (0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8),
    trigger_frames_list: Sequence[int] = (4, 6, 8),
) -> List[dict]:
    """Precompute continuous Silero VAD probabilities once, then sweep (threshold, trigger_frames)."""
    vad = SileroVAD(vad_path, threshold=0.5, num_threads=1, continuous_prob=True)
    print(f"\n[VAD Sweep] Backend = {vad.backend}, speech clips = {len(speech_items)}", flush=True)

    # Precompute frame-level probabilities for all speech clips
    speech_probs: List[Tuple[str, np.ndarray]] = []
    total_frames = 0
    t0 = time.perf_counter()
    for it in speech_items:
        pcm, _ = load_audio_16k_int16(it.wav_path)
        vad.reset()
        probs = []
        for off in range(0, len(pcm) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
            probs.append(vad.is_speech(pcm[off : off + FRAME_SAMPLES]))
            total_frames += 1
        speech_probs.append((os.path.basename(it.wav_path), np.asarray(probs, dtype=np.float32)))
    dt = time.perf_counter() - t0
    print(f"  Evaluated {total_frames} frames in {dt*1000:.1f}ms ({dt*1000/max(total_frames,1):.3f} ms/frame)", flush=True)

    # Hard negative clips: pure silence, ambient noise, impulsive clicks, and faint
    # distant/residual speaker echo leakage (scaled speech + ambient noise) so the
    # threshold sweep reveals a realistic false-trigger vs. trigger-latency trade-off.
    rng = np.random.default_rng(42)
    neg_clips: List[np.ndarray] = [np.zeros(3 * SAMPLE_RATE, dtype=np.int16)]
    for amp in (40, 120, 300):
        neg_clips.append(np.clip(rng.normal(0, amp, 3 * SAMPLE_RATE), -32768, 32767).astype(np.int16))
    for amp in (800, 2000, 4000):
        clip = np.clip(rng.normal(0, 100, 3 * SAMPLE_RATE), -32768, 32767).astype(np.int16)
        clip[SAMPLE_RATE : SAMPLE_RATE + int(0.06 * SAMPLE_RATE)] = np.clip(
            rng.normal(0, amp, int(0.06 * SAMPLE_RATE)), -32768, 32767
        ).astype(np.int16)
        neg_clips.append(clip)
    # Add faint residual echo / distant chatter negatives built from attenuated speech + room noise
    if speech_items:
        sample_pcm, _ = load_audio_16k_int16(speech_items[0].wav_path)
        base_echo = sample_pcm[: min(len(sample_pcm), 3 * SAMPLE_RATE)].astype(np.float32)
        if len(base_echo) < 3 * SAMPLE_RATE:
            base_echo = np.pad(base_echo, (0, 3 * SAMPLE_RATE - len(base_echo)))
        for gain in (0.015, 0.025, 0.04, 0.06):
            noise = rng.normal(0, 120.0, len(base_echo))
            neg_clips.append(np.clip(base_echo * gain + noise, -32768, 32767).astype(np.int16))

    neg_probs: List[np.ndarray] = []
    for clip in neg_clips:
        vad.reset()
        probs = []
        for off in range(0, len(clip) - FRAME_SAMPLES + 1, FRAME_SAMPLES):
            probs.append(vad.is_speech(clip[off : off + FRAME_SAMPLES]))
        neg_probs.append(np.asarray(probs, dtype=np.float32))

    def first_trigger_frame(probs: np.ndarray, thr: float, k: int) -> Optional[int]:
        streak = 0
        for i, p in enumerate(probs):
            if p >= thr:
                streak += 1
                if streak >= k:
                    return i
            else:
                streak = 0
        return None

    rows: List[dict] = []
    for k in trigger_frames_list:
        for thr in thresholds:
            sp_hits = 0
            trig_lat_ms: List[float] = []
            for _, probs in speech_probs:
                fi = first_trigger_frame(probs, thr, k)
                if fi is not None:
                    sp_hits += 1
                    # Latency relative to first frame exceeding baseline 0.3
                    onset = int(np.argmax(probs >= 0.3)) if np.any(probs >= 0.3) else 0
                    trig_lat_ms.append(max(k * FRAME_MS, (fi - onset + 1) * FRAME_MS))

            neg_fp = sum(1 for probs in neg_probs if first_trigger_frame(probs, thr, k) is not None)
            rows.append(
                {
                    "vad_backend": vad.backend,
                    "trigger_frames": k,
                    "trigger_window_ms": k * FRAME_MS,
                    "vad_threshold": thr,
                    "speech_clips": len(speech_probs),
                    "speech_recall": round(sp_hits / max(len(speech_probs), 1), 4),
                    "mean_trigger_ms": round(float(np.mean(trig_lat_ms)), 1) if trig_lat_ms else 0.0,
                    "neg_clips": len(neg_probs),
                    "neg_false_triggers": neg_fp,
                    "neg_false_trigger_rate": round(neg_fp / max(len(neg_probs), 1), 4),
                }
            )
    return rows


def write_csv(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow({k: r[k] for k in fieldnames})


def main() -> None:
    parser = argparse.ArgumentParser(description="成员 1 阶段二综合评测（流式大小模型 / 附和门控 / VAD 阈值曲线）")
    parser.add_argument("--mode", choices=["streaming", "backchannel", "vad", "all"], default="all")
    parser.add_argument("--manifest", default="", help="D1 manifest.tsv path")
    parser.add_argument("--script-dir", default="", help="Alternative numbered WAV + script.txt folder")
    parser.add_argument("--extra-wav", default="", help="Optional extra WAV (e.g. BAC009S0724W0121.wav)")
    parser.add_argument("--extra-ref", default="广州市房地产中介协会分析")
    parser.add_argument("--d6-dir", default="data/d6_phase2", help="D6 Phase 2 recordings root")
    parser.add_argument("--sherpa-small", default="~/models/sherpa/sherpa-onnx-streaming-zipformer-zh-14M-2023-02-23")
    parser.add_argument("--sherpa-large", default="~/models/sherpa/sherpa-onnx-streaming-zipformer-bilingual-zh-en-2023-02-20")
    parser.add_argument("--sherpa-2025", default="~/models/sherpa/sherpa-onnx-streaming-zipformer-zh-int8-2025-06-30")
    parser.add_argument("--hotwords-file", default="asr/hotwords.txt")
    parser.add_argument("--bc-asr-model", default="", help="Optional override ASR model dir for backchannel bench (defaults to --sherpa-small)")
    parser.add_argument("--vad-model", default="~/models/sherpa/silero_vad.onnx")
    parser.add_argument("--out-dir", default="asr/results")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load ASR evaluation items (D1)
    d1_items: List[UtteranceItem] = []
    if args.manifest and os.path.isfile(os.path.expanduser(args.manifest)):
        d1_items = load_manifest(
            os.path.expanduser(args.manifest),
            extra_wav=os.path.expanduser(args.extra_wav) if args.extra_wav else "",
            extra_ref=args.extra_ref,
        )
    elif args.script_dir and os.path.isdir(os.path.expanduser(args.script_dir)):
        d1_items = load_script_txt_dataset(os.path.expanduser(args.script_dir))
        if args.extra_wav and os.path.isfile(os.path.expanduser(args.extra_wav)):
            d1_items.append(UtteranceItem(os.path.expanduser(args.extra_wav), args.extra_ref, "course_sample"))

    if args.mode in ("streaming", "all") and d1_items:
        rows: List[dict] = []
        small_dir = os.path.expanduser(args.sherpa_small)
        large_dir = os.path.expanduser(args.sherpa_large)
        m25_dir = os.path.expanduser(args.sherpa_2025)
        hw = os.path.expanduser(args.hotwords_file)

        if os.path.isdir(small_dir):
            rows.append(eval_streaming_model(d1_items, "Zipformer-zh-14M int8 (2T)", small_dir, threads=2, use_int8=True))
            if os.path.isfile(hw):
                rows.append(
                    eval_streaming_model(
                        d1_items, "Zipformer-zh-14M int8 + hotwords (2T)", small_dir, threads=2, use_int8=True, hotwords_file=hw
                    )
                )
        if os.path.isdir(large_dir):
            rows.append(
                eval_streaming_model(
                    d1_items, "Zipformer-bilingual-zh-en (enc/joi int8 + dec fp32, 2T)", large_dir, threads=2, use_int8=True
                )
            )
            if os.path.isfile(hw):
                rows.append(
                    eval_streaming_model(
                        d1_items,
                        "Zipformer-bilingual-zh-en + hotwords (2T)",
                        large_dir,
                        threads=2,
                        use_int8=True,
                        hotwords_file=hw,
                    )
                )
        if os.path.isdir(m25_dir):
            rows.append(
                eval_streaming_model(d1_items, "Zipformer-zh-2025 int8 (2T)", m25_dir, threads=2, use_int8=True)
            )

        if rows:
            fields = ["system", "threads", "size_mb", "load_sec", "utterances", "total_audio_sec", "total_infer_sec", "rtf", "cer"]
            write_csv(out_dir / "bench_streaming_compare.csv", rows, fields)
            md = [
                "# 成员 1（阶段二）：流式中文 ASR 大小模型对比",
                "",
                f"- 测试集：{len(d1_items)} 条（总时长 {rows[0]['total_audio_sec']} s）",
                "",
                "| 流式模型方案 | 线程 | 实际加载体积 (MB) | 加载耗时 (s) | 平均 RTF | 字错率 CER |",
                "| :--- | :---: | :---: | :---: | :---: | :---: |",
            ]
            for r in rows:
                md.append(
                    f"| {r['system']} | {r['threads']} | {r['size_mb']:.2f} | {r['load_sec']:.2f} | **{r['rtf']:.4f}** | **{r['cer']*100:.2f}%** |"
                )
            (out_dir / "bench_streaming_compare.md").write_text("\n".join(md) + "\n", encoding="utf-8")
            print(f"\nSaved -> {out_dir / 'bench_streaming_compare.csv'} & .md")

    if args.mode in ("backchannel", "all"):
        bc_items = load_d6_subset(args.d6_dir, "backchannel")
        bi_items = load_d6_subset(args.d6_dir, "barge_in")
        vad_p = os.path.expanduser(args.vad_model)
        if args.bc_asr_model:
            asr_p = os.path.expanduser(args.bc_asr_model)
        elif os.path.isdir(os.path.expanduser(args.sherpa_small)):
            asr_p = os.path.expanduser(args.sherpa_small)
        else:
            asr_p = os.path.expanduser(args.sherpa_large)
        if bc_items and bi_items and os.path.isfile(vad_p) and os.path.isdir(asr_p):
            bc_rows = run_backchannel_bench(bc_items, bi_items, vad_p, asr_p, threads=2)
            fields = [
                "filter", "asr_model", "d6a_total", "d6a_false_barge_in", "d6a_false_barge_in_rate",
                "d6b_total", "d6b_barge_in_hits", "d6b_barge_in_recall", "barge_in_mean_ms", "barge_in_p95_ms",
            ]
            write_csv(out_dir / "bench_backchannel.csv", bc_rows, fields)
            md = [
                "# 成员 1（阶段二）：single 模式附和语误打断率与真打断召回率评测",
                "",
                "| 判定器 | D6-A 附和误打断率 (↓ <10%) | D6-B 真打断召回率 (↑ ≥95%) | 均值决策延迟 (ms) | P95 决策延迟 (ms) |",
                "| :--- | :---: | :---: | :---: | :---: |",
            ]
            for r in bc_rows:
                md.append(
                    f"| {r['filter']} | **{r['d6a_false_barge_in_rate']*100:.1f}%** ({r['d6a_false_barge_in']}/{r['d6a_total']}) | "
                    f"**{r['d6b_barge_in_recall']*100:.1f}%** ({r['d6b_barge_in_hits']}/{r['d6b_total']}) | "
                    f"{r['barge_in_mean_ms']:.1f} | {r['barge_in_p95_ms']:.1f} |"
                )
            (out_dir / "bench_backchannel.md").write_text("\n".join(md) + "\n", encoding="utf-8")
            print(f"\nSaved -> {out_dir / 'bench_backchannel.csv'} & .md")
        else:
            print(f"\n[Backchannel Bench] Skipped (need D6 backchannel & barge_in clips under {args.d6_dir}).")

    if args.mode in ("vad", "all"):
        vad_p = os.path.expanduser(args.vad_model)
        vad_items = load_d6_subset(args.d6_dir, "backchannel") + load_d6_subset(args.d6_dir, "barge_in")
        if not vad_items:
            vad_items = d1_items
        if vad_items and os.path.isfile(vad_p):
            v_rows = run_vad_threshold_sweep(vad_items, vad_p)
            fields = [
                "vad_backend", "trigger_frames", "trigger_window_ms", "vad_threshold",
                "speech_clips", "speech_recall", "mean_trigger_ms",
                "neg_clips", "neg_false_triggers", "neg_false_trigger_rate",
            ]
            write_csv(out_dir / "bench_vad_curve.csv", v_rows, fields)
            md = [
                "# 成员 1（阶段二）：Silero VAD 阈值 × 连续帧取舍曲线",
                "",
                "| trigger_frames | 阈值 τ | 人声检出率 (↑) | 平均触发延迟 (ms) | 噪声/静音误触发率 (↓) |",
                "| :---: | :---: | :---: | :---: | :---: |",
            ]
            for r in v_rows:
                md.append(
                    f"| {r['trigger_frames']} ({r['trigger_window_ms']} ms) | {r['vad_threshold']:.1f} | "
                    f"{r['speech_recall']*100:.1f}% | {r['mean_trigger_ms']:.1f} | {r['neg_false_trigger_rate']*100:.1f}% |"
                )
            (out_dir / "bench_vad_curve.md").write_text("\n".join(md) + "\n", encoding="utf-8")
            print(f"\nSaved -> {out_dir / 'bench_vad_curve.csv'} & .md")


if __name__ == "__main__":
    main()
