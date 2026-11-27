"""KWS 自检与实测（`qa/bench_kws_selftest.py`）。

用**KWS 模型包自带的真人录音**做闭环验证，不需要自己录音就能确认三件事：

1. 模型、tokens、keywords 格式都对；
2. 唤醒阈值该取多少（阈值扫描）；
3. 无关语音上会不会误唤醒（用自定义唤醒词去跑同一批录音）。

模型自带的 `test_wavs/`（7 段真人 16 kHz 录音）以及与其内容对应的 `test_wavs/test_keywords.txt`，
是官方给的"标准答案"，正好当正样本组；自定义唤醒词（默认「你好小派」）当反样本组。

用法：
    python qa/bench_kws_selftest.py --model-dir ~/models/kws \
        --keywords ~/models/kws/keywords.txt

    # 没有自己的 keywords.txt 时，脚本会现场生成（需要 pypinyin）
    python qa/bench_kws_selftest.py --model-dir ~/models/kws --word 你好小派

输出：`qa/results/kws_selftest.json`，并把结果打成表。
"""

from __future__ import annotations

import argparse
import glob
import json
from pathlib import Path

import numpy as np

RESULTS = Path(__file__).resolve().parent / "results" / "kws_selftest.json"


def pick(model_dir: Path, kind: str) -> str:
    """优先选 epoch-12 的 int8 变体，并保证 encoder/decoder/joiner 同一套。"""
    for epoch in ("12", "99"):
        for suffix in (".int8.onnx", ".onnx"):
            p = model_dir / f"{kind}-epoch-{epoch}-avg-{2 if epoch == '12' else 1}-chunk-16-left-64{suffix}"
            if p.is_file():
                return str(p)
    hits = sorted(glob.glob(str(model_dir / f"{kind}-*.onnx")))
    if not hits:
        raise FileNotFoundError(f"{model_dir} 下没有 {kind}*.onnx")
    return hits[0]


def build(model_dir: Path, keywords: Path, threshold: float, score: float = 2.0):
    import sherpa_onnx

    return sherpa_onnx.KeywordSpotter(
        tokens=str(model_dir / "tokens.txt"),
        encoder=pick(model_dir, "encoder"),
        decoder=pick(model_dir, "decoder"),
        joiner=pick(model_dir, "joiner"),
        keywords_file=str(keywords),
        num_threads=2,
        max_active_paths=4,
        keywords_score=score,
        keywords_threshold=threshold,
        provider="cpu",
    )


def read_wav(path: Path) -> np.ndarray:
    """读 wav → 16 kHz float32 单声道；采样率不是 16k 时自动重采样。

    注意：重采样只能保留原音频带宽（22.05k → 16k 仍有 0–8 kHz，够 KWS 用；
    而 8k 音频上采样到 16k 是"假装有高频"，实测会把唤醒率打掉一大半，见 README §7）。
    """
    import soundfile as sf

    data, sr = sf.read(str(path), dtype="float32", always_2d=False)
    if data.ndim > 1:
        data = data[:, 0]
    if sr == 16000:
        return data
    try:
        from math import gcd

        from scipy.signal import resample_poly

        g = gcd(int(sr), 16000)
        return resample_poly(data, 16000 // g, int(sr) // g).astype(np.float32)
    except ImportError:  # 没有 scipy 就退化为线性插值
        n = len(data)
        idx = np.arange(0, n - 1, sr / 16000.0)
        return np.interp(idx, np.arange(n), data).astype(np.float32)


def run_once(spotter, samples: np.ndarray) -> list[str]:
    stream = spotter.create_stream()
    # 前后各补静音，模拟真实场景里的静音段
    pad_head = np.zeros(int(0.3 * 16000), dtype=np.float32)
    pad_tail = np.zeros(int(0.5 * 16000), dtype=np.float32)
    stream.accept_waveform(sample_rate=16000, waveform=np.concatenate([pad_head, samples, pad_tail]))
    stream.input_finished()
    hits: list[str] = []
    while spotter.is_ready(stream):
        spotter.decode_stream(stream)
        r = spotter.get_result(stream)
        if r:
            hits.append(r)
            spotter.reset_stream(stream)
    return hits


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="KWS 自检（用模型自带真人录音）")
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--keywords", default=None, help="自定义唤醒词文件；缺省则现场生成")
    ap.add_argument("--word", default="你好小派")
    ap.add_argument("--score", type=float, default=2.0)
    ap.add_argument("--thresholds", nargs="+", type=float, default=[0.20, 0.25, 0.30, 0.35, 0.45])
    ap.add_argument("--extra-neg-dir", nargs="*", default=[],
                    help="额外负样本目录（真人语音，任意采样率，会自动重采样到 16k）")
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args(argv)

    md = Path(args.model_dir).expanduser()
    wav_dir = md / "test_wavs"
    pos_keywords = wav_dir / "test_keywords.txt"
    if not pos_keywords.is_file():
        print(f"缺少官方测试关键词：{pos_keywords}（该模型包未附带 test_wavs）")
        return 2

    if args.keywords:
        neg_keywords = Path(args.keywords).expanduser()
    else:
        from qa.make_keywords import build_keywords_file, load_tokens

        neg_keywords = md / "keywords_selftest.txt"
        build_keywords_file([args.word], load_tokens(md / "tokens.txt"), neg_keywords)
        print(f"已生成自定义关键词：{neg_keywords}")

    wavs = sorted(wav_dir.glob("*.wav"))
    samples = {w.name: read_wav(w) for w in wavs}
    total_sec = sum(len(s) / 16000 for s in samples.values())
    expected = [
        ln.split("@", 1)[1].strip()
        for ln in pos_keywords.read_text(encoding="utf-8").splitlines()
        if "@" in ln
    ]

    rows = []
    # 额外负样本：真人语音（任意采样率，自动重采样到 16k），用于估"每小时误唤醒"
    extra_wavs = []
    for d in args.extra_neg_dir:
        dd = Path(d).expanduser()
        if not dd.is_dir():
            print(f"[warn] 忽略不存在的负样本目录：{dd}")
            continue
        extra_wavs.extend(sorted(dd.glob("*.wav")))
    extra_samples = {str(p): read_wav(p) for p in extra_wavs}
    extra_sec = sum(len(s) / 16000 for s in extra_samples.values())
    if extra_samples:
        print(f"\n额外真人负样本：{len(extra_samples)} 条 / {extra_sec/60:.2f} 分钟")

    for th in args.thresholds:
        pos = build(md, pos_keywords, th, args.score)
        hits = {name: run_once(pos, data) for name, data in samples.items()}
        found = {k for v in hits.values() for k in v}
        files_hit = sum(1 for v in hits.values() if v)

        neg = build(md, neg_keywords, th, args.score)
        fa = sum(1 for data in samples.values() if run_once(neg, data))

        extra_fa = 0
        if extra_samples:
            extra_fa = sum(1 for data in extra_samples.values() if run_once(neg, data))

        rows.append({
            "threshold": th,
            "keyword_recall": round(len(found & set(expected)) / max(1, len(expected)), 3),
            "keywords_found": len(found & set(expected)),
            "keywords_expected": len(expected),
            "files_triggered": files_hit,
            "files_total": len(samples),
            "false_alarm_files": fa,
            "false_alarm_rate": round(fa / max(1, len(samples)), 3),
            "audio_seconds": round(total_sec, 1),
            "missed": sorted(set(expected) - found),
            "real_neg_files": len(extra_samples),
            "real_neg_seconds": round(extra_sec, 1),
            "real_neg_false_alarms": extra_fa,
            "real_neg_fa_per_hour": round(extra_fa / (extra_sec / 3600), 2) if extra_sec else None,
            # 0 次触发 ≠ 0 次/小时：用 rule of three 给 95% 置信上界（3/样本时长），样本越短上界越松
            "real_neg_fa_per_hour_upper95": round(3.0 / (extra_sec / 3600), 1) if extra_sec else None,
        })

    print(f"\n音频：{len(samples)} 段真人录音 / {total_sec:.1f}s；期望唤醒词 {len(expected)} 个")
    print(f"正样本组关键词：{pos_keywords.name}   反样本组：{neg_keywords.name}")
    print(f"{'th':>5} {'词召回':>8} {'文件触发':>9} {'误唤醒':>7} {'真人负样本误唤醒':>14}")
    for r in rows:
        extra = (f"{r['real_neg_false_alarms']}/{r['real_neg_files']} "
                 f"({r['real_neg_fa_per_hour']}/h)") if r["real_neg_files"] else "-"
        print(f"{r['threshold']:>5.2f} {r['keyword_recall']:>8.3f} "
              f"{r['files_triggered']:>4}/{r['files_total']:<4} {r['false_alarm_files']:>7} {extra:>14}")
    for r in rows:
        if r["missed"]:
            print(f"  th={r['threshold']:.2f} 漏检：{r['missed']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    best = max(rows, key=lambda r: (r["keyword_recall"], -r["false_alarm_rate"]))
    print(f"\n推荐阈值：{best['threshold']:.2f}（词召回 {best['keyword_recall']:.3f}，误唤醒 {best['false_alarm_files']}）")
    print(f"已写出 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
