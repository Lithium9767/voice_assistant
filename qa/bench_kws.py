"""成员 4：语音唤醒评测（`qa/bench_kws.py`）。

评测协议（报告里要写清样本量，否则数字没有意义）：

- **正样本**：`--pos-dir` 下每条 wav 只含一次唤醒词（建议 ≥ 30 条，覆盖 3 人以上、
  2 种距离、安静/带背景噪声各半）；
- **负样本**：`--neg-dir` 下是**不应触发**的语音（日常对话、其他人说话、电视/风扇噪声），
  统计“每小时误唤醒次数”，因此总时长建议 ≥ 1 小时（不足 1 小时会按比例外推，需注明）。

输出 `qa/results/bench_kws.csv`：唤醒率、误唤醒率（每小时）、平均触发位置、不同阈值下的取舍。

注意：本脚本需要 `sherpa-onnx` 与 KWS 模型（见 `qa/kws.py`），没有模型时直接给出安装指引。
"""

from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qa.kws import WakeWordSpotter  # noqa: E402

RESULTS_DIR = Path(__file__).resolve().parent / "results"


def read_wav(path: Path) -> Tuple[np.ndarray, int]:
    """读 wav 为 int16 单声道；优先 soundfile，缺失时退回标准库 wave。"""
    try:
        import soundfile as sf

        data, sr = sf.read(str(path), dtype="int16", always_2d=False)
        if data.ndim > 1:
            data = data[:, 0]
        return data, sr
    except ImportError:
        import wave

        with wave.open(str(path), "rb") as w:
            sr = w.getframerate()
            raw = w.readframes(w.getnframes())
        return np.frombuffer(raw, dtype=np.int16), sr


def list_wavs(d: Path) -> List[Path]:
    if not d.is_dir():
        return []
    exts = {".wav", ".WAV"}
    return sorted(p for p in d.iterdir() if p.suffix in exts)


def run_one(spotter: WakeWordSpotter, samples: np.ndarray, sr: int) -> Tuple[bool, float]:
    """把整段音频喂进去，返回 (是否触发, 触发点相对位置 0~1)。"""
    if sr != 16000:
        raise ValueError(f"只支持 16 kHz 音频，收到 {sr} Hz：请先用 ffmpeg 重采样")
    spotter.reset()
    total = max(1, len(samples))
    # 每 20 ms 一帧喂入，与 engine 的实时帧率一致
    step = 320
    triggered = False
    pos = 1.0
    for i in range(0, len(samples), step):
        frame = samples[i : i + step]
        word = spotter.feed(frame)
        if word:
            triggered = True
            pos = min(1.0, (i + step) / total)
            break
    return triggered, pos


def evaluate(model_dir: str, keywords_file: Optional[str], pos_dir: Path, neg_dir: Path,
             boost: float, threshold: float, threads: int) -> dict:
    pos = list_wavs(pos_dir)
    neg = list_wavs(neg_dir)
    if not pos or not neg:
        raise SystemExit(f"样本不足：正样本 {len(pos)} 条，负样本 {len(neg)} 条（--pos-dir / --neg-dir）")

    spotter = WakeWordSpotter(model_dir, keywords_file=keywords_file, boost=boost,
                              threshold=threshold, threads=threads)
    hits, positions = 0, []
    t0 = time.perf_counter()
    for p in pos:
        samples, sr = read_wav(p)
        ok, where = run_one(spotter, samples, sr)
        hits += int(ok)
        if ok:
            positions.append(where)

    fa, neg_seconds = 0, 0.0
    for p in neg:
        samples, sr = read_wav(p)
        neg_seconds += len(samples) / float(sr)
        ok, _ = run_one(spotter, samples, sr)
        fa += int(ok)
    elapsed = time.perf_counter() - t0

    hours = neg_seconds / 3600.0 if neg_seconds > 0 else 0.0
    return {
        "boost": boost,
        "threshold": threshold,
        "pos_n": len(pos),
        "wake_rate": hits / max(1, len(pos)),
        "neg_n": len(neg),
        "neg_hours": round(hours, 3),
        "false_alarms": fa,
        "fa_per_hour": round(fa / hours, 2) if hours > 0 else float("nan"),
        "mean_trigger_pos": round(float(np.mean(positions)), 3) if positions else float("nan"),
        "eval_seconds": round(elapsed, 2),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="KWS 唤醒率 / 误唤醒率评测")
    parser.add_argument("--model-dir", default=os.environ.get(
        "QA_KWS_MODEL_DIR", str(Path.home() / "models" / "kws")))
    parser.add_argument("--keywords-file", default=None)
    parser.add_argument("--pos-dir", default="assets/kws/pos")
    parser.add_argument("--neg-dir", default="assets/kws/neg")
    parser.add_argument("--thresholds", nargs="+", type=float, default=[0.20, 0.25, 0.35, 0.45])
    parser.add_argument("--boost", type=float, default=2.0)
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--out", default=str(RESULTS_DIR / "bench_kws.csv"))
    args = parser.parse_args(argv)

    try:
        import sherpa_onnx  # noqa: F401
    except ImportError:
        print("需要先安装 sherpa-onnx：pip install sherpa-onnx", file=sys.stderr)
        return 3

    rows = []
    for th in args.thresholds:
        try:
            row = evaluate(args.model_dir, args.keywords_file, Path(args.pos_dir),
                           Path(args.neg_dir), args.boost, th, args.threads)
        except (FileNotFoundError, ImportError) as exc:
            print(f"[ERROR] {exc}", file=sys.stderr)
            return 2
        rows.append(row)
        print(f"  threshold={th:.2f} 唤醒率={row['wake_rate']:.3f} "
              f"误唤醒={row['fa_per_hour']}/h 触发位置={row['mean_trigger_pos']:.2f}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"已写出：{out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
