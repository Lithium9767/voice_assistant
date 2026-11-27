"""成员 4：检索后端一键跑分（`qa/bench_qa.py`，输出标准 CSV）。

在仓库根目录执行：

    python qa/bench_qa.py --backends all --threads 4
    python qa/bench_qa.py --backends bm25 tfidf lsa
    python qa/bench_qa.py --backends bge --model-dir ~/models/bge-small-zh-v1.5

输出：
- `qa/results/bench_qa.csv`         主表（Top-1 / Top-3 / MRR / 阈值指标 / 延迟 / 索引体积）
- `qa/results/threshold_curve.csv`  分数阈值扫描（供报告画“阈值取舍曲线”）
- `qa/results/bench_qa.md`          可直接贴进报告的 Markdown 表
- `qa/data/calibration.json`        各路分数标定参数（供运行时 `LocalQA` 复用）

指标口径：
- Top-1 / Top-3 / MRR@5 只在 **60 条可答 query** 上统计（超纲 query 没有 gold）；
- `recall@t` = 可答 query 中“过了阈值且 Top-1 命中”的比例；
- `false_accept@t` = 超纲 query 中“过了阈值”的比例（越低越好）；
- `precision@t` = 过阈值且回答正确的比例 / 所有过阈值的比例。
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
import sys
import time
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qa.local_qa import CALIBRATION_JSON, DEV_CSV, LocalQA, load_qa_pairs  # noqa: E402
from qa.retrievers import available_backends  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
EVAL_CSV = DATA_DIR / "qa_eval.csv"


def default_model_dir() -> str:
    return os.environ.get("QA_BGE_MODEL_DIR", str(Path.home() / "models" / "bge-small-zh-v1.5"))


def collect_predictions(qa: LocalQA, eval_rows: Sequence[Tuple[str, int]], topk: int = 5) -> List[dict]:
    """对每条 query 取 top-k 结果并记录单条延迟（毫秒）。"""
    out = []
    for query, gold in eval_rows:
        t0 = time.perf_counter()
        hits = qa.retrieve(query, topk=topk)
        dt = (time.perf_counter() - t0) * 1000.0
        preds = [int(h["idx"]) for h in hits]
        scores = [float(h["score"]) for h in hits]
        raws = [float(h["raw_score"]) for h in hits]
        out.append(
            {
                "query": query,
                "gold": gold,
                "preds": preds,
                "scores": scores,
                "raws": raws,
                "latency_ms": dt,
            }
        )
    return out


def ranking_metrics(preds_rows: Sequence[dict]) -> Dict[str, float]:
    answerable = [r for r in preds_rows if r["gold"] >= 0]
    if not answerable:
        return {"top1": 0.0, "top3": 0.0, "mrr5": 0.0, "n_answerable": 0}
    top1 = sum(1 for r in answerable if r["preds"] and r["preds"][0] == r["gold"]) / len(answerable)
    top3 = sum(1 for r in answerable if r["gold"] in r["preds"][:3]) / len(answerable)
    mrr = 0.0
    for r in answerable:
        if r["gold"] in r["preds"]:
            mrr += 1.0 / (r["preds"].index(r["gold"]) + 1)
    mrr /= len(answerable)
    return {"top1": top1, "top3": top3, "mrr5": mrr, "n_answerable": len(answerable)}


def threshold_metrics(preds_rows: Sequence[dict], t: float) -> Dict[str, float]:
    """在给定标定分数阈值 t 下统计回答行为。"""
    ans = [r for r in preds_rows if r["gold"] >= 0]
    ood = [r for r in preds_rows if r["gold"] < 0]

    def top1_score(r):
        return r["scores"][0] if r["scores"] else 0.0

    answered = [r for r in preds_rows if top1_score(r) >= t]
    correct_answerable = [r for r in ans if top1_score(r) >= t and r["preds"] and r["preds"][0] == r["gold"]]
    wrong_answerable = [r for r in ans if top1_score(r) >= t and r["preds"] and r["preds"][0] != r["gold"]]
    false_accept = [r for r in ood if top1_score(r) >= t]

    recall = len(correct_answerable) / max(1, len(ans))
    fa = len(false_accept) / max(1, len(ood))
    n_ans_answered = len(correct_answerable) + len(wrong_answerable)
    precision = len(correct_answerable) / max(1, n_ans_answered)
    f1 = 0.0 if recall + precision == 0 else 2 * recall * precision / (recall + precision)
    return {
        "recall": recall,
        "false_accept": fa,
        "precision": precision,
        "f1": f1,
        "answered_rate": len(answered) / max(1, len(preds_rows)),
    }


def best_threshold(preds_rows: Sequence[dict], grid: Sequence[float]) -> Tuple[float, Dict[str, float]]:
    best_t, best = 0.5, None
    for t in grid:
        m = threshold_metrics(preds_rows, t)
        # 以 F1 为主，兼顾误答率（false_accept 权重 0.5）
        obj = m["f1"] - 0.5 * m["false_accept"]
        if best is None or obj > best[0]:
            best = (obj, m)
            best_t = t
    return best_t, best[1]


def latency_stats(preds_rows: Sequence[dict]) -> Dict[str, float]:
    lat = sorted(r["latency_ms"] for r in preds_rows)
    if not lat:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    return {
        "mean_ms": statistics.fmean(lat),
        "p50_ms": lat[int(0.50 * (len(lat) - 1))],
        "p95_ms": lat[int(0.95 * (len(lat) - 1))],
        "max_ms": lat[-1],
    }


def evaluate_backend(
    backend: str,
    eval_rows: Sequence[Tuple[str, int]],
    model_dir: str,
    threads: int,
    threshold: float,
    use_instruction: bool = False,
    hybrid_weight: float = 0.4,
    verbose: bool = True,
):
    extra = {}
    if backend in {"bge", "hybrid"}:
        extra["model_dir"] = model_dir
    if backend == "bge":
        extra["use_instruction"] = use_instruction
    if backend == "hybrid":
        extra["weight_lexical"] = hybrid_weight
        extra["use_instruction"] = use_instruction
    qa = LocalQA(backend=backend, threads=threads, **extra)

    label = backend
    if backend == "bge" and use_instruction:
        label = "bge+instr"
    elif backend == "hybrid":
        label = f"hybrid(w={hybrid_weight:g})"

    # 预热：把 jieba 词典、ONNX session、首条推理的固定开销排除在延迟统计外
    qa.answer("预热查询")
    qa.answer("图书馆几点开门")

    rows = collect_predictions(qa, eval_rows)
    ranking = ranking_metrics(rows)
    lat = latency_stats(rows)
    grid = [round(0.05 * i, 2) for i in range(1, 20)]
    curve = [(t, threshold_metrics(rows, t)) for t in grid]
    t_best, m_best = best_threshold(rows, grid)
    m_cfg = threshold_metrics(rows, threshold)

    result = {
        "backend": label,
        "calib_key": f"{backend}|{qa.tokenize_mode}",
        "tokenize": qa.tokenize_mode,
        "docs": len(qa.questions),
        "top1": ranking["top1"],
        "top3": ranking["top3"],
        "mrr5": ranking["mrr5"],
        "recall@cfg": m_cfg["recall"],
        "false_accept@cfg": m_cfg["false_accept"],
        "precision@cfg": m_cfg["precision"],
        "f1@cfg": m_cfg["f1"],
        "best_threshold": t_best,
        "recall@best": m_best["recall"],
        "false_accept@best": m_best["false_accept"],
        "precision@best": m_best["precision"],
        "f1@best": m_best["f1"],
        "mean_ms": lat["mean_ms"],
        "p50_ms": lat["p50_ms"],
        "p95_ms": lat["p95_ms"],
        "max_ms": lat["max_ms"],
        "index_kb": qa.retriever.index_bytes / 1024.0,
        "fit_s": qa.fit_seconds,
        "calib_a": qa.calibrator.a,
        "calib_b": qa.calibrator.b,
    }
    if verbose:
        print(
            f"[{label:14s}] Top1={result['top1']:.3f} Top3={result['top3']:.3f} "
            f"MRR={result['mrr5']:.3f} "
            f"R@{threshold:.2f}={result['recall@cfg']:.3f} "
            f"FA={result['false_accept@cfg']:.3f} "
            f"P={result['precision@cfg']:.3f} "
            f"p95={result['p95_ms']:.1f}ms idx={result['index_kb']:.0f}KB",
            flush=True,
        )
    return result, curve


def write_csv(path: Path, rows: Sequence[dict], fields: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(fields), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items()})


def write_markdown(path: Path, rows: Sequence[dict], threshold: float) -> None:
    lines = [
        f"# 检索后端对比（评测集：`qa/data/qa_eval.csv`，阈值 t={threshold:.2f}）",
        "",
        "| backend | 分词 | Top-1 | Top-3 | MRR@5 | 召回@t | 误答@t | 精确率@t | p95 延迟 | 索引 |",
        "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: | --: |",
    ]
    for r in rows:
        lines.append(
            f"| `{r['backend']}` | {r['tokenize']} | {r['top1']:.3f} | {r['top3']:.3f} | "
            f"{r['mrr5']:.3f} | {r['recall@cfg']:.3f} | {r['false_accept@cfg']:.3f} | "
            f"{r['precision@cfg']:.3f} | {r['p95_ms']:.1f} ms | {r['index_kb']:.0f} KB |"
        )
    lines.append("")
    lines.append("> 延迟为本机（x86）实测，树莓派上需按 CPU 频率差异重新标定；索引体积是树莓派侧常驻成本。")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="QA 检索后端跑分")
    parser.add_argument("--backends", nargs="+", default=["all"],
                        help=f"可选 {available_backends()} 或 all")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--model-dir", default=default_model_dir())
    parser.add_argument("--threshold", type=float, default=0.65,
                        help="与 config.yaml 的 qa.score_threshold 对齐")
    parser.add_argument("--bge-instruction", action="store_true",
                        help="给 bge 的 query 加官方检索指令前缀（实测在本任务上会降低区分度）")
    parser.add_argument("--hybrid-weight", type=float, default=0.4,
                        help="混合检索中词面一路的权重")
    parser.add_argument("--eval", default=str(EVAL_CSV))
    parser.add_argument("--out-dir", default=str(RESULTS_DIR))
    args = parser.parse_args(argv)

    backends = available_backends() if args.backends == ["all"] else args.backends
    eval_rows = load_qa_pairs(args.eval)
    if not eval_rows:
        print(f"评测集为空：{args.eval}", file=sys.stderr)
        return 2
    print(f"评测集 {args.eval}：{len(eval_rows)} 条"
          f"（可答 {sum(1 for _, g in eval_rows if g >= 0)} / 超纲 {sum(1 for _, g in eval_rows if g < 0)}）")

    results, curves = [], []
    for backend in backends:
        try:
            res, curve = evaluate_backend(
                backend,
                eval_rows,
                args.model_dir,
                args.threads,
                args.threshold,
                use_instruction=args.bge_instruction,
                hybrid_weight=args.hybrid_weight,
            )
        except FileNotFoundError as exc:
            print(f"[skip] {backend}: {exc}", file=sys.stderr)
            continue
        results.append(res)
        for t, m in curve:
            curves.append(
                {
                    "backend": res["backend"],
                    "threshold": t,
                    "recall": m["recall"],
                    "false_accept": m["false_accept"],
                    "precision": m["precision"],
                    "f1": m["f1"],
                    "answered_rate": m["answered_rate"],
                }
            )

    if not results:
        print("没有可用后端，请检查依赖（jieba / onnxruntime）与 --model-dir", file=sys.stderr)
        return 1

    results.sort(key=lambda r: -r["mrr5"])
    out_dir = Path(args.out_dir)
    fields = list(results[0].keys())
    write_csv(out_dir / "bench_qa.csv", results, fields)
    write_csv(out_dir / "threshold_curve.csv", curves,
              ["backend", "threshold", "recall", "false_accept", "precision", "f1", "answered_rate"])
    write_markdown(out_dir / "bench_qa.md", results, args.threshold)

    # 落盘标定参数，运行时 LocalQA 直接复用（避免每次启动都重新标定）
    calib = {}
    for r in results:
        if str(r["backend"]).endswith("+instr"):
            continue  # 只是消融对照，不作为运行时默认
        key = str(r["calib_key"])
        calib[key] = {"a": round(float(r["calib_a"]), 6), "b": round(float(r["calib_b"]), 6)}
    if CALIBRATION_JSON.is_file():
        try:
            old = json.loads(CALIBRATION_JSON.read_text(encoding="utf-8"))
            calib = {**old, **calib}
        except json.JSONDecodeError:
            pass
    CALIBRATION_JSON.write_text(json.dumps(calib, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n已写出：{out_dir / 'bench_qa.csv'}")
    print(f"        {out_dir / 'threshold_curve.csv'}")
    print(f"        {out_dir / 'bench_qa.md'}")
    print(f"        {CALIBRATION_JSON}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
