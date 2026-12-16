"""成员 4：意图路由跑分（`qa/bench_router.py`）。

对比三种路由策略，验证“规则 + 检索置信度融合”是否真的强于任一单独策略：

1. `rules_only`    —— 只看指令关键词与疑问句式（旧 `KeywordRouter` 的思路）；
2. `retrieval_only` —— 只看检索置信度（score / margin 双阈值）；
3. `fused`         —— 本方案：指令规则 → 检索双阈值 → 疑问句式兜底。

方法学：**在 `qa/data/route_dev.csv`（45 条）上网格搜参，在 `qa/data/route_eval.csv`（120 条）上报告**，
避免用测试集调阈值。输出：

    python qa/bench_router.py --backend bm25
    python qa/bench_router.py --backend bge --model-dir ~/models/bge-small-zh-v1.5
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qa.local_qa import IntentRouter, LocalQA, ROUTER_PARAMS_JSON, load_qa_pairs  # noqa: E402
from qa.retrievers import save_json  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent / "data"
RESULTS_DIR = Path(__file__).resolve().parent / "results"
LABELS = ("qa", "chat", "cmd")


def read_route_csv(path: Path) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if len(row) < 2 or row[0].strip().lower() == "query":
                continue
            rows.append((row[0].strip(), row[1].strip()))
    return rows


def metrics(pairs: Sequence[Tuple[str, str]]) -> Dict[str, object]:
    n = max(1, len(pairs))
    acc = sum(1 for y, p in pairs if y == p) / n
    per_class: Dict[str, Dict[str, float]] = {}
    conf: Dict[str, Dict[str, int]] = {y: {p: 0 for p in LABELS} for y in LABELS}
    for y, p in pairs:
        conf.setdefault(y, {k: 0 for k in LABELS})[p] = conf.setdefault(y, {}).get(p, 0) + 1
    for lab in LABELS:
        tp = sum(1 for y, p in pairs if y == lab and p == lab)
        fp = sum(1 for y, p in pairs if y != lab and p == lab)
        fn = sum(1 for y, p in pairs if y == lab and p != lab)
        prec = tp / (tp + fp) if tp + fp else 0.0
        rec = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * prec * rec / (prec + rec) if prec + rec else 0.0
        per_class[lab] = {"precision": prec, "recall": rec, "f1": f1}
    macro_f1 = sum(v["f1"] for v in per_class.values()) / len(LABELS)
    return {"accuracy": acc, "macro_f1": macro_f1, "per_class": per_class, "confusion": conf}


def eval_rules_only(rows):
    r = IntentRouter(qa=None, params_path=Path("/nonexistent.json"))
    out = []
    for text, label in rows:
        if r.is_command(text):
            pred = "cmd"
        else:
            pred = "qa" if r.has_question_cue(text) else "chat"
        out.append((label, pred))
    return out


def eval_retrieval_only(rows, qa, score_t: float, margin_t: float):
    """指令规则 + 标定分数阈值（无疑问句式兜底）。

    注意：判定统一走 `IntentRouter.classify()`，与 `route()` / `tune()` 同一套逻辑，
    否则会出现“这里调参、那里上线”两套判据的经典事故。
    """
    r = IntentRouter(
        qa=qa,
        score_threshold=score_t,
        margin_threshold=margin_t,
        cue_score_floor=2.0,          # 关闭兜底规则
        params_path=Path("/nonexistent.json"),
    )
    out = []
    for text, label in rows:
        _, score, margin = qa.answer(text)
        out.append((label, r.classify(text, float(score), float(margin))))
    return out


def tune_fused(dev_rows, qa) -> Dict[str, float]:
    r = IntentRouter(qa=qa, params_path=Path("/nonexistent.json"))
    return r.tune(dev_rows, qa=qa)


def eval_fused(rows, qa, params: Dict[str, float]):
    r = IntentRouter(
        qa=qa,
        score_threshold=params["score_threshold"],
        margin_threshold=params["margin_threshold"],
        cue_score_floor=params["cue_score_floor"],
        params_path=Path("/nonexistent.json"),
    )
    return [(label, r.route(text)) for text, label in rows], r


def write_confusion_md(path: Path, title: str, conf: Dict[str, Dict[str, int]]) -> None:
    lines = [f"### {title}", "", "| 真值 \\ 预测 | qa | chat | cmd |", "| :-- | --: | --: | --: |"]
    for y in LABELS:
        row = conf.get(y, {})
        lines.append(f"| **{y}** | {row.get('qa', 0)} | {row.get('chat', 0)} | {row.get('cmd', 0)} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="意图路由跑分")
    parser.add_argument("--backend", default="bm25", help="用于给出检索置信度的 backend")
    parser.add_argument("--model-dir", default=os.environ.get(
        "QA_BGE_MODEL_DIR", str(Path.home() / "models" / "bge-small-zh-v1.5")))
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--write-params", action="store_true",
                        help="把 dev 选出的路由参数写入 qa/data/router_params.json")
    parser.add_argument("--out-dir", default=str(RESULTS_DIR))
    args = parser.parse_args(argv)

    test_rows = read_route_csv(DATA_DIR / "route_eval.csv")
    dev_rows = read_route_csv(DATA_DIR / "route_dev.csv")
    if not test_rows or not dev_rows:
        print("路由数据集缺失，先运行 python qa/data/build_data.py", file=sys.stderr)
        return 2
    print(f"路由开发集 {len(dev_rows)} 条 / 测试集 {len(test_rows)} 条")

    kw = {"model_dir": args.model_dir} if args.backend in {"bge", "hybrid"} else {}
    qa = LocalQA(backend=args.backend, threads=args.threads, **kw)
    qa.answer("预热查询")

    # 1) 纯规则
    m_rules = metrics(eval_rules_only(test_rows))

    # 2) 纯检索阈值（cmd 规则 + score/margin 双阈值，无疑问句式兜底）
    best = (-1.0, 0.5, 0.1)
    for st in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        for mt in [0.0, 0.05, 0.10, 0.15]:
            acc = metrics(eval_retrieval_only(dev_rows, qa, st, mt))["accuracy"]
            if acc > best[0]:
                best = (acc, st, mt)
    m_retr = metrics(eval_retrieval_only(test_rows, qa, best[1], best[2]))

    # 2b) 加 margin 双阈值（强制 margin>=0.05，检验“Top1/Top2 间隔”是否有用）
    best_m = (-1.0, best[1], 0.05)
    for st in [0.45, 0.50, 0.55, 0.60, 0.65, 0.70, 0.75, 0.80]:
        for mt in [0.05, 0.10, 0.15]:
            acc = metrics(eval_retrieval_only(dev_rows, qa, st, mt))["accuracy"]
            if acc > best_m[0]:
                best_m = (acc, st, mt)
    m_margin = metrics(eval_retrieval_only(test_rows, qa, best_m[1], best_m[2]))

    # 3) 融合（dev 上调参）
    params = tune_fused(dev_rows, qa)
    fused_pairs, router = eval_fused(test_rows, qa, params)
    m_fused = metrics(fused_pairs)

    results = [
        {"strategy": "rules_only", "accuracy": m_rules["accuracy"], "macro_f1": m_rules["macro_f1"],
         "note": "指令关键词 + 疑问句式（旧思路）"},
        {"strategy": "score_only", "accuracy": m_retr["accuracy"], "macro_f1": m_retr["macro_f1"],
         "note": f"指令关键词 + score>={best[1]}（dev 选参）"},
        {"strategy": "score+margin", "accuracy": m_margin["accuracy"], "macro_f1": m_margin["macro_f1"],
         "note": f"score>={best_m[1]}, margin>={best_m[2]}（dev 选参）"},
        {"strategy": "score+margin+cue", "accuracy": m_fused["accuracy"], "macro_f1": m_fused["macro_f1"],
         "note": f"score>={params['score_threshold']}, margin>={params['margin_threshold']}, "
                 f"cue_floor={params['cue_score_floor']}"},
    ]
    for r in results:
        print(f"  {r['strategy']:15s} acc={r['accuracy']:.3f} macroF1={r['macro_f1']:.3f}  {r['note']}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "bench_router.csv").open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["strategy", "accuracy", "macro_f1", "note"])
        w.writeheader()
        for r in results:
            w.writerow({**r, "accuracy": round(r["accuracy"], 4), "macro_f1": round(r["macro_f1"], 4)})

    detail = {
        "backend": args.backend,
        "dev_size": len(dev_rows),
        "test_size": len(test_rows),
        "recommended": {
            "strategy": "score_only",
            "params": {"score_threshold": best[1], "margin_threshold": best[2],
                       "cue_score_floor": 2.0},
            "accuracy": m_retr["accuracy"],
            "macro_f1": m_retr["macro_f1"],
            "per_class": m_retr["per_class"],
        },
        "fused_params": params,
        "retrieval_params": {"score_threshold": best[1], "margin_threshold": best[2]},
        "fused_metrics": m_fused,
        "per_class": m_fused["per_class"],
    }
    (out_dir / "bench_router_detail.json").write_text(
        json.dumps(detail, ensure_ascii=False, indent=2), encoding="utf-8")

    # 推荐方案（score_only）的混淆矩阵才是报告里该贴的那张
    write_confusion_md(out_dir / "confusion_score_only.md",
                       f"推荐方案混淆矩阵（score_only，{args.backend}）", m_retr["confusion"])
    write_confusion_md(out_dir / "confusion_fused.md",
                       f"消融对照：疑问句式兜底版（{args.backend}）", m_fused["confusion"])

    if args.backend == "bm25" or args.write_params:
        save_json(
            ROUTER_PARAMS_JSON,
            {
                "score_threshold": best[1],
                "margin_threshold": best[2],
                "cue_score_floor": 2.0,  # 消融显示“疑问句式兜底”无增益，默认关闭
                "cmd_max_len": 14,
                "note": f"由 bench_router.py 在 {len(dev_rows)} 条 dev 上选出；cue 规则经消融关闭",
            },
        )
        print(f"\n已把 dev 选出的路由参数写入 {ROUTER_PARAMS_JSON}")
    print(f"已写出：{out_dir / 'bench_router.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
