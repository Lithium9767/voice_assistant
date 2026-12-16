"""构建 D2 数据集：合并 FAQ 源文件、解析考卷 gold_id、校验格式与统计。

用法（在仓库根目录）：
    python qa/data/build_data.py

输入：qa/data/src/faq_*.csv（question,answer,category，无表头，可选第 4 列来源 URL）、
      qa/data/src/qa_eval_src.csv、qa/data/src/qa_dev_src.csv（query,gold_question,type）、
      qa/data/src/route_eval.csv（query,label）
输出：qa/data/faq.csv（question,answer,category，无表头，兼容课程 qa_.csv 约定）
      qa/data/qa_eval.csv（query,gold_id，gold_id=-1 表示知识库无答案）
      qa/data/qa_dev.csv（同上，专用于阈值标定，与 qa_eval 严格互斥）
      qa/data/route_eval.csv（query,label）
      qa/data/qa_eval_meta.csv / qa_dev_meta.csv（分析用附加列）
      qa/data/stats.json
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

DATA = Path(__file__).resolve().parent
SRC = DATA / "src"
EXPECTED_ROUTE_LABELS = {"qa", "chat", "cmd"}


def read_csv(path: Path) -> list[list[str]]:
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        return [row for row in csv.reader(f) if row and any(c.strip() for c in row)]


def build_faq() -> list[tuple[str, str, str]]:
    rows: list[tuple[str, str, str]] = []
    seen: set[str] = set()
    for path in sorted(SRC.glob("faq_*.csv")):
        for i, row in enumerate(read_csv(path), start=1):
            if len(row) < 3:
                raise SystemExit(f"{path.name}:{i} 字段不足（需要 question,answer,category）：{row}")
            q, a, cat = (c.strip() for c in row[:3])
            if not q or not a:
                raise SystemExit(f"{path.name}:{i} 问题或答案为空")
            if q in seen:
                raise SystemExit(f"{path.name}:{i} 问题重复：{q}")
            seen.add(q)
            rows.append((q, a, cat))
    if not rows:
        raise SystemExit("没有找到任何 faq_*.csv 源文件")
    return rows


def build_split(faq_rows: list[tuple[str, str, str]], src_name: str, out_name: str, meta_name: str):
    index = {q: i for i, (q, _, _) in enumerate(faq_rows)}
    src = read_csv(SRC / src_name)
    if src and src[0][0].strip() == "query":
        src = src[1:]
    out_rows, meta_rows = [], []
    missing = []
    for i, row in enumerate(src, start=1):
        if len(row) < 3:
            raise SystemExit(f"{src_name}:{i} 字段不足（需要 query,gold_question,type）：{row}")
        query, gold_q, typ = (c.strip() for c in row[:3])
        if typ not in {"paraphrase", "ood"}:
            raise SystemExit(f"{src_name}:{i} 未知 type：{typ}")
        if typ == "ood":
            gold_id = -1
        else:
            if gold_q not in index:
                missing.append((src_name, i, gold_q))
                continue
            gold_id = index[gold_q]
        out_rows.append((query, gold_id))
        meta_rows.append((query, gold_id, typ, gold_q if gold_id >= 0 else ""))

    if missing:
        lines = "\n".join(f"  {n}:{i}  未在 FAQ 中找到：{q}" for n, i, q in missing)
        raise SystemExit(f"考卷引用了不存在的 gold_question（共 {len(missing)} 条）：\n{lines}")

    with (DATA / out_name).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["query", "gold_id"])
        w.writerows(out_rows)
    with (DATA / meta_name).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["query", "gold_id", "type", "gold_question"])
        w.writerows(meta_rows)
    return out_rows, meta_rows


def build_route(src_name: str, out_name: str) -> list[tuple[str, str]]:
    """构建并校验路由数据集（query,label）。"""
    rows = read_csv(SRC / src_name)
    if rows and rows[0][0].strip().lower() == "query":
        rows = rows[1:]
    out = []
    seen = set()
    for i, row in enumerate(rows, start=1):
        if len(row) < 2:
            raise SystemExit(f"{src_name}:{i} 字段不足：{row}")
        q, label = row[0].strip(), row[1].strip()
        if label not in EXPECTED_ROUTE_LABELS:
            raise SystemExit(f"{src_name}:{i} 未知 label：{label}")
        if q in seen:
            raise SystemExit(f"{src_name}:{i} 查询重复：{q}")
        seen.add(q)
        out.append((q, label))
    with (DATA / out_name).open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["query", "label"])
        w.writerows(out)
    return out


def main() -> None:
    faq_rows = build_faq()
    # 严格按 D2 交接格式：question,answer 两列（类别另置 faq_meta.csv，避免破坏字段约定）
    with (DATA / "faq.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerows((q, a) for q, a, _ in faq_rows)
    with (DATA / "faq_meta.csv").open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["id", "question", "category"])
        for i, (q, _, cat) in enumerate(faq_rows):
            w.writerow([i, q, cat])

    eval_rows, eval_meta = build_split(faq_rows, "qa_eval_src.csv", "qa_eval.csv", "qa_eval_meta.csv")
    dev_rows, dev_meta = build_split(faq_rows, "qa_dev_src.csv", "qa_dev.csv", "qa_dev_meta.csv")

    route_rows = build_route("route_eval.csv", "route_eval.csv")
    route_dev_rows = build_route("route_dev.csv", "route_dev.csv")

    # —— 校验 ——
    eval_q = {q for q, _ in eval_rows}
    dev_q = {q for q, _ in dev_rows}
    overlap_q = eval_q & dev_q
    eval_gold = {g for _, g in eval_rows if g >= 0}
    dev_gold = {g for _, g in dev_rows if g >= 0}
    overlap_gold = eval_gold & dev_gold

    cat_counter: dict[str, int] = {}
    for _, _, cat in faq_rows:
        cat_counter[cat] = cat_counter.get(cat, 0) + 1
    route_counter: dict[str, int] = {}
    for _, label in route_rows:
        route_counter[label] = route_counter.get(label, 0) + 1
    route_dev_counter: dict[str, int] = {}
    for _, label in route_dev_rows:
        route_dev_counter[label] = route_dev_counter.get(label, 0) + 1
    route_overlap = {q for q, _ in route_rows} & {q for q, _ in route_dev_rows}

    stats = {
        "faq_total": len(faq_rows),
        "faq_categories": dict(sorted(cat_counter.items(), key=lambda kv: -kv[1])),
        "faq_avg_question_chars": round(sum(len(q) for q, _, _ in faq_rows) / len(faq_rows), 1),
        "faq_avg_answer_chars": round(sum(len(a) for _, a, _ in faq_rows) / len(faq_rows), 1),
        "qa_eval_total": len(eval_rows),
        "qa_eval_answerable": sum(1 for _, g in eval_rows if g >= 0),
        "qa_eval_ood": sum(1 for _, g in eval_rows if g < 0),
        "qa_dev_total": len(dev_rows),
        "qa_dev_answerable": sum(1 for _, g in dev_rows if g >= 0),
        "qa_dev_ood": sum(1 for _, g in dev_rows if g < 0),
        "route_eval_total": len(route_rows),
        "route_eval_labels": route_counter,
        "route_dev_total": len(route_dev_rows),
        "route_dev_labels": route_dev_counter,
        "route_dev_test_overlap": len(route_overlap),
        "dev_test_query_overlap": len(overlap_q),
        "dev_test_gold_overlap": len(overlap_gold),
        "coverage": f"{len(eval_gold) / len(faq_rows):.1%} 的 FAQ 被测试集用作 gold",
    }
    (DATA / "stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")

    print(json.dumps(stats, ensure_ascii=False, indent=2))
    problems = []
    if overlap_q:
        problems.append(f"dev/test 查询重复 {len(overlap_q)} 条")
    if overlap_gold:
        problems.append(f"dev/test gold 重叠 {len(overlap_gold)} 条（会造成阈值标定泄漏）")
    if len(route_counter) != 3 or len(route_dev_counter) != 3:
        problems.append("路由数据集类别不足 3 类")
    if route_overlap:
        problems.append(f"route dev/test 查询重叠 {len(route_overlap)} 条")
    if problems:
        print("\n[WARN] " + "；".join(problems), file=sys.stderr)
        raise SystemExit(1)
    print("\n[OK] 数据集构建与校验通过")


if __name__ == "__main__":
    main()
