"""真实闲聊语料上的路由误判率（`qa/bench_router_chatfp.py`）。

问题：我的路由测试集（120 条）是手写的，chat 侧可能偏“理想”。课程 `chatbot.zip` 里带的
青云语料（`corpus/raw_data/qingyun.csv`，`问句 | 答句`）是真实闲聊问句，正好用来量：
**面对真实闲聊，路由有多少比例会误判成 `qa`**（误判成 qa 的代价是"答非所问"，比回退到闲聊更糟）。

用法：
    python qa/bench_router_chatfp.py --corpus "speech/对话/chatbot.zip" --n 300
    python qa/bench_router_chatfp.py --corpus speech/对话/chatbot.zip --backend bge --model-dir ~/models/bge
"""

from __future__ import annotations

import argparse
import json
import random
import re
import sys
import zipfile
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from qa.local_qa import DATA_DIR, IntentRouter, LocalQA  # noqa: E402

RESULTS = Path(__file__).resolve().parent / "results" / "router_chatfp.json"
_NOISE = re.compile(r"[{}\[\]]|help|http|www|\.com|\?\?\?")


def read_corpus(path: Path, limit: int | None = None) -> list[str]:
    """从 zip 或 csv 里读青云语料的问句侧。"""
    text = ""
    if path.suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            names = [n for n in z.namelist() if n.endswith("qingyun.csv")]
            if not names:
                raise SystemExit(f"{path} 里没有 corpus/raw_data/qingyun.csv")
            text = z.read(names[0]).decode("utf-8", errors="ignore")
    else:
        text = path.read_text(encoding="utf-8", errors="ignore")

    questions: list[str] = []
    for line in text.splitlines():
        if "|" not in line:
            continue
        q = line.split("|", 1)[0].strip()
        if not (2 <= len(q) <= 30):
            continue
        if _NOISE.search(q):
            continue
        questions.append(q)
        if limit and len(questions) >= limit:
            break
    return questions


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="真实闲聊语料上的路由误判率")
    ap.add_argument("--corpus", required=True, help="chatbot.zip 或 qingyun.csv")
    ap.add_argument("--n", type=int, default=300)
    ap.add_argument("--backend", default="bm25")
    ap.add_argument("--model-dir", default=str(Path.home() / "models" / "bge-small-zh-v1.5"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(RESULTS))
    args = ap.parse_args(argv)

    all_q = read_corpus(Path(args.corpus))
    if not all_q:
        print("语料为空", file=sys.stderr)
        return 2
    rng = random.Random(args.seed)
    sample = rng.sample(all_q, min(args.n, len(all_q)))
    print(f"语料共 {len(all_q)} 条问句，随机抽 {len(sample)} 条（seed={args.seed}）")

    kw = {"model_dir": args.model_dir} if args.backend in {"bge", "hybrid"} else {}
    qa = LocalQA(backend=args.backend, threads=4, **kw)
    router = IntentRouter(qa=qa, params_path=DATA_DIR / "router_params.json")
    print(f"路由参数：{router.describe()}")

    labels = Counter()
    false_qa: list[dict] = []
    for q in sample:
        route = router.route(q)
        labels[route] += 1
        if route == "qa":
            ans, score, margin = qa.answer(q)
            false_qa.append({"query": q, "score": round(score, 3), "matched": ans[:40]})

    n = len(sample)
    stats = {
        "corpus": str(args.corpus),
        "sample_size": n,
        "backend": args.backend,
        "router_params": router.describe(),
        "label_counts": dict(labels),
        "qa_rate": round(labels["qa"] / n, 3),
        "chat_rate": round(labels["chat"] / n, 3),
        "cmd_rate": round(labels["cmd"] / n, 3),
        "examples_misrouted_to_qa": false_qa[:15],
    }
    print(f"\n真实闲聊 {n} 条上的路由分布：{dict(labels)}")
    print(f"→ 误判为 qa 的比例 = {labels['qa']}/{n} = {stats['qa_rate']:.3f}"
          f"（越低越好；这些问句都不在校园知识库里）")
    if false_qa:
        print("\n被判成 qa 的例子（前 8 条）：")
        for e in false_qa[:8]:
            print(f"  score={e['score']:.2f}  {e['query']}  →  {e['matched']}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(stats, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n已写出 {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
