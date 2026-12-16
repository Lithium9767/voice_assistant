"""成员 4：离线预计算题库向量与 LSA 产物（`qa/data/build_emb.py`）。

树莓派上不应该现场重算题库向量，因此在开发机跑一次本脚本，把产物提交到群文件/共享盘：

    python qa/data/build_emb.py --model-dir ~/models/bge-small-zh-v1.5 --threads 8

产物：
- `qa/data/faq_emb.npy`        bge 题库句向量（问题：答案前 50 字，float32，已 L2 归一化）
- `qa/data/emb_meta.json`      维度、条数、耗时、文件大小等元信息
- `qa/data/lsa_artifacts.npz`  LSA 的 SVD 分量与 doc 向量（可选，`--with-lsa`）

注意：`*.npy` / `*.npz` 属于大文件，按仓库铁律不入 Git，请放共享盘并记录版本号。
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qa.local_qa import DEFAULT_FAQ, load_faq_csv, retrieval_text  # noqa: E402
from qa.retrievers import BgeOnnxRetriever, LsaRetriever  # noqa: E402

DATA_DIR = Path(__file__).resolve().parent


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="预计算 FAQ 句向量")
    parser.add_argument("--model-dir", default=os.environ.get(
        "QA_BGE_MODEL_DIR", str(Path.home() / "models" / "bge-small-zh-v1.5")))
    parser.add_argument("--faq", default=str(DEFAULT_FAQ))
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--out", default=str(DATA_DIR / "faq_emb.npy"))
    parser.add_argument("--with-lsa", action="store_true", help="同时导出 LSA 产物")
    args = parser.parse_args(argv)

    rows = load_faq_csv(args.faq)
    if not rows:
        print(f"FAQ 为空：{args.faq}（先跑 python qa/data/build_data.py）", file=sys.stderr)
        return 2
    docs = [retrieval_text(q, a) for q, a, _ in rows]
    print(f"题库：{args.faq}（{len(docs)} 条）")

    emb_path = Path(args.out)
    if emb_path.is_file():
        emb_path.unlink()  # 强制重建，避免沿用旧题库的向量

    t0 = time.perf_counter()
    retriever = BgeOnnxRetriever(model_dir=args.model_dir, threads=args.threads, emb_path=emb_path)
    retriever.fit(docs)
    dt = time.perf_counter() - t0

    size_kb = emb_path.stat().st_size / 1024.0
    meta = {
        "n_docs": len(docs),
        "dim": int(retriever.doc_emb.shape[1]),
        "dtype": str(retriever.doc_emb.dtype),
        "file": emb_path.name,
        "size_kb": round(size_kb, 1),
        "build_seconds": round(dt, 2),
        "per_doc_ms": round(1000.0 * dt / max(1, len(docs)), 2),
        "model_name": Path(args.model_dir).expanduser().name,
        "index_text": "question：answer[:50]",
        "query_instruction": BgeOnnxRetriever.QUERY_INSTRUCTION,
    }
    (DATA_DIR / "emb_meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(meta, ensure_ascii=False, indent=2))

    if args.with_lsa:
        t1 = time.perf_counter()
        lsa = LsaRetriever(tokenize_mode="char", dim=128)
        lsa.fit(docs)
        out = DATA_DIR / "lsa_artifacts.npz"
        lsa.save(out)
        print(f"[LSA] {out.name} -> {out.stat().st_size / 1024.0:.1f} KB "
              f"({time.perf_counter() - t1:.2f} s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
