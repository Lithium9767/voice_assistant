"""课程原版问答基线（`QA_base.zip` 里的 TF-IDF 方案）的等价封装与对照实验。

原版实现（`sentenceSimilarity.py`）用的是 gensim：

    jieba 分词 + 停用词 → 去掉 df<=1 的词 → TfidfModel(idf=log2(N/df), tf*idf, L2 归一化)
    → MatrixSimilarity（余弦）→ 取 top-k

本文件用 numpy 复刻同一套打分（不引入 gensim），并跑三组对照：

1. **自洽性**：课程算法 + 课程 17 条题库 + 课程自带 17 个问题 → Top-1 应接近 1.0，
   用来验证复刻是否忠实；
2. **换数据**：课程算法 + D2 316 条题库 → 在我的 90 条考卷上跑，与我的 TF-IDF/BM25 对比，
   隔离"算法"与"数据"两个因素；
3. **课程基线的上限**：课程算法 + 课程 17 条题库，对 60 条校园问句的**可答覆盖率**
   （top-1 余弦 > 0.2 的比例）——直观看"只有 17 条心脏病示例能答多少校园问题"。

用法：
    python qa/course_baseline.py
    python qa/course_baseline.py --json qa/results/course_baseline.json
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

DATA = Path(__file__).resolve().parent / "data"
BASE = DATA / "course_base"
COURSE_STOPWORDS = BASE / "stopword.txt"
COURSE_USERDICT = BASE / "userdict.txt"
COURSE_QA = BASE / "qa_course.csv"


def load_course_stopwords(path: Path = COURSE_STOPWORDS, faithful: bool = True) -> set[str]:
    """读课程停用词表。

    `faithful=True` 复刻原版 jiebaSegment.py 的行为：**读到第一个空行就停**。
    原版代码是 `if not line: break`，所以停用词表实际只用到第一个空行之前。
    """
    words: set[str] = set()
    with path.open("r", encoding="utf-8", errors="ignore") as f:
        for line in f:
            token = line.strip()
            if not token or token.lower() in {"nan", "null", "-"}:
                if faithful:
                    break
                continue
            words.add(token)
    return words


def load_course_userdict(path: Path = COURSE_USERDICT) -> List[str]:
    if not path.is_file():
        return []
    return [ln.strip() for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def load_pairs(path: Path) -> List[Tuple[str, str]]:
    rows: List[Tuple[str, str]] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0].strip():
                rows.append((row[0].strip(), row[1].strip()))
    return rows


class CourseTFIDF:
    """复刻课程原版：df>1 过滤 + log2(N/df) + tf*idf + L2 归一化 + 余弦。"""

    def __init__(self, min_df: int = 2):
        self.min_df = int(min_df)          # 原版：保留 frequency>1 的词，即 df>=2
        self.stopwords = load_course_stopwords()
        self.userdict = load_course_userdict()
        import jieba

        self._seg = jieba.Tokenizer()      # 独立实例，避免污染全局分词器
        if self.userdict:
            self._seg.load_userdict(self.userdict)

    def _cut(self, text: str) -> List[str]:
        return [t for t in self._seg.cut(text) if t.strip() and t not in self.stopwords]

    def fit(self, docs: Sequence[str]) -> "CourseTFIDF":
        tokenized = [self._cut(d) for d in docs]
        n = len(tokenized)
        df: Dict[str, int] = {}
        for toks in tokenized:
            for t in set(toks):
                df[t] = df.get(t, 0) + 1
        vocab: Dict[str, int] = {}
        for t, c in df.items():
            if c >= self.min_df:
                vocab[t] = len(vocab)
        size = max(1, len(vocab))
        mat = np.zeros((n, size), dtype=np.float32)
        for i, toks in enumerate(tokenized):
            for t in toks:
                j = vocab.get(t)
                if j is not None:
                    mat[i, j] += 1.0
        idf = np.zeros(size, dtype=np.float32)
        for t, j in vocab.items():
            idf[j] = math.log2(n / df[t])          # 原版 gensim 的 df2idf
        weighted = mat * idf
        norms = np.linalg.norm(weighted, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.doc_vectors = weighted / norms
        self.vocab = vocab
        self.idf = idf
        self.tokenized = tokenized
        return self

    def score_all(self, query: str) -> np.ndarray:
        q = np.zeros(self.doc_vectors.shape[1], dtype=np.float32)
        for t in self._cut(query):
            j = self.vocab.get(t)
            if j is not None:
                q[j] += 1.0
        q *= self.idf
        norm = float(np.linalg.norm(q))
        if norm > 0:
            q /= norm
        return self.doc_vectors @ q


def ranking_metrics(scores_fn, queries: Sequence[Tuple[str, int]]) -> Dict[str, float]:
    ans = [(q, g) for q, g in queries if g >= 0]
    top1 = top3 = mrr = 0.0
    for q, g in ans:
        s = scores_fn(q)
        order = np.argsort(-s)[:5]
        if len(order) and order[0] == g:
            top1 += 1
        if g in order[:3]:
            top3 += 1
        hits = np.where(order == g)[0]
        if hits.size:
            mrr += 1.0 / (hits[0] + 1)
    n = max(1, len(ans))
    return {"top1": top1 / n, "top3": top3 / n, "mrr5": mrr / n, "n": len(ans)}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="课程原版 TF-IDF 基线对照")
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    course_pairs = load_pairs(COURSE_QA)
    course_qs = [q for q, _ in course_pairs]
    d2_pairs = load_pairs(DATA / "faq.csv")
    d2_qs = [q for q, _ in d2_pairs]

    # 评测集（query, gold_id 指向 D2 题库）
    eval_rows: List[Tuple[str, int]] = []
    with (DATA / "qa_eval.csv").open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.reader(f):
            if len(row) >= 2 and row[0].strip().lower() != "query":
                try:
                    eval_rows.append((row[0].strip(), int(row[1])))
                except ValueError:
                    continue
    answerable = [(q, g) for q, g in eval_rows if g >= 0]

    out: Dict[str, object] = {"course_qa_size": len(course_qs), "d2_size": len(d2_qs)}

    # 1) 自洽性：课程算法 + 课程题库 + 课程自己的问题
    m1 = CourseTFIDF().fit(course_qs)
    self_hits = 0
    for i, q in enumerate(course_qs):
        s = m1.score_all(q)
        if int(np.argmax(s)) == i:
            self_hits += 1
    out["sanity_self_match"] = round(self_hits / max(1, len(course_qs)), 4)
    print(f"[1] 自洽性：课程算法在自带 17 问上 Top-1 = {self_hits}/{len(course_qs)} "
          f"= {out['sanity_self_match']:.3f}（复刻忠实度检查）")

    # 2) 换数据：课程算法 + D2 题库 → 我的考卷
    m2 = CourseTFIDF().fit(d2_qs)
    met2 = ranking_metrics(m2.score_all, eval_rows)
    out["course_alg_on_d2"] = met2
    print(f"[2] 课程算法 + D2 题库：Top-1={met2['top1']:.3f} Top-3={met2['top3']:.3f} "
          f"MRR={met2['mrr5']:.3f}（n={met2['n']}）")

    # 3) 课程基线能答多少校园问题：课程算法 + 课程 17 条，看 top-1 余弦
    cover = 0
    sims = []
    for q, _ in answerable:
        s = m1.score_all(q)
        top = float(s.max()) if s.size else 0.0
        sims.append(top)
        cover += int(top > 0.4)
    # 对照组：同样的问句在 D2 题库上的最高余弦
    sims_d2 = [float(m2.score_all(q).max()) if m2.doc_vectors.size else 0.0 for q, _ in answerable]
    out["course_baseline_coverage"] = {
        "threshold": 0.4,
        "covered": cover,
        "total": len(answerable),
        "rate": round(cover / max(1, len(answerable)), 4),
        "mean_top1_sim": round(float(np.mean(sims)), 4) if sims else 0.0,
        "max_top1_sim": round(float(np.max(sims)), 4) if sims else 0.0,
        "mean_top1_sim_on_d2": round(float(np.mean(sims_d2)), 4) if sims_d2 else 0.0,
    }
    print(f"[3] 课程 17 条题库对 60 条校园问句：top-1 余弦 > 0.4 的可答率 = "
          f"{cover}/{len(answerable)} = {cover / max(1, len(answerable)):.3f}，"
          f"平均最高余弦 {np.mean(sims):.3f}（最高 {np.max(sims):.3f}）；"
          f"同样问句在 D2 题库上平均 {np.mean(sims_d2):.3f}")

    if args.json:
        p = Path(args.json)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("已写出", p)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
