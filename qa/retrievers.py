"""成员 4：可插拔检索器与分数标定（`feat/qa`）。

四路检索共用同一套接口，方便 `bench_qa.py` 逐项对照：

| backend  | 原理 | 是否需要训练/预计算 | 树莓派成本 |
| -------- | ---- | ------------------ | ---------- |
| `tfidf`  | 词/字级 TF-IDF + 余弦 | 无（<50 ms 现场拟合） | 极低 |
| `bm25`   | Okapi BM25（k1/b 可调） | 无 | 极低 |
| `lsa`    | TF-IDF 矩阵 SVD 到 128 维的潜在语义向量 | 离线一次，产物 < 1 MB | 低 |
| `bge`    | `bge-small-zh-v1.5` int8 ONNX 句向量 | 离线算题库向量 `faq_emb.npy` | 中（query 单条编码） |
| `hybrid` | 词面 BM25 + 语义向量加权融合 | 同 lsa/bge | 中 |

`ScoreCalibrator` 负责把各路“原始分数”映射成统一的 [0,1] 可信度，
这样 `config.yaml` 里的 `score_threshold: 0.65` / `margin_threshold: 0.10`
才有可比含义（否则 BM25 的无界分数与余弦相似度根本不能用同一个阈值）。
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np

from qa.tokenizers import BertWordPieceTokenizer, build_tokenizer

DATA_DIR = Path(__file__).resolve().parent / "data"


# --------------------------------------------------------------------------- #
# 词项空间：TF-IDF / BM25 共用的词表、IDF 与词频矩阵
# --------------------------------------------------------------------------- #
class TermSpace:
    """把语料转成 (词表, IDF, 词频矩阵, TF-IDF 矩阵)。"""

    def __init__(self, docs: Sequence[str], tokenize_mode: str = "word", smooth_idf: bool = True):
        self.tokenize = build_tokenizer(tokenize_mode)
        self.tokenize_mode = tokenize_mode
        tokenized: List[List[str]] = [self.tokenize(d) for d in docs]
        vocab: Dict[str, int] = {}
        for toks in tokenized:
            for t in toks:
                if t not in vocab:
                    vocab[t] = len(vocab)
        self.vocab = vocab
        self.vocab_list: List[str] = [None] * len(vocab)  # type: ignore[list-item]
        for term, idx in vocab.items():
            self.vocab_list[idx] = term

        n_docs, n_terms = len(docs), max(1, len(vocab))
        tf = np.zeros((n_docs, n_terms), dtype=np.float32)
        for i, toks in enumerate(tokenized):
            for t in toks:
                tf[i, vocab[t]] += 1.0
        self.tf = tf
        self.doc_len = tf.sum(axis=1)
        self.avgdl = float(self.doc_len.mean()) if n_docs else 1.0

        df = (tf > 0).sum(axis=0).astype(np.float64)
        if smooth_idf:
            idf = np.log((1.0 + n_docs) / (1.0 + df)) + 1.0  # 与 sklearn TfidfVectorizer 默认一致
        else:
            idf = np.log(n_docs / (1.0 + df)) + 1.0
        self.idf = idf.astype(np.float32)

        d = tf * self.idf
        norms = np.linalg.norm(d, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.tfidf = (d / norms).astype(np.float32)

    def query_tfidf(self, query: str) -> np.ndarray:
        q = np.zeros(self.tfidf.shape[1], dtype=np.float32)
        for t in self.tokenize(query):
            j = self.vocab.get(t)
            if j is not None:
                q[j] += 1.0
        q *= self.idf
        n = float(np.linalg.norm(q))
        if n > 0:
            q /= n
        return q

    def query_indices(self, query: str) -> List[int]:
        idx = []
        for t in self.tokenize(query):
            j = self.vocab.get(t)
            if j is not None:
                idx.append(j)
        return idx

    @property
    def nbytes(self) -> int:
        return int(self.tfidf.nbytes + self.idf.nbytes + self.tf.nbytes)


# --------------------------------------------------------------------------- #
# 检索器
# --------------------------------------------------------------------------- #
class Retriever:
    """检索器基类：`fit` 建索引，`score_all` 返回全部文档原始分数。"""

    name = "base"

    def __init__(self, tokenize_mode: str = "word"):
        self.tokenize_mode = tokenize_mode
        self.n_docs = 0

    def fit(self, docs: Sequence[str]) -> "Retriever":
        raise NotImplementedError

    def score_all(self, query: str) -> np.ndarray:
        raise NotImplementedError

    def search(self, query: str, topk: int = 5) -> List[Tuple[int, float]]:
        scores = self.score_all(query)
        if scores.size == 0:
            return []
        k = min(topk, scores.size)
        order = np.argpartition(-scores, k - 1)[:k]
        order = order[np.argsort(-scores[order])]
        return [(int(i), float(scores[i])) for i in order]

    @property
    def index_bytes(self) -> int:
        return 0

    def describe(self) -> Dict[str, object]:
        return {"backend": self.name, "tokenize": self.tokenize_mode, "index_bytes": self.index_bytes}


class TfidfRetriever(Retriever):
    name = "tfidf"

    def fit(self, docs: Sequence[str]) -> "TfidfRetriever":
        self.space = TermSpace(docs, self.tokenize_mode)
        self.n_docs = len(docs)
        return self

    def score_all(self, query: str) -> np.ndarray:
        return (self.space.tfidf @ self.space.query_tfidf(query)).astype(np.float32)

    @property
    def index_bytes(self) -> int:
        return self.space.nbytes


class BM25Retriever(Retriever):
    """Okapi BM25（Robertson-Sparck-Jones IDF，恒为正值）。"""

    name = "bm25"

    def __init__(self, tokenize_mode: str = "word", k1: float = 1.5, b: float = 0.75):
        super().__init__(tokenize_mode)
        self.k1, self.b = k1, b

    def fit(self, docs: Sequence[str]) -> "BM25Retriever":
        self.space = TermSpace(docs, self.tokenize_mode)
        df = (self.space.tf > 0).sum(axis=0).astype(np.float64)
        n = max(1, len(docs))
        # 平滑写法，避免 df 接近 n 时 IDF 变成负数
        self.bm25_idf = np.log(1.0 + (n - df + 0.5) / (df + 0.5)).astype(np.float32)
        self.n_docs = len(docs)
        return self

    def score_all(self, query: str) -> np.ndarray:
        idx = self.space.query_indices(query)
        if not idx:
            return np.zeros(self.n_docs, dtype=np.float32)
        idx = sorted(set(idx))  # 查询词按出现计 1 次，符合 BM25 常规做法
        cols = np.array(idx, dtype=np.int64)
        tf = self.space.tf[:, cols]
        denom = self.k1 * (1.0 - self.b + self.b * self.space.doc_len / max(self.space.avgdl, 1e-6))
        contrib = tf * (self.k1 + 1.0) / (tf + denom[:, None] + 1e-9)
        return (contrib * self.bm25_idf[cols]).sum(axis=1).astype(np.float32)

    @property
    def index_bytes(self) -> int:
        return self.space.nbytes + int(self.bm25_idf.nbytes)

    def describe(self) -> Dict[str, object]:
        d = super().describe()
        d.update({"k1": self.k1, "b": self.b})
        return d


class LsaRetriever(Retriever):
    """TF-IDF 矩阵 SVD 到低维的潜在语义检索（离线产物体积可控，适合树莓派）。"""

    name = "lsa"

    def __init__(self, tokenize_mode: str = "char", dim: int = 128):
        super().__init__(tokenize_mode)
        self.dim = dim

    def fit(self, docs: Sequence[str]) -> "LsaRetriever":
        self.space = TermSpace(docs, self.tokenize_mode)
        k = max(1, min(self.dim, min(self.space.tfidf.shape) - 1)) if min(self.space.tfidf.shape) > 1 else 1
        u, s, vt = np.linalg.svd(self.space.tfidf, full_matrices=False)
        self.components = vt[:k].astype(np.float32)
        doc_vecs = (u[:, :k] * s[:k]).astype(np.float32)
        norms = np.linalg.norm(doc_vecs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        self.doc_vecs = doc_vecs / norms
        self.n_docs = len(docs)
        return self

    def _encode(self, query: str) -> np.ndarray:
        v = self.space.query_tfidf(query) @ self.components.T
        n = float(np.linalg.norm(v))
        return v / n if n > 0 else v

    def score_all(self, query: str) -> np.ndarray:
        return (self.doc_vecs @ self._encode(query)).astype(np.float32)

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            vocab=np.array(self.space.vocab_list, dtype=object),
            idf=self.space.idf,
            tfidf=self.space.tfidf,
            tf=self.space.tf,
            components=self.components,
            doc_vecs=self.doc_vecs,
            meta=np.array([self.tokenize_mode, str(self.dim)], dtype=object),
        )

    @classmethod
    def load(cls, path: str | Path, docs: Sequence[str]) -> "LsaRetriever":
        z = np.load(Path(path), allow_pickle=True)
        obj = cls(tokenize_mode=str(z["meta"][0]), dim=int(z["meta"][1]))
        space = TermSpace.__new__(TermSpace)
        space.tokenize = build_tokenizer(obj.tokenize_mode)
        space.tokenize_mode = obj.tokenize_mode
        space.vocab_list = list(z["vocab"])
        space.vocab = {t: i for i, t in enumerate(space.vocab_list)}
        space.idf = z["idf"].astype(np.float32)
        space.tfidf = z["tfidf"].astype(np.float32)
        space.tf = z["tf"].astype(np.float32)
        space.doc_len = space.tf.sum(axis=1)
        space.avgdl = float(space.doc_len.mean()) if len(docs) else 1.0
        obj.space = space
        obj.components = z["components"].astype(np.float32)
        obj.doc_vecs = z["doc_vecs"].astype(np.float32)
        obj.n_docs = len(docs)
        return obj

    @property
    def index_bytes(self) -> int:
        return int(self.components.nbytes + self.doc_vecs.nbytes)


class BgeOnnxRetriever(Retriever):
    """`bge-small-zh-v1.5` int8 ONNX 句向量检索：题库向量离线预算，端上只编码 query。"""

    name = "bge"
    # BGE v1.5 官方建议：query 侧加检索指令，doc 侧不加
    QUERY_INSTRUCTION = "为这个句子生成表示以用于检索相关文章："

    def __init__(
        self,
        model_dir: str | Path | None = None,
        tokenize_mode: str = "bge",
        threads: int = 4,
        max_len: int = 64,
        emb_path: str | Path | None = None,
        use_instruction: bool = False,
    ):
        super().__init__(tokenize_mode)
        self.model_dir = Path(model_dir) if model_dir else Path.home() / "models" / "bge-small-zh-v1.5"
        self.threads = threads
        self.max_len = max_len
        self.emb_path = Path(emb_path) if emb_path else DATA_DIR / "faq_emb.npy"
        # 实测结论：BGE 的 query 指令是为「短 query 检索长 passage」的非对称场景设计的；
        # 本项目是「短问句 vs 短问句」的对称匹配，加指令后所有余弦被压到 0.55~0.67 的窄带，
        # 正确对（0.665）与无关文档（0.62）区分度反而下降（无指令时正确对 0.913）。故默认关闭。
        self.use_instruction = use_instruction
        self._session = None
        self._tok = None

    # -- 懒加载，保证只用词面检索时不需要 onnxruntime --
    def _ensure_model(self):
        if self._session is not None:
            return
        import onnxruntime as ort

        model_file = self.model_dir / "model_quantized.onnx"
        if not model_file.is_file():
            model_file = self.model_dir / "model.onnx"
        if not model_file.is_file():
            raise FileNotFoundError(
                f"找不到 bge ONNX 模型（{self.model_dir}），请先运行 python qa/data/build_emb.py 下载"
            )
        so = ort.SessionOptions()
        so.intra_op_num_threads = max(1, int(self.threads))
        so.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(model_file), sess_options=so, providers=["CPUExecutionProvider"]
        )
        self._input_names = [i.name for i in self._session.get_inputs()]
        self._tok = BertWordPieceTokenizer(self.model_dir / "vocab.txt", max_len=self.max_len)

    def encode(self, texts: Sequence[str], batch_size: int = 16) -> np.ndarray:
        self._ensure_model()
        out: List[np.ndarray] = []
        for start in range(0, len(texts), batch_size):
            batch = list(texts[start : start + batch_size])
            encs = [self._tok.encode(t, self.max_len) for t in batch]
            width = max(len(e["input_ids"][0]) for e in encs)
            ids = np.zeros((len(encs), width), dtype=np.int64)
            mask = np.zeros((len(encs), width), dtype=np.int64)
            for i, e in enumerate(encs):
                L = len(e["input_ids"][0])
                ids[i, :L] = e["input_ids"][0]
                mask[i, :L] = 1
            feed = {"input_ids": ids, "attention_mask": mask}
            if "token_type_ids" in self._input_names:
                feed["token_type_ids"] = np.zeros_like(ids)
            hidden = self._session.run(None, feed)[0]
            pooled = hidden[:, 0, :]  # bge 使用 CLS pooling
            norm = np.linalg.norm(pooled, axis=1, keepdims=True)
            norm[norm == 0] = 1.0
            out.append((pooled / norm).astype(np.float32))
        return np.concatenate(out, axis=0) if out else np.zeros((0, 512), dtype=np.float32)

    def fit(self, docs: Sequence[str]) -> "BgeOnnxRetriever":
        self.n_docs = len(docs)
        if self.emb_path.is_file():
            emb = np.load(self.emb_path)
            if emb.shape[0] == len(docs):
                self.doc_emb = emb.astype(np.float32)
                return self
        # 没有缓存则现场编码（并落盘，方便树莓派直接读）
        self.doc_emb = self.encode(list(docs))
        self.emb_path.parent.mkdir(parents=True, exist_ok=True)
        np.save(self.emb_path, self.doc_emb)
        return self

    def score_all(self, query: str) -> np.ndarray:
        text = (self.QUERY_INSTRUCTION + query) if self.use_instruction else query
        q = self.encode([text])[0]
        return (self.doc_emb @ q).astype(np.float32)

    @property
    def index_bytes(self) -> int:
        return int(getattr(self, "doc_emb", np.zeros(0, dtype=np.float32)).nbytes)


class HybridRetriever(Retriever):
    """词面 + 语义两路融合。

    融合发生在**概率层**：两路子检索器各自用 `ScoreCalibrator` 把原始分标定成
    “可答概率”，再加权平均。这样超纲 query 的两路概率都低，融合后仍然低——
    若改成“先按各自 top1 归一再加权”，每条 query 的最高分都会被强行拉到 1.0，
    超纲 query 也会被判成高置信度（实测误答率会从 0.10 涨到 0.63）。
    """

    name = "hybrid"

    def __init__(
        self,
        lexical: Retriever,
        semantic: Retriever,
        weight_lexical: float = 0.4,
        calibrators: Tuple["ScoreCalibrator", "ScoreCalibrator"] | None = None,
    ):
        super().__init__(tokenize_mode=f"{lexical.tokenize_mode}+{semantic.tokenize_mode}")
        self.lexical = lexical
        self.semantic = semantic
        self.weight_lexical = float(weight_lexical)
        self.cal_lex: ScoreCalibrator | None = None
        self.cal_sem: ScoreCalibrator | None = None
        if calibrators:
            self.set_calibrators(*calibrators)

    def set_calibrators(self, cal_lex: "ScoreCalibrator", cal_sem: "ScoreCalibrator") -> None:
        self.cal_lex, self.cal_sem = cal_lex, cal_sem

    @property
    def is_calibrated(self) -> bool:
        return self.cal_lex is not None and self.cal_sem is not None

    def fit(self, docs: Sequence[str]) -> "HybridRetriever":
        self.n_docs = len(docs)
        self.lexical.fit(docs)
        self.semantic.fit(docs)
        return self

    @staticmethod
    def _maxnorm(scores: np.ndarray) -> np.ndarray:
        """没有标定器时的降级方案（会牺牲超纲检测能力，仅用于快速试跑）。"""
        s = np.clip(scores, 0.0, None)
        m = float(s.max()) if s.size else 0.0
        return s / m if m > 0 else s

    def score_all(self, query: str) -> np.ndarray:
        a = self.lexical.score_all(query)
        b = self.semantic.score_all(query)
        if self.is_calibrated:
            pa = self.cal_lex.transform_array(a)  # type: ignore[union-attr]
            pb = self.cal_sem.transform_array(b)  # type: ignore[union-attr]
        else:
            pa, pb = self._maxnorm(a), self._maxnorm(b)
        return (self.weight_lexical * pa + (1.0 - self.weight_lexical) * pb).astype(np.float32)

    @property
    def index_bytes(self) -> int:
        return self.lexical.index_bytes + self.semantic.index_bytes


# --------------------------------------------------------------------------- #
# 分数标定：把各路原始分数映射成统一的 [0,1] 可信度
# --------------------------------------------------------------------------- #
class ScoreCalibrator:
    """`p = sigmoid(a * (raw - b))`，即 Platt scaling（一维两参数的逻辑回归标定）。

    - 用标定集上的对数似然做最优拟合，因此 `p=0.5` 正好落在“可答/超纲”的最优分界附近；
    - 单调映射不改变排序，Top-1 / MRR 不受影响，只影响“阈值是否可解释”。

    说明：另有一类做法是“把正例中位数压到 0.85、负例压到 0.15”的人为锐度设定，
    会让 sigmoid 在两端饱和、把 `top1-top2` 的间隔压扁到 0.05 以下，
    与 `config.yaml` 的 `margin_threshold: 0.10` 冲突，故此处采用最大似然拟合。
    """

    def __init__(self, a: float = 10.0, b: float = 0.5):
        self.a = float(a)
        self.b = float(b)

    @staticmethod
    def _sigmoid(x: np.ndarray) -> np.ndarray:
        return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))

    def transform(self, raw: float) -> float:
        return float(self._sigmoid(np.array([self.a * (float(raw) - self.b)]))[0])

    def transform_array(self, raw: np.ndarray) -> np.ndarray:
        return self._sigmoid(self.a * (np.asarray(raw, dtype=np.float64) - self.b))

    @classmethod
    def fit(cls, pos: Sequence[float], neg: Sequence[float]) -> "ScoreCalibrator":
        """网格搜索最大对数似然（两参数，无需 scipy/sklearn）。"""
        pos = np.asarray(pos, dtype=np.float64)
        neg = np.asarray(neg, dtype=np.float64)
        if pos.size == 0 or neg.size == 0:
            return cls()
        raw = np.concatenate([pos, neg])
        y = np.concatenate([np.ones(pos.size), np.zeros(neg.size)])
        lo, hi = float(raw.min()), float(raw.max())
        if hi - lo < 1e-9:
            return cls(a=10.0, b=hi)
        pad = 0.05 * (hi - lo)
        grid_b = np.linspace(lo - pad, hi + pad, 160)
        best_ll, best_a, best_b = float("inf"), 10.0, float(np.median(pos))
        for a in np.geomspace(0.02, 60.0, 90):
            z = a * (raw[None, :] - grid_b[:, None])
            p = np.clip(cls._sigmoid(z), 1e-9, 1 - 1e-9)
            ll = -(y[None, :] * np.log(p) + (1 - y[None, :]) * np.log(1 - p)).mean(axis=1)
            j = int(np.argmin(ll))
            if ll[j] < best_ll:
                best_ll, best_a, best_b = float(ll[j]), float(a), float(grid_b[j])
        return cls(a=best_a, b=best_b)

    def to_dict(self) -> Dict[str, float]:
        return {"a": round(self.a, 6), "b": round(self.b, 6)}

    def __repr__(self) -> str:  # pragma: no cover
        return f"ScoreCalibrator(a={self.a:.3f}, b={self.b:.3f})"


# --------------------------------------------------------------------------- #
# 工厂
# --------------------------------------------------------------------------- #
_BACKEND_ALIASES = {
    "tfidf": "tfidf",
    "tf-idf": "tfidf",
    "bm25": "bm25",
    "lsa": "lsa",
    "svd": "lsa",
    "bge": "bge",
    "vector": "bge",
    "onnx": "bge",
    "hybrid": "hybrid",
}


def available_backends() -> List[str]:
    return ["tfidf", "bm25", "lsa", "bge", "hybrid"]


def make_retriever(backend: str, **kwargs) -> Retriever:
    """按名字构造检索器（未 fit）。"""
    key = _BACKEND_ALIASES.get((backend or "").strip().lower())
    if key is None:
        raise ValueError(f"未知 backend：{backend}（可选 {available_backends()}）")
    if key == "tfidf":
        return TfidfRetriever(tokenize_mode=kwargs.pop("tokenize_mode", "word"))
    if key == "bm25":
        return BM25Retriever(
            tokenize_mode=kwargs.pop("tokenize_mode", "word"),
            k1=kwargs.pop("k1", 1.5),
            b=kwargs.pop("b", 0.75),
        )
    if key == "lsa":
        return LsaRetriever(tokenize_mode=kwargs.pop("tokenize_mode", "char"), dim=kwargs.pop("dim", 128))
    if key == "bge":
        return BgeOnnxRetriever(**kwargs)
    if key == "hybrid":
        lex_backend = kwargs.pop("lexical_backend", "bm25")
        sem_backend = kwargs.pop("semantic_backend", "bge")
        w = kwargs.pop("weight_lexical", 0.4)
        lex = make_retriever(lex_backend, tokenize_mode="word")
        sem = make_retriever(sem_backend, **kwargs)
        return HybridRetriever(lex, sem, weight_lexical=w)
    raise ValueError(backend)


def save_json(path: str | Path, obj) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2), encoding="utf-8")
