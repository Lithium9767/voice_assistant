"""中文分词与 bge 所需 WordPiece 编码器（成员 4 / `feat/qa`）。

两个分词器分别服务于两类检索：
- `word_tokenize`：jieba 词级分词，用于 TF-IDF / BM25（与成员 3 的 Seq2Seq 词典保持同一分词器）；
- `char_tokenize`：字符 n-gram，作为不依赖 jieba 词典的兜底与对照（中文短问句上经常更强）；
- `BertWordPieceTokenizer`：bge-small-zh 的 BERT WordPiece 编码，纯 Python 实现，
  不引入 `transformers`（树莓派上只依赖 onnxruntime + 一个 vocab.txt）。
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Iterable, List, Sequence

# 只保留高频纯虚词，避免把“怎么/几点/能不能”这类真正的疑问焦点也删掉
STOPWORDS = frozenset(
    "的 地 得 了 吗 呢 啊 吧 呀 哦 嘛 是 在 我 你 他 她 它 我们 你们 请问 一下 "
    "这个 那个 这些 那些 一个 什么 怎么样".split()
)

_CJK_PUNCT = "，。！？；：、（）【】《》“”‘’…—～·「」『』〈〉,.!?;:()[]<>\"'`~-_/\\|@#$%^&*+="
_STRIP_RE = re.compile(f"[{re.escape(_CJK_PUNCT)}\\s]+")
_HAS_WORD_RE = re.compile(r"[0-9A-Za-z\u4e00-\u9fff]")

_jieba = None


def _get_jieba():
    """懒加载 jieba：只在真正用词级检索时才付 0.5s 词典构建成本。"""
    global _jieba
    if _jieba is None:
        try:
            import jieba  # noqa: F401
        except ImportError as exc:  # pragma: no cover - 环境提示
            raise ImportError(
                "词级检索需要 jieba：pip install jieba（若只想用字符 n-gram，请选 backend='char'）"
            ) from exc
        import jieba as _j

        try:  # 屏蔽 jieba 的构建日志，避免污染评测输出
            _j.setLogLevel(60)
        except Exception:  # noqa: BLE001 - 不同版本 API 不一致
            pass
        _jieba = _j
    return _jieba


def normalize_text(text: str) -> str:
    """统一全角/半角与空白，去掉句末语气标点，降低 ASR 输出噪声的影响。"""
    if not text:
        return ""
    table = {0xFF01 + i: 0x21 + i for i in range(94)}  # 全角 ASCII -> 半角
    text = text.translate(table)
    return _STRIP_RE.sub(" ", text).strip()


def word_tokenize(text: str, drop_stopwords: bool = True) -> List[str]:
    """jieba 词级分词，过滤标点与虚词。"""
    jieba = _get_jieba()
    tokens: List[str] = []
    for tok in jieba.cut(normalize_text(text)):
        tok = tok.strip()
        if not tok or not _HAS_WORD_RE.search(tok):
            continue
        if drop_stopwords and tok in STOPWORDS:
            continue
        tokens.append(tok)
    return tokens


def char_tokenize(text: str, ngram: Sequence[int] = (1, 2), drop_stopwords: bool = False) -> List[str]:
    """字符 n-gram 分词：中文短问句不依赖分词词典，召回更稳。"""
    clean = _STRIP_RE.sub("", normalize_text(text))
    clean = "".join(ch for ch in clean if _HAS_WORD_RE.search(ch))
    if not clean:
        return []
    tokens: List[str] = []
    for n in ngram:
        if n <= 0 or n > len(clean):
            continue
        tokens.extend(clean[i : i + n] for i in range(len(clean) - n + 1))
    if drop_stopwords:
        tokens = [t for t in tokens if t not in STOPWORDS]
    return tokens


def build_tokenizer(mode: str):
    """按名字返回分词函数，供检索器统一调用。"""
    mode = (mode or "word").lower()
    if mode == "word":
        return word_tokenize
    if mode in {"char", "char2", "ngram"}:
        return char_tokenize
    raise ValueError(f"未知分词模式：{mode}（可选 word / char）")


class BertWordPieceTokenizer:
    """bge-small-zh 用的 BERT WordPiece 编码器（纯 Python，无需 transformers）。"""

    def __init__(self, vocab_path: str | Path, do_lower_case: bool = False, max_len: int = 64):
        vocab_path = Path(vocab_path)
        if not vocab_path.is_file():
            raise FileNotFoundError(f"找不到 bge 词表：{vocab_path}")
        self.vocab = vocab_path.read_text(encoding="utf-8").splitlines()
        self.token_to_id = {tok: i for i, tok in enumerate(self.vocab)}
        self.do_lower_case = do_lower_case
        self.max_len = max_len
        self.cls_id = self.token_to_id.get("[CLS]", 101)
        self.sep_id = self.token_to_id.get("[SEP]", 102)
        self.unk_id = self.token_to_id.get("[UNK]", 100)
        self.pad_id = self.token_to_id.get("[PAD]", 0)
        self.max_chars_per_word = 100

    @staticmethod
    def _is_cjk(ch: str) -> bool:
        return "\u4e00" <= ch <= "\u9fff" or "\u3400" <= ch <= "\u4dbf"

    def basic_tokenize(self, text: str) -> List[str]:
        """BERT 的 basic tokenization：CJK 逐字切开，标点单独成 token，拉丁串整体保留。"""
        tokens: List[str] = []
        buf: List[str] = []
        for ch in text:
            if ch.isspace():
                if buf:
                    tokens.append("".join(buf))
                    buf = []
                continue
            if self._is_cjk(ch) or ch in _CJK_PUNCT:
                if buf:
                    tokens.append("".join(buf))
                    buf = []
                tokens.append(ch)
            else:
                buf.append(ch.lower() if self.do_lower_case else ch)
        if buf:
            tokens.append("".join(buf))
        return tokens

    def wordpiece(self, token: str) -> List[str]:
        """贪心最长匹配，未匹配部分以 `##` 标记续接。"""
        if len(token) > self.max_chars_per_word:
            return ["[UNK]"]
        pieces: List[str] = []
        start = 0
        while start < len(token):
            end = len(token)
            cur = None
            while start < end:
                sub = token[start:end]
                if start > 0:
                    sub = "##" + sub
                if sub in self.token_to_id:
                    cur = sub
                    break
                end -= 1
            if cur is None:
                return ["[UNK]"]
            pieces.append(cur)
            start = end
        return pieces

    def tokenize(self, text: str) -> List[str]:
        out: List[str] = []
        for tok in self.basic_tokenize(normalize_text(text)):
            out.extend(self.wordpiece(tok))
        return out

    def encode(self, text: str, max_len: int | None = None) -> dict:
        """返回 onnxruntime 可直接喂的 input_ids / attention_mask / token_type_ids（单条）。"""
        max_len = max_len or self.max_len
        ids = [self.cls_id] + [self.token_to_id.get(t, self.unk_id) for t in self.tokenize(text)]
        ids = ids[: max_len - 1] + [self.sep_id]
        mask = [1] * len(ids)
        return {
            "input_ids": [ids],
            "attention_mask": [mask],
            "token_type_ids": [[0] * len(ids)],
        }

    def build_keyword_bpe(self, text: str) -> Iterable[str]:
        """给 KWS 的 keywords.txt 用：返回该词在模型词表里的 bpe 符号序列。"""
        return self.tokenize(text)
