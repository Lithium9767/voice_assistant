"""流式分句器（对应实践方案第 2.3 节）。

策略：
- 第一块遇到逗号/顿号/分号等轻停顿就切分（压低首次出声延迟）；
- 后续块在句末切分；满 15 个文字或数字时也可在逗号或分号处切分。
"""

from __future__ import annotations

from typing import List

FIRST_SPLIT_PUNCT = set("，,、；;：:。！？!?.…")
END_PUNCT = set("。！？!?.\n")
CLAUSE_PUNCT = set("，,；;：:")
MIN_CLAUSE_CHARS = 15


class StreamingSentenceSplitter:
    def __init__(self, first_chunk_split_comma: bool = True, min_first_chars: int = 4):
        self.first_chunk_split_comma = first_chunk_split_comma
        self.min_first_chars = min_first_chars
        self.reset()

    def _should_split(self, ch: str) -> bool:
        if not self._emitted_first:
            if self.first_chunk_split_comma:
                return ch in FIRST_SPLIT_PUNCT and len(self._buf.strip()) >= self.min_first_chars
            if ch in "；;":
                return len(self._buf.strip()) >= 2
        if ch in END_PUNCT:
            return len(self._buf.strip()) >= 2
        return self._emitted_first and ch in CLAUSE_PUNCT and self._content_chars >= MIN_CLAUSE_CHARS

    def _emit(self) -> str:
        sentence = self._buf.strip()
        self._buf = ""
        self._content_chars = 0
        self._emitted_first = True
        return sentence

    def feed(self, delta: str) -> List[str]:
        """喂入 LLM 增量文本，返回本步已切出的完整句段列表。"""
        out: List[str] = []
        for ch in delta:
            if self._pending_numeric_break:
                # The separator and the next digit may arrive in different LLM deltas.
                self._pending_numeric_break = False
                if not ch.isdecimal():
                    out.append(self._emit())
            previous = self._buf[-1:]
            self._buf += ch
            if ch.isalnum():
                self._content_chars += 1
            if self._should_split(ch):
                if ch in ",.:" and previous.isdecimal():
                    self._pending_numeric_break = True
                else:
                    out.append(self._emit())
        return out

    def flush(self) -> List[str]:
        """流结束时吐出缓冲区剩余文本。"""
        rem = self._buf.strip()
        self._buf = ""
        self._content_chars = 0
        self._pending_numeric_break = False
        return [rem] if rem else []

    def reset(self) -> None:
        self._buf = ""
        self._content_chars = 0
        self._pending_numeric_break = False
        self._emitted_first = False
