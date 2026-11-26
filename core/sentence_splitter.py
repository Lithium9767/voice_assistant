"""流式分句器（对应实践方案第 2.3 节）。

策略：
- 第一块遇到逗号/顿号/分号等轻停顿就切分（压低首次出声延迟）；
- 后续块仅在句号/问号/感叹号等句末标点处切分，保证韵律自然连贯。
"""

from __future__ import annotations

from typing import List

FIRST_SPLIT_PUNCT = set("，,、；;：:。！？!?.…")
NORMAL_SPLIT_PUNCT = set("。！？!?.；;\n")


class StreamingSentenceSplitter:
    def __init__(self, first_chunk_split_comma: bool = True, min_first_chars: int = 4):
        self.first_chunk_split_comma = first_chunk_split_comma
        self.min_first_chars = min_first_chars
        self._buf = ""
        self._emitted_first = False

    def feed(self, delta: str) -> List[str]:
        """喂入 LLM 增量文本，返回本步已切出的完整句段列表。"""
        out: List[str] = []
        for ch in delta:
            self._buf += ch
            if not self._emitted_first and self.first_chunk_split_comma:
                if ch in FIRST_SPLIT_PUNCT and len(self._buf.strip()) >= self.min_first_chars:
                    out.append(self._buf.strip())
                    self._buf = ""
                    self._emitted_first = True
            else:
                if ch in NORMAL_SPLIT_PUNCT and len(self._buf.strip()) >= 2:
                    out.append(self._buf.strip())
                    self._buf = ""
                    self._emitted_first = True
        return out

    def flush(self) -> List[str]:
        """流结束时吐出缓冲区剩余文本。"""
        rem = self._buf.strip()
        self._buf = ""
        return [rem] if rem else []

    def reset(self) -> None:
        self._buf = ""
        self._emitted_first = False
