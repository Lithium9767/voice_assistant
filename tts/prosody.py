"""Chinese text normalization for the teacher Tacotron2 input format."""

from __future__ import annotations

import jieba
from pypinyin import Style, lazy_pinyin


_SHORT_PAUSE = {"，", ",", "、", "；", ";", "：", ":"}
_LONG_PAUSE = {"。", "！", "!", "？", "?", "…"}


def text_to_tacotron_phonemes(text: str) -> str:
    """Convert Chinese text to pinyin with the dataset's ``#1/#3`` pauses.

    Jieba keeps word boundaries stable while punctuation determines the pause
    strength.  The teacher checkpoint was trained with ``#1`` short pauses
    and ``#3 .`` sentence endings, so every non-empty input receives an
    explicit sentence ending when the caller did not provide one.
    """

    normalized = "".join(text.split())
    if not normalized:
        return ""

    output: list[str] = []
    for word in jieba.lcut(normalized, cut_all=False):
        if word in _SHORT_PAUSE:
            output.append("#1")
            continue
        if word in _LONG_PAUSE:
            output.extend(["#3", "."])
            continue
        output.extend(lazy_pinyin(word, style=Style.TONE3))

    if not output or output[-1] != ".":
        output.extend(["#3", "."])
    return " ".join(output)
