"""Verbalize a supplied answer while preserving dates, quantities and conditions.

The language model drafts a spoken version. Only explicitly equivalent edits
can be released; otherwise the original wording is read using the same small
written-to-spoken substitutions. No database, network or retrieval is needed.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Iterator
import unicodedata


SPOKEN_FORMS = {
    "请于": "请在", "提交至": "提交到", "发送至": "发送到", "前往": "去",
    "携带": "带上", "截止时间为": "截止时间是", "开放时间为": "开放时间是",
    "集合地点为": "集合地点是", "集合时间为": "集合时间是",
}
WRITTEN = re.compile("|".join(SPOKEN_FORMS))
PROTECTED = re.compile(r'(“[^”]*”|「[^」]*」|《[^》]*》|"[^"]*"|`[^`]*`|https?://[^\s]+)')
SHORT_SENTENCE = re.compile(r"[\u3400-\u9fff、]+(?:，[\u3400-\u9fff、]+)?[。！？]?")
# Punctuation inside a value is literal. A period between sentences or the
# colon and slashes in a URL do not meet these boundary conditions.
SHORT_WITH_VALUE = re.compile(
    r"(?:[\u3400-\u9fffA-Za-z0-9 ，、%％℃°]|(?<=[0-9])[.:：](?=[0-9])|"
    r"(?<=[0-9%％])[~～](?=[0-9])|[+−–-](?=[0-9])|(?<=[A-Za-z0-9])-(?=[A-Za-z])|"
    r"(?<=[A-Za-z0-9])[_/](?=[A-Za-z0-9]))+[。！？]?"
)


def _spoken_source(text: str) -> str:
    chunks = PROTECTED.split(text.strip())
    body = "".join(chunk if i % 2 else WRITTEN.sub(lambda m: SPOKEN_FORMS[m[0]], chunk)
                   for i, chunk in enumerate(chunks))
    # FAQ authors may supply multiple short lines. Keep every line, number,
    # negation and condition, including punctuation inside a date or ID.
    # A line break can be a soft wrap in a negation, such as “请勿\n拆封”.
    # Only the final unpunctuated line gets a sentence-ending pause.
    body = re.sub(r"(?<=[a-zA-Z0-9])[ \t]*\r?\n[ \t]*(?=[a-zA-Z0-9])", " ", body)
    body = re.sub(r"[ \t]*[\r\n]+[ \t]*", "", body)
    return body + "。" if body and body[-1] not in "。！？!?；;，,：." else body


def _signature(text: str) -> str:
    # Preserve internal punctuation (including colon, minus, slash, decimal
    # point and ranges). Dropping punctuation wholesale can change a fact.
    body = _spoken_source(text).rstrip("。")
    return unicodedata.normalize("NFC", body)


def ready_to_speak(reference: str) -> str | None:
    """Read one short Chinese sentence directly when its spoken form is unambiguous."""
    source = reference.strip()
    if len(source) > 48:
        return None
    if not SHORT_SENTENCE.fullmatch(source):
        if (not any(c.isdecimal() for c in source) or not re.search(r"[\u3400-\u9fff]", source)
                or source.count("，") > 1 or WRITTEN.search(source) or not SHORT_WITH_VALUE.fullmatch(source)):
            return None
        return source if source.endswith(("。", "！", "？")) else source + "。"
    edits = list(WRITTEN.finditer(source))
    if len(edits) > 1:
        return None
    if edits and source[:edits[0].start()].split("，")[-1] == "请":
        source = _spoken_source(source)
    # An isolated written verb can be part of an unquoted name. The literal
    # source is already speakable; retain anything outside that polite instruction.
    return source if source.endswith(("。", "！", "？")) else source + "。"


def grounded_messages(question: str, reference: str) -> list[dict[str, str]]:
    return [
        {"role": "system", "content": "请把给定答案读成简洁的中文口语，保留全部事实、否定、条件和原顺序。"
         "仅可用口语近义词替换书面用词。不要补充或省略内容，只输出要读的话。"},
        {"role": "user", "content": f"问题：{question}\n给定答案：{reference}"},
    ]


def verified_stream(deltas: Iterable[str], reference: str, cancelled: Callable[[], bool]) -> Iterator[str]:
    """Buffer until verified so a wrong fact cannot escape to speech synthesis."""
    iterator = iter(deltas)
    pieces = []
    try:
        for delta in iterator:
            if cancelled():
                return
            pieces.append(delta)
    finally:
        close = getattr(iterator, "close", None)
        if close is not None:
            close()
    if cancelled():
        return
    draft = "".join(pieces).strip()
    reply = draft if draft and _signature(draft) == _signature(reference) else _spoken_source(reference)
    if reply and not cancelled():
        yield reply
