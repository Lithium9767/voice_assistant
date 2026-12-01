"""Filter course training pairs and guard complete replies before speech playback."""

from __future__ import annotations

from hashlib import sha256
from io import TextIOWrapper
from pathlib import Path
import re
from threading import Lock
from typing import Iterator, Sequence
import unicodedata
from zipfile import ZipFile

from core.interfaces import Dialogue, TurnMessage

QINGYUN_PATH = "chatbot/corpus/raw_data/qingyun.csv"
CLARIFICATION = "这句我没听明白，你可以换个说法吗？"
UNKNOWN_REPLY = "我没听明白，能换个说法吗？"

_LEGACY = re.compile(r"[{}]|</?[a-z][^>]*>|https?://|www\.|\[(?:表情|图片|语音|动画|emoji)[^\]]*\]", re.I)
_CONTENT = re.compile(
    r"傻[逼BＢ比叉]|蠢货|智障|弱智|白痴|脑残|贱[人货]|去死|滚[开蛋]|死一边|"
    r"操(?:你[妈娘]|蛋)|艹(?:你[妈娘])|[他特]妈(?:的|了)|王八蛋|畜[生牲]|骚货|婊子|"
    r"自卑的人没救|活该你|活该倒霉|没爹没妈|草泥马|草尼马|妈卖批|"
    r"强奸|轮奸|口交|肛交|性交|裸聊|援交|约炮|做爱|三级片|黄片|苍老师|苍井空|"
    r"(?:妈|娘)的[逼BＢ]|fuck(?:ing)?|bitch|motherfucker|retard",
    re.I,
)
_VISIBLE = re.compile(r"[\u3400-\u9fffA-Za-z0-9]")
_REPEAT = re.compile(r"(.{1,5})\1{3,}")
_SPACES = re.compile(r"\s+")


def canonical(text: str) -> str:
    """Question split key, independent of punctuation, case and width."""
    return "".join(char for char in unicodedata.normalize("NFKC", text).casefold() if char.isalnum())


def issues(text: str) -> tuple[str, ...]:
    """Targeted rules for known legacy markup and high-risk matching patterns."""
    collapsed = _SPACES.sub("", unicodedata.normalize("NFKC", text).casefold())
    flags = []
    if not _VISIBLE.search(collapsed):
        flags.append("empty_or_nonverbal")
    if _LEGACY.search(collapsed):
        flags.append("legacy_markup")
    if _CONTENT.search(collapsed):
        flags.append("blocked_language_pattern")
    if _REPEAT.search(canonical(collapsed)) and len(canonical(collapsed)) >= 8:
        flags.append("repetition_pattern")
    return tuple(flags)


def read_course_pairs(corpus: Path) -> Iterator[tuple[str, str]]:
    with ZipFile(corpus) as archive, TextIOWrapper(archive.open(QINGYUN_PATH), encoding="utf-8-sig") as reader:
        for line in reader:
            parts = line.rstrip("\r\n").split("|")
            if len(parts) == 2:
                question, answer = (part.strip() for part in parts)
                if question and answer:
                    yield question, answer


def split_name(question_key: str) -> str:
    """Stable 90/5/5 split by the whole normalized question group."""
    digest = sha256(f"dialogue-qgroup-v1:{question_key}".encode("utf-8")).digest()
    bucket = int.from_bytes(digest[:4], "big") % 100
    return "test" if bucket < 5 else "validation" if bucket < 10 else "train"


class GuardedSeq2SeqDialogue(Dialogue):
    """Hold one brief Seq2Seq reply until it passes speech output checks.

    The guard uses no prompt-specific scripted answer. A blocked reply returns
    one fixed clarification and respects cancellation before being emitted.
    """

    def __init__(self, model: Dialogue):
        self.model = model
        self._lock = Lock()
        self._run = 0

    def cancel(self) -> None:
        with self._lock:
            self._run += 1
            self.model.cancel()

    def stream(self, history: Sequence[TurnMessage], text: str) -> Iterator[str]:
        with self._lock:
            self._run += 1
            run = self._run
            self.model.cancel()
            source = self.model.stream(history, text)
        return self._checked(source, run, text)

    def _checked(self, source: Iterator[str], run: int, text: str) -> Iterator[str]:
        text_reply = "".join(source).strip()
        with self._lock:
            if run != self._run or not text.strip():
                return
        yield CLARIFICATION if issues(text_reply) else text_reply
