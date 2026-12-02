"""成员 4 × 成员 3：检索增强生成（`qa/fusion.py`）。

对应分工文档第 154 行：「和成员 3 联调**检索+生成融合**（QA 查出标准答案喂给本地 LLM 润色口语输出）」。

设计原则：**事实只能来自检索，LLM 只做措辞改编**。0.5B 的小模型正是“一本正经编造事实”的高危区，
所以这里不给它自由生成的机会，而是把检索到的高置信答案当成唯一事实源，让它只做：
口语化、断句、去 Markdown、控长度。判据与回退都很明确：

    route == qa 且 score >= 阈值  →  检索答案（可选润色）→ 直接播
    score 不够或知识库没有  →  透明地交回成员 3 的对话模型（`GroundedDialogue` 里 yield from base）

给成员 3 的接入方式只有一行：

    from qa.fusion import GroundedDialogue
    dialogue = GroundedDialogue(qa, LocalLlamaDialogue(...))   # 接口仍是 core.interfaces.Dialogue

给成员 5 的接入方式：`VoiceAssistantEngine` 的 `dialogue` 参数传这个包装类即可，引擎代码不用改。
"""

from __future__ import annotations

import re
import threading
from typing import Iterator, List, NamedTuple, Optional, Sequence

from core.interfaces import Dialogue, QA, RouteLabel, TurnMessage

# 语音场景下 1 句话控制在 40–60 字，超过就会被 TTS 拆成多句、拖长首包
DEFAULT_MAX_CHARS = 80

POLISH_PROMPT = (
    "你是一个语音助手的播报员。请把下面给定的那条标准答案改写成一句自然口语，"
    "只调整措辞和断句，不得增加、减少或推断任何事实，不要出现 Markdown 符号、括号注释和链接，"
    "不要超过 {max_chars} 个字。\n"
    "【标准答案】{answer}\n"
    "【改写结果】"
)

_EMOJI_RE = re.compile(
    "[" "\U0001F300-\U0001FAFF" "\U00002600-\U000027BF" "\U0001F000-\U0001F2FF" "\u2700-\u27bf" "]+"
)
_MD_RE = re.compile(r"(\*\*|__|\*|~~|`{1,3}|^#{1,6}\s*)", re.MULTILINE)
_LINK_RE = re.compile(r"\[([^\]]+)\]\([^)]*\)")
_BRACKET_RE = re.compile(r"[（(][^（）()]{0,30}[)）]")
_SPACE_RE = re.compile(r"\s+")
_SENT_END = "。！？…"


class FusionResult(NamedTuple):
    """检索阶段的结果。`source` 说明答案来自哪里，便于日志与消融分析。"""

    route: RouteLabel
    answer: str
    score: float
    margin: float
    source: str  # "retrieval" | "none"
    best_question: str = ""


def sanitize_for_tts(text: str, max_chars: Optional[int] = None) -> str:
    """把模型输出洗成“能直接念”的一句话。

    处理：Markdown 符号、链接、emoji、括号补充说明、多余空白；
    括号内容整段删除——TTS 念出“（详见教务处通知）”这类补充会让听感很出戏。
    """
    if not text:
        return ""
    out = _LINK_RE.sub(r"\1", text)
    out = _MD_RE.sub("", out)
    out = _EMOJI_RE.sub("", out)
    out = _BRACKET_RE.sub("", out)
    out = out.replace("【", "").replace("】", "")
    out = _SPACE_RE.sub(" ", out).strip()
    # 去掉模型爱说的空话前缀
    for prefix in ("改写：", "改写结果：", "答案：", "好的，", "当然可以，", "当然，"):
        if out.startswith(prefix):
            out = out[len(prefix):].strip()
    if max_chars and len(out) > max_chars:
        cut = out[:max_chars]
        # 尽量在句读处截断，不把半句话交给 TTS
        for sep in ("，", "。", "；", "、", "！", "？"):
            pos = cut.rfind(sep)
            if pos >= max_chars * 0.6:
                cut = cut[: pos + 1]
                break
        out = cut
    if out and out[-1] not in _SENT_END + "，；、：":
        out += "。"
    return out


class RetrieveThenGenerate:
    """检索优先、生成兜底：把 QA 的结果包成“可播报的一句话”。"""

    def __init__(
        self,
        qa: QA,
        dialogue: Optional[Dialogue] = None,
        score_threshold: float = 0.65,
        max_chars: int = DEFAULT_MAX_CHARS,
        polish: bool = True,
    ):
        self.qa = qa
        self.dialogue = dialogue
        self.score_threshold = float(score_threshold)
        self.max_chars = int(max_chars)
        self.polish = bool(polish) and dialogue is not None

    # -- 阶段一：检索 --
    def retrieve(self, text: str) -> FusionResult:
        best_q = ""
        if hasattr(self.qa, "retrieve"):
            hits = self.qa.retrieve(text, topk=1)  # type: ignore[attr-defined]
            if hits:
                best_q = str(hits[0].get("question", ""))
        answer, score, margin = self.qa.answer(text)
        hit = bool(answer) and score >= self.score_threshold
        return FusionResult(
            route="qa" if hit else "chat",
            answer=answer if hit else "",
            score=float(score),
            margin=float(margin),
            source="retrieval" if hit else "none",
            best_question=best_q,
        )

    def build_prompt(self, result: FusionResult) -> str:
        return POLISH_PROMPT.format(answer=result.answer, max_chars=self.max_chars)

    def stream_accepted(self, answer: str, score: float, margin: float,
                        history: Sequence[TurnMessage]) -> Iterator[str]:
        """Polish an answer already accepted by the engine's score and margin gates."""
        result = FusionResult("qa", answer, score, margin, "retrieval")
        yield from self.stream_polish(result, history)

    # -- 阶段二：润色（流式） --
    def stream_polish(self, result: FusionResult, history: Sequence[TurnMessage] = ()) -> Iterator[str]:
        """把检索答案交给对话模型逐块改写；模型不可用或输出为空时退回原文。"""
        raw = sanitize_for_tts(result.answer, self.max_chars)
        if not self.polish or result.source != "retrieval":
            if raw:
                yield raw
            return
        prompt = self.build_prompt(result)
        emitted = False
        try:
            assert self.dialogue is not None
            for delta in self.dialogue.stream(history, prompt):
                if delta:
                    emitted = True
                    yield delta
        except Exception:  # noqa: BLE001 - 生成失败不能拖垮问答链路
            if not emitted:
                yield raw
            return
        if not emitted and raw:
            yield raw

    # -- QA 协议兼容：阻塞式拿到最终一句话（B0 整句串行用） --
    def answer(self, text: str) -> tuple[str, float, float]:
        result = self.retrieve(text)
        if result.source != "retrieval":
            return "", result.score, result.margin
        polished = sanitize_for_tts("".join(self.stream_polish(result)), self.max_chars)
        return polished or sanitize_for_tts(result.answer, self.max_chars), result.score, result.margin

    def cancel(self) -> None:
        if self.dialogue is not None:
            self.dialogue.cancel()


class GroundedDialogue(Dialogue):
    """把「检索优先 + 生成兜底」伪装成一个 `Dialogue`，引擎侧零改动即插即用。

    - 知识库高置信命中 → 播检索答案（可润色），杜绝小模型编事实；
    - 否则 → 原样交给被包装的对话模型（`yield from base.stream(...)`）。
    """

    def __init__(self, qa: QA, base: Optional[Dialogue] = None,
                 score_threshold: float = 0.65, max_chars: int = DEFAULT_MAX_CHARS,
                 polish: bool = True):
        self.fusion = RetrieveThenGenerate(
            qa=qa, dialogue=base, score_threshold=score_threshold,
            max_chars=max_chars, polish=polish,
        )
        self.base = base
        self._cancel = threading.Event()
        self.last_result: Optional[FusionResult] = None

    def stream(self, history: Sequence[TurnMessage], text: str) -> Iterator[str]:
        self._cancel.clear()
        result = self.fusion.retrieve(text)
        self.last_result = result
        if result.source == "retrieval":
            for delta in self.fusion.stream_polish(result, history):
                if self._cancel.is_set():
                    return
                yield delta
            return
        if self.base is None:
            return
        for delta in self.base.stream(history, text):
            if self._cancel.is_set():
                return
            yield delta

    def cancel(self) -> None:
        self._cancel.set()
        if self.base is not None:
            self.base.cancel()


__all__ = [
    "FusionResult",
    "GroundedDialogue",
    "POLISH_PROMPT",
    "RetrieveThenGenerate",
    "sanitize_for_tts",
]
