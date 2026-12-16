"""成员 1（阶段二）：单人模式附和语（Backchannel）与实质打断极速语义门控。

设计目标：
- 在 single 模式两级软打断（Audio Ducking 压低至 30% 音量 + Zipformer 并行偷听）期间，
  于 300–500 ms 内以 < 0.1 ms CPU 开销区分「附和语」与「实质插话」：
  - D6-A 附和语（嗯/嗯嗯/好的/对对对/明白/知道了/行/哦好的等）：返回 'backchannel'，
    引擎待人声结束后平滑恢复 100% 音量，零卡顿续播（目标误打断率 < 10%）；
  - D6-B 实质插话（等一下/停一下/不对/先去加油站等）或累计人声达到 max_ms：
    立即返回 'barge_in'，触发清队列停播与新指令接管（目标召回率 >= 95%）。
"""

from __future__ import annotations

import re
from typing import Iterable, Sequence, Set, Tuple

from core import DEFAULT_BACKCHANNEL_MAX_MS
from core.interfaces import BackchannelDecision, BackchannelFilter

_CLEAN_RE = re.compile(r"[\s，。！？、；：“”‘’（）()《》【】\[\],.!?;:'\"\-—_~～]+")

# 核心附和词原子（按最长优先切分，支持「哦好的」「嗯知道了」「对对对」等组合）
DEFAULT_BACKCHANNEL_ATOMS: Tuple[str, ...] = (
    "知道了",
    "我知道了",
    "我明白了",
    "明白了",
    "没问题",
    "可以的",
    "好滴呀",
    "好的呀",
    "对对对",
    "嗯嗯嗯",
    "好好好",
    "行行行",
    "明白",
    "知道",
    "好的",
    "好吧",
    "好滴",
    "好哒",
    "好呀",
    "好嘞",
    "是的",
    "没错",
    "对对",
    "对呀",
    "对的",
    "嗯嗯",
    "嗯哼",
    "了解",
    "收到",
    "可以",
    "行吧",
    "行呀",
    "okay",
    "ok",
    "嗯",
    "啊",
    "哦",
    "喔",
    "噢",
    "呀",
    "对",
    "行",
    "好",
    "是",
)

# 明确否定或强打断词，命中后立即触发 barge_in。
DEFAULT_BARGE_IN_KEYWORDS: Tuple[str, ...] = (
    "不对",
    "不好",
    "不行",
    "不是",
    "不要",
    "不用",
    "别说",
    "别讲",
    "停一下",
    "停下",
    "等一下",
    "等等",
    "等会",
    "换个",
    "换一",
    "改成",
    "算了",
    "闭嘴",
    "静音",
    "取消",
    "暂停",
    "重说",
    "说重点",
    "先去",
    "先不",
    "停",
    "等",
    "别",
)

# 轻量化近音纠偏表（针对 14M 超小流式模型在短单/双音节附和词上的常见同音误识）
DEFAULT_HOMOPHONE_MAP: Tuple[Tuple[str, str], ...] = (
    ("明摆", "明白"),
    ("知到", "知道"),
    ("美错", "没错"),
    ("美错儿", "没错"),
    ("恩", "嗯"),
    ("摁", "嗯"),
    ("喔", "哦"),
    ("噢", "哦"),
    ("嗷", "哦"),
    ("队", "对"),
    ("兴", "行"),
)


class RuleBackchannelFilter(BackchannelFilter):
    """基于附和词表 + 组合切分 + 同音容错 + 否定/强打断保护 + 时长门控的极速附和判定器。"""

    def __init__(
        self,
        *,
        max_ms: float = DEFAULT_BACKCHANNEL_MAX_MS,
        max_backchannel_chars: int = 6,
        enable_homophone_norm: bool = True,
        extra_backchannels: Iterable[str] = (),
        extra_barge_in_keywords: Iterable[str] = (),
    ):
        self.max_ms = float(max_ms)
        self.max_backchannel_chars = int(max_backchannel_chars)
        self.enable_homophone_norm = bool(enable_homophone_norm)

        atoms: Set[str] = set(DEFAULT_BACKCHANNEL_ATOMS)
        for w in extra_backchannels:
            cw = self._clean(w)
            if cw:
                atoms.add(cw)
        # 按长度降序排列用于贪心匹配
        self._atoms: Tuple[str, ...] = tuple(sorted(atoms, key=len, reverse=True))

        barge_kws = list(DEFAULT_BARGE_IN_KEYWORDS)
        for w in extra_barge_in_keywords:
            cw = self._clean(w)
            if cw:
                barge_kws.append(cw)
        self._barge_in_keywords: Tuple[str, ...] = tuple(barge_kws)

    @staticmethod
    def _clean(text: str) -> str:
        return _CLEAN_RE.sub("", (text or "").strip()).lower()

    def _normalize_homophones(self, text: str) -> str:
        if not self.enable_homophone_norm or not text:
            return text
        out = text
        for src, dst in DEFAULT_HOMOPHONE_MAP:
            if src in out:
                out = out.replace(src, dst)
        return out

    def _is_pure_backchannel(self, text: str) -> bool:
        """判断整段文本是否完全由合法附和语原子拼接而成（且长度受控）。"""
        if not text or len(text) > self.max_backchannel_chars:
            return False

        # 动态规划判断是否可完全切分为附和原子（比简单贪心更稳健，如「哦好的」->「哦」+「好的」）
        n = len(text)
        dp = [False] * (n + 1)
        dp[0] = True
        for i in range(n):
            if not dp[i]:
                continue
            for atom in self._atoms:
                if text.startswith(atom, i):
                    dp[i + len(atom)] = True
                    if dp[n]:
                        return True
        return dp[n]

    def classify(self, partial_text: str, speech_ms: float) -> BackchannelDecision:
        """返回 'backchannel' | 'barge_in' | 'undecided'。"""
        # 1. 时长硬门控：累计人声达到或超过阈值直接判为实质打断
        if speech_ms >= self.max_ms:
            return "barge_in"

        cleaned = self._clean(partial_text)
        if not cleaned:
            return "undecided"

        # 2. 强否定 / 强打断关键词保护（如「不对」「不好」「等一下」「停一下」绝不误判为附和）
        for kw in self._barge_in_keywords:
            if kw in cleaned:
                return "barge_in"

        # 3. 原始文本直接命中纯附和组合
        if self._is_pure_backchannel(cleaned):
            return "backchannel"

        # 4. 短文本近音容错（仅在较短片段上启用，避免误把实质词改写为附和词）
        if self.enable_homophone_norm and len(cleaned) <= self.max_backchannel_chars:
            normed = self._normalize_homophones(cleaned)
            if normed != cleaned and self._is_pure_backchannel(normed):
                return "backchannel"

        # 「我明…」需再等一个字才能区分「我明白了」和「我明天…」，也允许前接「嗯」等附和。
        if len(cleaned) < self.max_backchannel_chars:
            lead, pronoun, tail = cleaned.rpartition("我")
            if pronoun and tail in {"", "明", "明白", "知", "知道"}:
                if not lead or self._is_pure_backchannel(lead):
                    return "undecided"

        # 5. 孤立单字可能是外放残音，等后续识别结果或累计人声达到上限。强打断词已优先处理。
        if len(cleaned) == 1:
            return "undecided"

        # 6. 其余实质内容立即判为真打断
        return "barge_in"

    def reset(self) -> None:
        pass
