"""Apply one explicitly quoted substitution to an identifiable spoken draft."""

from __future__ import annotations

import re
from typing import Sequence

from core.interfaces import TurnMessage

QUOTES = str.maketrans({symbol: '"' for symbol in "“”‘’「」『』"})
SOURCE = r'(?:原文|原句|草稿|原通知|通知原文|待改原句)(?:是|为|如下)?[：:]?\s*"(?P<source>[^"\r\n]{1,240})"'
CHANGE = (
    r'(?:请)?(?:把|将)(?:刚才(?:那句)?(?:说的)?|上一句(?:里|中)的?)?'
    r'"(?P<old>[^"\r\n]{1,64})"(?:改为|改成|换成|替换成|替换为)"(?P<new>[^"\r\n]{1,64})"'
    r'(?:[，,](?:其[他余]|别的)(?:内容)?(?:都)?(?:保持)?不变)?'
    r'(?:[，,](?:请)?(?:重说整句|直接说整句|再读一遍|念出整句))?[。！!]?'
)
EDIT = re.compile(rf'(?:{SOURCE}[。，,;；\s]+)?{CHANGE}')
FULL_SOURCE = re.compile(SOURCE + r'[。！!]?')
MARKERS = ("【尚未出声即被用户打断】", "【被用户打断】")
NUM = r"[0-9〇零一二两三四五六七八九十]{1,4}"
DAY = rf"(?:(?:下下|下|这|本)?(?:星期|礼拜|周)[一二三四五六日天]|今天|明天|后天|{NUM}月{NUM}[日号])"
HOUR = r"(?:[01]?[0-9]|2[0-3]|零|两|[一二三四五六七八九]|十[一二三四五六七八九]?|二十[一二三]?)"
CLOCK = rf"(?:凌晨|早晨|早上|上午|中午|下午|傍晚|晚上)?(?:{HOUR}[点时](?:半|一刻|三刻|{NUM}分?)?|(?:[01]?[0-9]|2[0-3])[:：][0-5][0-9])"
RETIME = re.compile(
    rf"(?:(?:等一下|等等|我说错了|我记错了|更正一下|请|那|时间有变)[，,。\s]*)*"
    rf"(?:(?:请)?把)?(?:(?:见面|集合|会议|碰头|活动|会合|见面会|会面)?时间)?"
    rf"(?:改到|改成|改为|改在|改至|调整到|调整为|推迟到|提前到|挪到|换成|换到)(?P<when>{DAY}{CLOCK})"
    rf"[，,。\s]*(?:但|不过)?(?:地点|地址|集合点|见面地点|碰头地点|位置)"
    rf"(?:还是原来(?:那[个里]|的)?|仍用原地(?:点)?|照旧|不变|保持不变|沿用原来(?:的)?|还是老地方)"
    rf"(?:[，,](?:请)?(?:重说整句|直接说通知|重新说一遍))?[。！! ]*"
)
PLACE = re.compile(
    r"(?:在|约在|定在)([^，,。；;！？!?在]{1,22}?)(?:集合|会合|碰头|见面|见|签到|开会|上车|汇合)"
    r"|(?:约了|地点是|地点为|地点定在|集合点是|集合点为)([^，,。；;！？!?]{1,22})(?=$|[，,。；;！？!?])"
)
GATE = re.compile(r"(?:(?:东|西|南|北|正|侧|前|后)门(?:口)?|[一二三四五六七八九0-9]号(?:门|入口)|入口|门口)")
FACILITY_END = re.compile(r"(?:馆|院|楼|公园|车站|广场|学校|校区|中心|商场|教室|礼堂|剧场|会场|公司|大厦|机场|书店|餐厅)$")


def _retimed_meeting(history: Sequence[TurnMessage], text: str) -> str | None:
    """Confirm a new explicit time only when the user asks to keep a known venue."""
    change = RETIME.fullmatch(text)
    if not change:
        return None
    places = []
    for turn in history[-6:]:
        if turn.role != "user":
            continue
        if re.search(r"换个话题|另一个问题|先不说这个|取消|(?:地点|地址|集合点).{0,5}(?:没定|未定|待定|再说|没确定)", turn.content):
            places.clear()
            continue
        for location in PLACE.finditer(turn.content):
            name = (location[1] or location[2]).strip()
            clause = re.split(r"[,，。;；]", turn.content[:location.start()])[-1]
            if (re.search(r"如果|假如|[？?]", turn.content)
                    or re.search(r"或者|还是|备选|不确定|可能|是否|别|不要|不$|不去|放弃|原先|原本|之前", clause)
                    or re.search(r"或者|还是|和|或|任选|待定|哪里|哪儿|什么地方|再说|附近|如果|可能|不一定|[、/]", name)):
                return None
            if name not in places:
                places.append(name)
    if len(places) == 1:
        venue = places[0]
    elif len(places) == 2 and FACILITY_END.search(places[0]) and GATE.fullmatch(places[1]):
        venue = places[0] if places[0].endswith(places[1]) else "".join(places)
    else:
        return None
    return f"我们{change['when']}在{venue}见。"


def _capture(match: re.Match, text: str, group: str) -> str:
    start, end = match.span(group)
    return text[start:end]


def exact_edit_reply(history: Sequence[TurnMessage], text: str) -> str | None:
    """Keep all other words unchanged. Decline multiple matches or extra tasks."""
    text = text.strip()
    if len(text) > 450:
        return None
    change = EDIT.fullmatch(text.translate(QUOTES))
    if not change:
        return _retimed_meeting(history, text)
    old, new = (_capture(change, text, item) for item in ("old", "new"))
    if change["source"]:
        draft = _capture(change, text, "source")
    else:
        draft = ""
        if not history:
            return None
        recent = history[-1]
        if recent.role not in ("user", "assistant"):
            return None
        latest = recent.content.strip()
        interrupted = recent.interrupted or latest.endswith(MARKERS)
        if recent.role == "assistant" and not interrupted and old in latest:
            labelled = FULL_SOURCE.fullmatch(latest.translate(QUOTES))
            draft = _capture(labelled, latest, "source") if labelled else latest
        # When a draft was interrupted, a labelled user-supplied original can
        # contain more than the portion that was already spoken.
        candidates = [recent]
        if recent.role == "assistant" and len(history) > 1 and history[-2].role == "user":
            candidates.append(history[-2])
        for turn in candidates if not draft else ():
            original = turn.content.strip()
            labelled = FULL_SOURCE.fullmatch(original.translate(QUOTES))
            if labelled:
                draft = _capture(labelled, original, "source")
                break
        if not draft and recent.role == "assistant":
            draft = recent.content.strip()
            for suffix in MARKERS:
                draft = draft.removesuffix(suffix)
            if interrupted and not draft.endswith(("。", "！", "？", ".", "!", "?")):
                return None
        if not draft:
            return None
    if draft.count(old) != 1:
        return None
    reply = draft.replace(old, new)
    if (len(reply) > 240 or any(mark in reply for mark in (*MARKERS, "`", "**", "](", "\n"))
            or len(re.findall(r"[。！？!?]+", reply)) > 2):
        return None
    return reply
