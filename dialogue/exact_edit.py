"""Apply a single, unambiguous change to an identifiable spoken draft."""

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
WHEN = re.compile(rf"{DAY}(?:(?:早|晚)?{CLOCK})?|(?:早|晚)?{CLOCK}")
DEADLINE_KIND = r"(?:提交|上交|报名|交稿|收件|缴费|付款|投票|审核|申请|报到|登记|入场|签到|预约)"
DEADLINE_NAME = rf"{DEADLINE_KIND}?(?:截止(?:时间|日期|日)?|最后期限)"
DEADLINE_EDIT = re.compile(
    rf"(?:请)?(?P<only>只|仅|就)?(?:把|将)?(?P<name>{DEADLINE_NAME})?"
    rf"(?:改到|改成|改为|调到|调整到|调整为|推迟到|提前到|顺延到|延到|延至|挪到|换到|换成)(?P<when>{WHEN.pattern})"
)
ONLY_DEADLINE = re.compile(rf"(?:请)?(?:就|只|仅)(?:动|改|改动|修改|调整)(?:一下)?(?P<name>{DEADLINE_NAME})")
KEEP_NOTICE = re.compile(r"(?:其[余他它]|别的)(?:内容|要求|条件|部分)?(?:都)?(?:不要动|别动|不动|别改|不要改|不改|保持不变|不变|照旧)")
READ_NOTICE = re.compile(r"(?:请)?(?:直接说通知|重说整条通知|重新念一遍|重说整句|重念一遍|再念一遍)")
NOTICE_START = re.compile(
    r"(?:(?P<literal>(?:通知原文|原通知|通知内容|提醒原文)\s*[：:]|"
    r"(?:通知(?:上|里)?写着|原话是|(?:之前|先前)定的是|给大家的通知是)\s*[：:，,]?)\s*|"
    r"(?:我要|我想|请帮我|帮我|请)?(?:写|拟|发)(?:一[条份则]|个)?(?:语音|书面)?(?:通知|提醒)[，,：:]\s*"
    r"(?:(?P<directive>让|提醒)(?=大家|小组|各|每|全|同学|组员|同事|成员))?)"
)
NOTICE_ADD = re.compile(r"(?:先写|补充一句|补充[：:]|再加(?:上)?一句|加上一句)[，,：:\s]*")
DEADLINE_LABEL = r"(?:截止(?:时间|日期|日)?|截至|最后期限)(?:是|为|定在|定于|到|至)?[：:\s]*"
TOPIC_CHANGE = re.compile(r"撤回|撤销|作废|取消|换个话题|换个问题|换一条|另一(?:个|条|份|则|件)|另写|另发|重新写")
UNSAFE_NOTICE = re.compile(
    r"如果|假[如设]|也许|可能|或者|还是|二选一|待定|待确认|暂定|尚未|要么|没|顺便|另外|"
    r"帮我|告诉我|(?:别|不要)(?:写|抄|说|改|念)|不确定|不是|不用|不必|无需|不要求|"
    r"原样|原封不动|照[抄读念搬]|逐字|复制|翻译成|改为|改成|[？?\n`“”‘’「」『』\"【】]"
)
NOTICE_QUOTES = {"“": "”", "‘": "’", "「": "」", "『": "』", '"': '"'}
END_CLAUSE = r"(?:$|[。！!，,；;])"
EVENT = r"(?:开场|开幕|开会|开课|开演|开始|签到|集合|出发|入场|报到)"


def _new_deadline(text: str) -> tuple[str, str] | None:
    """The change may name its scope before or after the replacement."""
    when = None
    kind = ""
    named = limited = False
    for part in re.split(r"[，,。；;]+", text.strip().rstrip("！!。")):
        part = part.strip()
        scope = ONLY_DEADLINE.fullmatch(part)
        field = ""
        if scope:
            named = limited = True
            field = scope["name"]
        elif KEEP_NOTICE.fullmatch(part):
            limited = True
        elif not READ_NOTICE.fullmatch(part):
            edit = DEADLINE_EDIT.fullmatch(part)
            if not edit or when is not None:
                return None
            when = edit["when"]
            named |= bool(edit["name"])
            limited |= bool(edit["only"])
            field = edit["name"] or ""
        qualifier = re.match(DEADLINE_KIND, field)
        if qualifier:
            if kind and qualifier[0] != kind:
                return None
            kind = qualifier[0]
    return (when, kind) if when and named and limited else None


def _notice_deadline(draft: str) -> re.Match | None:
    candidate = None
    has_label = False
    times = list(WHEN.finditer(draft))
    for match in times:
        before, after = draft[:match.start()], draft[match.end():]
        due = re.match(rf"(?:之|以)?前(?:提交|完成|上交|上传|寄出|报送|报名|报到|发送|缴纳|送达|发给|交[稿表付回齐到给]|交{END_CLAUSE})", after)
        labelled = (re.search(DEADLINE_LABEL + "$", before) and (due or re.match(r"(?:整)?" + END_CLAUSE, after))
                    or re.match("截止" + END_CLAUSE, after))
        if labelled or due:
            clause = re.split(r"[，,。；;]", before)[-1]
            if (candidate or re.search(r"(?:上|每|个)$", before) or re.search(r"不在|别在|并非|不能|请勿", clause)
                    or re.match(r"(?:左右|前后|或|到|至|以后|之后)", after)):
                return None
            candidate, has_label = match, bool(labelled)
        elif not (re.search(EVENT + r"(?:时间)?(?:是|为|在|定在|定于)?[：:\s]*$", before)
                  or re.match(EVENT, after)):
            return None
    return candidate if len(times) == 1 or has_label else None


def _retimed_notice(history: Sequence[TurnMessage], text: str) -> str | None:
    edit = _new_deadline(text)
    if not edit:
        return None
    new, kind = edit

    # An interrupted assistant may have spoken only the deadline. The draft
    # and its immediately following addition both belong to the user.
    recent = history[-4:]
    user_indices = [i for i, turn in enumerate(recent) if turn.role == "user"]
    if not user_indices:
        return None
    source_index = user_indices[-1]
    original = recent[source_index].content.strip()
    addition = ""
    continuation = NOTICE_ADD.match(original)
    if continuation and len(user_indices) >= 2:
        addition = original[continuation.end():].strip()
        # An addition must open with the deadline itself. A new assignment
        # with a different subject could belong to a separate notice.
        if not re.match(rf"(?:(?:请)?(?:在|于)|最迟|最晚|{DEADLINE_LABEL})?(?:{WHEN.pattern})", addition):
            return None
        source_index = user_indices[-2]
        original = recent[source_index].content.strip()
    if any(turn.role not in ("assistant", "user") or TOPIC_CHANGE.search(turn.content)
           for turn in recent[source_index:]):
        return None
    start = NOTICE_START.match(original)
    if not start:
        return None
    draft = original[start.end():].strip()
    if start["literal"] and draft[:1] in NOTICE_QUOTES:
        close = NOTICE_QUOTES[draft[0]]
        quote_end = re.search(re.escape(close) + r"[。！!]?$", draft)
        if not quote_end:
            return None
        draft = draft[1:quote_end.start()]
    if not draft:
        return None
    if start["directive"]:
        draft = "请" + draft
    if addition:
        draft += ("" if draft.endswith(("。", "！", "!")) else "。") + addition
    if len(draft) > 180 or UNSAFE_NOTICE.search(draft) or (not start["literal"] and re.search("别|不", draft)):
        return None
    old = _notice_deadline(draft)
    if not old:
        return None
    before, after = draft[:old.start()], draft[old.end():]
    original_kind = re.search(rf"({DEADLINE_KIND})(?:的)?{DEADLINE_LABEL}$", before)
    if kind and original_kind and kind != original_kind[1]:
        return None
    # Delegate partial replacements; dropping an existing date or time of
    # day would change more than the author requested.
    if (bool(re.match(DAY, old[0])) != bool(re.match(DAY, new))
            or bool(re.search(CLOCK, old[0])) != bool(re.search(CLOCK, new))):
        return None
    edited = before + new + after
    return edited if start["literal"] or edited.endswith(("。", "！", "!")) else edited + "。"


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
        return _retimed_meeting(history, text) or _retimed_notice(history, text)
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
