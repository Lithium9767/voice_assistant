"""Draft a postponement notice only when the user explicitly says the date is open."""

from dataclasses import dataclass
import re


_KIND = r"(?:活动|讲座|比赛|培训|演出|会议|研讨会|读书会|分享会|说明会|展览|彩排|演练|见面会|交流会|运动会|开放日|工作坊|座谈会|论坛|路演|义卖|参观)"
_EVENT = rf"[\u4e00-\u9fffA-Za-z0-9]{{0,12}}?{_KIND}"
_NON_NAME = re.compile(r"如果|要是|假[如设]|可能|听说|据说|好像|是否|[没未不别或和与把将请想问也]|另一|另外|还有|以及|同时|建议|希望|考虑|取消|原定|原本|明天|下周|本周|昨天|今天|星期|周[一二三四五六日天]|\d月|的话")
_POSTPONED = re.compile(rf"(?:本次|这次|本场|这场|这项)?(?P<event>{_EVENT})(?:已经|现已|确定|决定|已|要)?(?P<status>延期|推迟|延后|改期)(?:举办|举行|进行)?了?")
_DATE = r"(?:具体的?|新的?|调整后的?)?(?:日期|时间|日程|安排)"
_LATER = r"(?:另行|稍后|之后|后续|再)(?:通知|公布)(?:大家)?"
_DATE_PENDING = re.compile(
    rf"{_DATE}(?:还|尚|仍|暂时|暂|目前)?"
    rf"(?:待定|不确定|(?:未|没(?:有)?)(?:定|确定|敲定)(?:下(?:来)?|好)?|{_LATER})|"
    rf"(?:等)?(?:{_DATE})?(?:确定|敲定|订好|定下(?:来)?)(?:以后|之后|后|了)?{_LATER}"
)
_OMIT_DATE = re.compile(rf"(?:先)?(?:别|不要|不用|不必)(?:写|填|加|附上|写上|写明)(?:具体)?(?:日期|时间)")
_DRAFT = re.compile(
    r"(?:那就|那|现在)?(?:请|麻烦|帮我|请帮我|麻烦帮我)?(?:用)?(?:一句话|简短地)?"
    r"(?:(?:在群里|给大家|在群里给大家)通知(?:一下|大家)?|"
    r"(?:(?:给群里|在群里|给大家|往群里|给我)?(?:写|拟|起草|草拟|发))(?:一)?(?:句|则|条|个|份)?"
    r"(?:简短的?)?(?:延期|改期)?(?:通知|群公告|公告)(?:发到群里|发给大家)?)"
)
_BREAK = re.compile(r"等一下|等等|等会儿|稍等|停一下")
_CARRY = re.compile(
    r"务必|必须|别忘|记得(?:写|说|提)|还要(?:写|说|提)|重申|照旧|不变|仍然?有效|继续有效|"
    r"(?:通知|公告)(?:里|中|上)(?:要|别|不要|请|应|写)|(?:撤销|取消)延期|恢复原定|照常(?:举行|开赛|进行)"
)
_SPLIT = re.compile(r"[，,、。.!！；;：:\n]+")
_PREVIOUS = re.compile(
    rf"(?:我们|我)?(?:想|打算|计划|准备)?(?:给[^，。？！]{{1,12}})?"
    rf"(?:安排|举办|组织|筹备)(?:一场|一次|一个|半天|一整天)?(?P<event>{_EVENT})"
)
_REFERENCE = re.compile(rf"(?:这次|这个|这场|刚才的)(?P<kind>{_KIND})")


def _previous_event(history):
    """Look back one user turn, or through one explicit reference to that event."""
    users = (turn.content.strip().rstrip("。！.!") for turn in reversed(history) if turn.role == "user")
    latest = next(users, "")
    match = _PREVIOUS.fullmatch(latest)
    reference = _REFERENCE.search(latest)
    if not match and reference and not re.search(r"另|换|取消|改[成为]|[？?]", latest):
        match = _PREVIOUS.fullmatch(next(users, ""))
        if match and reference["kind"] != "活动" and not match["event"].endswith(reference["kind"]):
            return None
    if match and not _NON_NAME.search(match["event"]):
        return match["event"]
    return None


@dataclass
class _Notice:
    event: str = ""
    status: str = ""
    pending: bool = False
    omit_date: bool = False
    later: bool = False
    draft: bool = False


def _parse(text):
    facts = _Notice()
    for part in _SPLIT.split(text):
        part = part.strip()
        if not part or _BREAK.fullmatch(part):
            continue
        status = _POSTPONED.fullmatch(part)
        if status and not facts.event and not _NON_NAME.search(status["event"]):
            facts.event = status["event"]
            facts.status = "改期" if status["status"] == "改期" else "延期"
        elif _DATE_PENDING.fullmatch(part):
            facts.pending = True
            facts.later |= bool(re.search(_LATER, part))
        elif _OMIT_DATE.fullmatch(part):
            facts.omit_date = True
        elif _DRAFT.fullmatch(part):
            facts.draft = True
        else:
            return None
    return facts


def pending_notice_reply(history, text):
    if "通知" not in text and "公告" not in text:
        return None
    facts = _parse(text)
    if not facts or not facts.draft:
        return None
    turns = [(i, m.content) for i, m in enumerate(history) if m.role == "user"][-2:]
    if any(_CARRY.search(utterance) for _, utterance in turns):
        return None
    source = len(history)
    if not (facts.event and (facts.pending or facts.omit_date)):
        # Any unparsed intervening user instruction can change the subject, reverse
        # the decision, or require another detail in the notice. Let the model handle it.
        need_event_for_old_date = False
        for i, utterance in reversed(turns):
            previous = _parse(utterance)
            if not previous or not (previous.event or previous.pending or previous.omit_date):
                return None
            if previous.event:
                if facts.event and (facts.event, facts.status) != (previous.event, previous.status):
                    return None
                if not facts.event:
                    facts.event, facts.status, source = previous.event, previous.status, i
                need_event_for_old_date = False
            elif facts.event and not (facts.pending or facts.omit_date):
                # A date stated before a newly named event may describe another one.
                need_event_for_old_date = True
            facts.pending |= previous.pending
            facts.omit_date |= previous.omit_date
            facts.later |= previous.later
            if facts.event and (facts.pending or facts.omit_date) and not need_event_for_old_date:
                break
        if need_event_for_old_date:
            return None
    if not facts.event or not (facts.pending or facts.omit_date):
        return None
    if facts.event == "活动":
        facts.event = _previous_event(history[:source]) or "本次活动"
    ending = "，具体时间另行通知。"
    if facts.omit_date:
        ending = "，后续会再通知大家。" if facts.later else "。"
    return f"{facts.event}{facts.status}举行{ending}"
