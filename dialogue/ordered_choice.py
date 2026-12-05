"""Resolve explicit ordinal choices from closed lists and already spoken drafts."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence
import unicodedata

from core.interfaces import TurnMessage

_INTERRUPTED = "【被用户打断】"
_SILENT = "【尚未出声即被用户打断】"
_COMPLETE = re.compile(r"[。！？.!?]$")
_NUM = r"[零〇一二两三四五六七八九十0-9０-９]{1,3}"
_TIME_WORDS = r"班车|车次|班次|发车时间|时刻|时间"
_NAME_WORDS = r"昵称|名字|名称"
_MENU_WORDS = (
    rf"(?:候选|备选)(?:的)?(?:{_NAME_WORDS}|{_TIME_WORDS}|选项|项目|方案|名单)?"
    rf"|(?:{_NUM}(?:趟|个|项)?\s*)?(?:{_TIME_WORDS}|选项|方案|项目)"
)
_ORDER = r"从早到晚|从晚到早|由早到晚|由晚到早|按顺序|依次|按先后"
_MENU = re.compile(
    rf"(?P<label>{_MENU_WORDS})\s*(?:(?P<order>{_ORDER})(?:\s*(?:是|有|为|包括|如下))?\s*[:：]?"
    rf"|(?:是|有|为|包括|如下)\s*[:：]?|[:：])\s*"
    rf"|(?P<implicit>{_ORDER})(?:\s*(?:是|有|为|包括|如下))?\s*[:：]?"
)
_CLOCK = re.compile(
    rf"(?:凌晨|早上|上午|中午|下午|晚上)?(?:{_NUM}(?:点|时)(?:{_NUM}分?|半|一刻|三刻|整)?|[0-9]{{1,2}}[:：][0-9]{{2}})"
)
_VALUE = re.compile(r"[\w\u3400-\u9fff·:：.\- ]{1,24}")
_OPEN_ENDED = re.compile(r"等等|之类|其他|其它|例如|比如|不确定|可能|或者|或是|然后|接下来|等$|等候")
_NICKNAME = r"[\w·-]{1,12}(?: [A-Za-z0-9-]{1,12})?"
_SPOKEN_NAME = rf"""(?:“{_NICKNAME}”|「{_NICKNAME}」|‘{_NICKNAME}’|"{_NICKNAME}"|{_NICKNAME})"""
_SPOKEN_NAMES = re.compile(
    rf"(?:你|我们|大家)?(?:也)?可以叫(?P<who>[我你它她他]?)\s*(?P<a>{_SPOKEN_NAME})\s*[，,]\s*"
    rf"(?:也|还)可以叫(?P=who)\s*(?P<b>{_SPOKEN_NAME})"
)
_NAMING = re.compile(r"名字|名称|昵称|称呼|起名|取名|叫什么|怎么叫")
_UNFINISHED_NAMES = re.compile(r"等等|之类|比如|例如|还有|其他|其它|也行|什么的|…|\.{2,}")
_ACTION = r"改(?:用|选|成|为|坐)|换(?:用|到|成|为|坐)|使用|用|选(?:择|取)?|取|挑"
_PREFIX = r"(?:(?:还是|那就|请|帮我|再|就|先|改|现在)\s*)*"
_SPEAKER_REF = r"你(?:刚才|之前)?(?:提(?:到|过)?|说(?:过)?|给出)的"
_LIST_REF = rf"(?:(?:候选|备选|列表|名单|顺序)(?:名单|选项|列表)?(?:里|中|中的|里的)?|{_SPEAKER_REF})"
_UNIT = rf"(?:个(?:{_NAME_WORDS}|选项|方案)?|项|条|趟(?:班车)?|班(?:车)?|{_NAME_WORDS})"
_ORDINAL = re.compile(rf"{_PREFIX}(?:{_ACTION})\s*(?P<ref>{_LIST_REF})?\s*第\s*(?P<index>{_NUM})\s*(?P<unit>{_UNIT})(?:吧|就行|即可)?")
_PREVIOUS_ORDINAL = re.compile(rf"{_PREFIX}(?:{_ACTION})\s*(?:{_LIST_REF})?\s*第\s*(?P<index>{_NUM})\s*{_UNIT}")
_RELATIVE = re.compile(
    rf"{_PREFIX}(?:{_ACTION})\s*(?P<ref>{_LIST_REF})?\s*(?:(?:比(?:它|原来的?|之前的?|那一班|上次的?)\s*)?"
    rf"(?P<direction>下|上|后|前|晚|早)\s*(?:一|1|１)?\s*(?P<unit>{_UNIT}))(?:的)?(?:吧|就行|即可)?"
)
_KEEP = re.compile(r"(?:原来的?)?(?:其他|其余|其余内容|其他内容|称呼|叫法|开场|问候|其它细节)(?:都)?(?:保持)?(?:一样|不变|照旧|原样|相同)")
_REPEAT = re.compile(r"(?:(?:请|帮我|再|重新|完整|原样|按原句|直接)\s*)*(?:说|读|念|重说)(?:完整的话|一整句|整句|一遍|一次)(?:吧|就行|即可)?")
_JUST_VALUE = re.compile(rf"(?:(?:只|直接|请|帮我)\s*)*(?:告诉我|说出|说一下|读出|回答)(?:这项|这一项|它的)?(?:{_NAME_WORDS}|{_TIME_WORDS}|选项|结果)(?:吧|就行|即可)?")
_STATUS = re.compile(r"(?:那一?班|原来那一?班|上一个|原选项|之前那一项)(?:赶不上|来不及|不行|用不了)(?:了)?")
_STATEMENT = re.compile(r"[。！？!?；;\n]+|(?<![0-9])\.(?![0-9])")


@dataclass(frozen=True)
class _MenuData:
    values: tuple[str, ...]
    kind: str
    order: str
    turn: int
    spoken_by_assistant: bool


@dataclass(frozen=True)
class _Request:
    index: int | None
    direction: str
    kind: str
    preserve: bool
    reference: str


def _key(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def _number(text: str) -> int:
    text = unicodedata.normalize("NFKC", text)
    if text.isascii() and text.isdecimal():
        return int(text)
    digits = {c: n for n, c in enumerate("零一二三四五六七八九")}
    digits["〇"] = 0
    digits["两"] = 2
    if "十" in text:
        high, _, low = text.partition("十")
        return (digits.get(high, -1) if high else 1) * 10 + (digits.get(low, -100) if low else 0)
    return int("".join(str(digits[char]) for char in text)) if text and all(char in digits for char in text) else -1


def _clock_minutes(value: str) -> int | None:
    text = unicodedata.normalize("NFKC", value)
    match = re.fullmatch(r"(凌晨|早上|上午|中午|下午|晚上)?(.+)", text)
    if not match:
        return None
    period, clock = match.groups()
    if ":" in clock:
        hour_text, minute_text = clock.split(":", 1)
        hour, minute = _number(hour_text), _number(minute_text)
    else:
        hour_text, minute_text = re.split(r"[点时]", clock, maxsplit=1)
        hour = _number(hour_text)
        named_minutes = {"": 0, "整": 0, "半": 30, "一刻": 15, "三刻": 45}
        minute = named_minutes.get(minute_text, _number(minute_text.removesuffix("分")))
    if not (0 <= hour < 24 and 0 <= minute < 60):
        return None
    if period in ("中午", "下午", "晚上") and 1 <= hour < 12:
        hour += 12
    return hour * 60 + minute


def _visible(turn: TurnMessage) -> str | None:
    text = turn.content.strip()
    if turn.role == "user":
        return text or None
    if turn.role != "assistant" or text.endswith(_SILENT):
        return None
    text = text.removesuffix(_INTERRUPTED).rstrip()
    # Even an interrupted turn may contain a full sentence already spoken.
    return text if _COMPLETE.search(text) else None


def _kind(text: str) -> str:
    if re.search(_TIME_WORDS, text) or re.search(r"班|趟", text):
        return "time"
    if re.search(_NAME_WORDS, text):
        return "name"
    return ""


def _values(text: str) -> tuple[str, ...] | None:
    if _OPEN_ENDED.search(text):
        return None
    items = re.split(r"[、，,]", text.strip(" ，,:："))
    last = re.split(r"以及|和|与|及", items.pop())
    if len(last) > 2:
        return None
    items.extend(last)
    values = tuple(value.strip().strip('“”「」《》"').strip() for value in items)
    if not 2 <= len(values) <= 12 or any(not _VALUE.fullmatch(value) for value in values):
        return None
    return values if len({_key(value) for value in values}) == len(values) else None


def _menus(history: Sequence[TurnMessage]) -> list[_MenuData]:
    groups: dict[tuple[str, ...], _MenuData] = {}
    for turn, message in enumerate(history):
        spoken = _visible(message)
        if not spoken:
            continue
        for sentence in _STATEMENT.split(spoken):
            match = _MENU.search(sentence)
            if match:
                values = _values(sentence[match.end():])
                if not values:
                    continue
                order = match["order"] or match["implicit"] or ""
                label = match["label"] or ""
            else:
                names = _SPOKEN_NAMES.fullmatch(sentence.strip())
                if not names or _UNFINISHED_NAMES.search(spoken):
                    continue
                previous_turn = history[turn - 1].content if turn else ""
                quoted = all(names[key][0] in '“「‘"' for key in ("a", "b"))
                if not (names["who"] or quoted or _NAMING.search(previous_turn)):
                    continue
                values = tuple(names[key].strip('“”「」‘’"') for key in ("a", "b"))
                if any(re.search(r"或|等$", value) for value in values) or _key(values[0]) == _key(values[1]):
                    continue
                if not names["who"] and not quoted and any(value[0] in "我你它她他" for value in values):
                    continue
                order, label = "", "昵称"
            count = re.match(rf"({_NUM})(?:趟|个|项)", label)
            if count and _number(count[1]) != len(values):
                continue
            kind = _kind(label) or ("time" if all(_CLOCK.fullmatch(value) for value in values) else "")
            if kind == "time" and not all(_CLOCK.fullmatch(value) for value in values):
                continue
            key = tuple(map(_key, values))
            previous = groups.get(key)
            if previous and previous.order and not order:
                order = previous.order
            if previous and previous.kind and not kind:
                kind = previous.kind
            assistant_list = message.role == "assistant" or bool(previous and previous.spoken_by_assistant)
            groups[key] = _MenuData(values, kind, order, turn, assistant_list)
    return list(groups.values())


def _request(text: str) -> _Request | None:
    selected: tuple[int | None, str, str, str] | None = None
    preserve = False
    just_value = False
    kind = ""
    for clause in re.split(r"[，,。！？!?；;\n]", text):
        clause = clause.strip()
        if not clause or clause in ("等一下", "等下", "等等"):
            continue
        ordinal = _ORDINAL.fullmatch(clause)
        relative = _RELATIVE.fullmatch(clause)
        if ordinal or relative:
            if selected is not None:
                return None
            if ordinal:
                index = _number(ordinal["index"]) - 1
                if index < 0:
                    return None
                selected = (index, "", _kind(ordinal["unit"]), ordinal["ref"] or "")
            else:
                selected = (None, relative["direction"], _kind(relative["unit"]), relative["ref"] or "")
        elif _KEEP.fullmatch(clause) or _REPEAT.fullmatch(clause):
            preserve = True
        elif _JUST_VALUE.fullmatch(clause):
            just_value = True
            kind = _kind(clause)
        elif not _STATUS.fullmatch(clause):
            return None
    if selected is None or (preserve and just_value):
        return None
    index, direction, unit_kind, reference = selected
    if kind and unit_kind and kind != unit_kind:
        return None
    return _Request(index, direction, kind or unit_kind, preserve, reference)


def _mentions(text: str, value: str) -> list[re.Match[str]]:
    first = r"(?<![A-Za-z0-9])" if value[0].isascii() and value[0].isalnum() else ""
    last = r"(?![A-Za-z0-9])" if value[-1].isascii() and value[-1].isalnum() else ""
    return list(re.finditer(first + re.escape(value) + last, text))


def _anchors(menu: _MenuData, draft: str, prior_user: str):
    anchors = {index for index, value in enumerate(menu.values) if _mentions(draft, value)}
    previous_ordinal = _PREVIOUS_ORDINAL.match(prior_user)
    if previous_ordinal:
        number = _number(previous_ordinal["index"]) - 1
        if 0 <= number < len(menu.values):
            anchors.add(number)
    elif re.match(rf"{_PREFIX}(?:{_ACTION})", prior_user):
        anchors.update(index for index, value in enumerate(menu.values) if _mentions(prior_user, value))
    return anchors


def _relative_offset(menu: _MenuData, direction: str) -> int | None:
    if not menu.order:
        return None
    if direction in "下后":
        return 1
    if direction in "上前":
        return -1
    if menu.kind != "time" or menu.order not in ("从早到晚", "从晚到早", "由早到晚", "由晚到早"):
        return None
    ascending = menu.order in ("从早到晚", "由早到晚")
    minutes = [_clock_minutes(value) for value in menu.values]
    if any(value is None for value in minutes) or any(
        first == second or (first < second) != ascending for first, second in zip(minutes, minutes[1:])
    ):
        return None
    return 1 if (direction == "晚") == ascending else -1


def exact_choice_reply(history: Sequence[TurnMessage], text: str) -> str | None:
    """Select one supported list item or make one exact replacement in a spoken draft."""
    request = _request(text)
    if request is None:
        return None
    recent = [turn for turn in history[-6:] if turn.role != "system"]
    if not recent:
        return None
    draft = (_visible(recent[-1]) or "") if recent[-1].role == "assistant" else ""
    prior = next(((i, turn.content) for i, turn in reversed(list(enumerate(recent))) if turn.role == "user"), (-1, ""))
    viable = []
    for menu in _menus(recent):
        if re.fullmatch(_SPEAKER_REF, request.reference) and not menu.spoken_by_assistant:
            continue
        if request.kind and menu.kind and request.kind != menu.kind:
            continue
        # A list that was just read aloud contains every option, not a selection.
        anchor_draft = "" if menu.turn == len(recent) - 1 else draft
        anchors = _anchors(menu, anchor_draft, prior[1])
        if len(anchors) > 1:
            return None
        if not (anchors or request.reference or menu.turn >= prior[0]):
            continue
        viable.append((menu, anchors))
    if len(viable) != 1:
        return None
    menu, anchors = viable[0]
    if request.index is not None:
        index = request.index
    else:
        offset = _relative_offset(menu, request.direction)
        if offset is None or len(anchors) != 1:
            return None
        index = next(iter(anchors)) + offset
    if not 0 <= index < len(menu.values):
        return None
    value = menu.values[index]
    if not request.preserve:
        return value + "。"
    if len(anchors) != 1 or not draft:
        return None
    matches = _mentions(draft, menu.values[next(iter(anchors))])
    if len(matches) != 1:
        return None
    old = matches[0]
    return draft[:old.start()] + value + draft[old.end():]
