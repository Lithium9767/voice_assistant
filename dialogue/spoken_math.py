"""Exact answers to unambiguous arithmetic in spoken Chinese, offline."""

from __future__ import annotations

import re
import unicodedata
from fractions import Fraction
from typing import Sequence

from core.interfaces import TurnMessage


DIGITS = "零一二三四五六七八九"
SMALL_UNITS = {"十": 10, "百": 100, "千": 1000}
CN = "零〇一二两三四五六七八九十百千万亿"
NUMBER = rf"(?:[0-9]+(?:\.[0-9]+)?|[{CN}]+(?:点[零〇一二两三四五六七八九]+)?)"
OPERATORS = {"加上": "+", "加": "+", "+": "+", "减去": "-", "减": "-", "-": "-",
             "乘以": "*", "乘": "*", "×": "*", "*": "*", "除以": "/", "÷": "/", "/": "/"}
OP = "|".join(map(re.escape, OPERATORS))
EXPRESSION = re.compile(
    rf"(?P<expression>(?:负|-)?{NUMBER}(?:(?:{OP})(?:负|-)?{NUMBER})+)"
    r"(?:等于|等于多少|等于几|是多少|是几|得多少|得几|是多少呢|结果是多少)?(?:吗|呢|呀|啊)?[?。!.]*$"
)
NEGATION = re.compile(r"(?:不要|不用|不必|别|不需要)(?:再|去|帮我)?(?:算|计算|回答)")
META = re.compile(r"翻译|翻成|复述|照读|朗读|照念|念一下|念一遍|读一下|读出来|念出来|怎么念|原样|为什么|解释|算式怎么读|怎么计算|写(?:成|个|一[句条段])|举例|编[个一句]|设为|改成|假设|如果.{0,20}(?:否则|或者)")
AMOUNT_UNIT = r"(?:元|块钱|小时|分钟|秒|千克|公斤|克|毫升|升|米|厘米|公里|张|块|本|支|颗|枚|个|件|根|瓶|盒|包|袋|只|份|页|道|条|粒|杯|辆)"
GROUP_UNIT = r"(?:个人|位同学|位朋友|位学生|位小朋友|名同学|名学生|名队员|个小组|个组|个班|支队伍|人|组|队|份)"
SHARE = r"(?:平分|均分|平均分(?:配)?(?:给|成)?|均摊|分摊|平摊)"
PER_PERSON = re.compile(r"(?:每(?:个[人组班]|一?(?:个人|人|位|组|队|份|班))|一人|人均|各人).{0,8}(?:多少|几|能[分拿得领]到几)")
TIME_UNIT = {"秒钟": 1, "秒": 1, "分钟": 60, "小时": 3600}
DURATION = re.compile(rf"(?P<n>{NUMBER}|半)\s*个?(?P<half>半?)(?P<unit>秒钟|秒|分钟|小时)(?P<tail>半?)")
WEEKDAY = re.compile(r"(?:星期|礼拜|周)([一二三四五六日天])(?!次|个|小时|分钟)")
FREQUENCY = re.compile(rf"(?:每(?:个)?(?:星期|礼拜|周)|一(?:星期|周))[^，。！？,?！]{{0,10}}?({NUMBER})次")
TOTAL = re.compile(r"(?:一共|总共|合计|总计|合起来|加起来|总时长|总计时长|总(?:共)?时[长间])")
SWITCH = re.compile(r"换个话题|另一个问题|说个别的|说点别的|改(?:成|为)|取消|改口|说错|更正|改一下")


def _integer(text: str) -> int:
    """Parse conventional place-value numbers; decline ambiguous colloquialisms."""
    if not text:
        return 0
    if text.isascii() and text.isdigit():
        return int(text)
    text = text.replace("两", "二").replace("〇", "零")
    if all(c in DIGITS for c in text):
        return int("".join(str(DIGITS.index(c)) for c in text))
    for symbol, value in (("亿", 10**8), ("万", 10**4)):
        if symbol in text:
            left, right = text.split(symbol, 1)
            if not left or symbol in right or (len(right) == 1 and right in DIGITS[1:]):
                raise ValueError("ambiguous large unit")
            return _integer(left) * value + _integer(right)
    total, previous, pending = 0, 10000, None
    zero_gap = False
    for c in text:
        if c == "零":
            if pending is not None:
                raise ValueError("invalid zero")
            zero_gap = True
        elif c in DIGITS:
            if pending is not None:
                raise ValueError("two adjacent digits")
            pending = DIGITS.index(c)
        elif c in SMALL_UNITS:
            unit = SMALL_UNITS[c]
            if unit >= previous or (pending is None and not (unit == 10 and not total)):
                raise ValueError("invalid place value")
            total += (pending if pending is not None else 1) * unit
            previous, pending, zero_gap = unit, None, False
        else:
            raise ValueError("unknown numeral")
    if pending is not None and previous > 10 and not zero_gap:
        raise ValueError("ambiguous colloquial unit")
    return total + (pending or 0)


def _number(text: str) -> Fraction:
    if len(text) > 18:
        raise ValueError("spoken number too long")
    if text[0] in "负-":
        return -_number(text[1:])
    if text[0].isascii():
        return Fraction(text)
    whole, separator, decimal = text.replace("〇", "零").replace("两", "二").partition("点")
    value = Fraction(_integer(whole))
    if separator:
        value += Fraction(int("".join(str(DIGITS.index(c)) for c in decimal)), 10 ** len(decimal))
    return value


def _speak_integer(value: int) -> str:
    if value < 0:
        return "负" + _speak_integer(-value)
    if value < 10:
        return DIGITS[value]
    if value >= 10**12:
        return str(value)
    for unit, symbol in ((10**8, "亿"), (10000, "万"), (1000, "千"), (100, "百"), (10, "十")):
        if value >= unit:
            lead, rest = divmod(value, unit)
            head = ("" if unit == 10 and lead == 1 else _speak_integer(lead)) + symbol
            if not rest:
                return head
            tail = _speak_integer(rest)
            if 10 <= rest < 20 and unit > 10:
                tail = "一" + tail
            if rest < unit // 10:
                return head + "零" + tail
            return head + tail
    raise ValueError("unreachable numeral")


def _speak(value: Fraction) -> str:
    if value.denominator == 1:
        return _speak_integer(value.numerator)
    if value < 0:
        return "负" + _speak(-value)
    whole, remainder = divmod(value.numerator, value.denominator)
    decimal = []
    for _ in range(4):
        digit, remainder = divmod(remainder * 10, value.denominator)
        decimal.append(DIGITS[digit])
        if remainder == 0:
            return _speak_integer(whole) + "点" + "".join(decimal)
    return _speak_integer(value.denominator) + "分之" + _speak_integer(value.numerator)


def _quantity(value: Fraction, unit: str) -> str:
    return ("两" if value == 2 else _speak(value)) + unit


def _expression(text: str) -> str | None:
    match = EXPRESSION.search(text)
    if not match:
        return None
    prefix = text[:match.start()]
    # Consume a complete task clause. A suffix of a date, ID, quotation, or
    # unsupported expression must never be promoted to a calculator request.
    clause = re.split(r"[,，。!?！？;；：:]", prefix)[-1]
    if not re.fullmatch(r"(?:那|请|请问|那么|帮我|给我|再|先|直接|只|想知道|问一下|告诉我|计算|算一算|算算|算一下|算下|算|求|结果|一下|这个题|这道题)*", clause):
        return None
    if prefix and re.search(r"[%‰^()（）=×÷*/+\-]", prefix):
        return None
    expression = match["expression"]
    explicitly_math = re.search(r"算|计算|算术|求值|求和|求积|求差|等于|得多少", text)
    if prefix and not clause and not explicitly_math and not SWITCH.search(prefix):
        return None
    if not explicitly_math and re.fullmatch(r"(?:\d{4}[-/]\d{1,2}[-/]\d{1,2}|\d{1,2}/\d{1,2}/\d{4})", expression):
        return None
    first = re.match(rf"(?:负|-)?{NUMBER}", expression)
    current = _number(first[0])
    parts = list(re.finditer(rf"(?P<op>{OP})(?P<n>(?:负|-)?{NUMBER})", expression[first.end():]))
    if len(parts) > 8:
        return None
    terms = []
    for part in parts:
        op = OPERATORS[part["op"]]
        operand = _number(part["n"])
        if op == "*":
            current *= operand
        elif op == "/":
            if not operand:
                return "除数不能为零。"
            current /= operand
        else:
            terms.append(current)
            current = operand if op == "+" else -operand
    return "等于" + _speak(sum(terms, current)) + "。"


def _share(text: str) -> str | None:
    sentences = [s for s in re.split(r"[。！!?？]", text) if s]
    if not sentences:
        return None
    text = sentences[-1]
    if len(sentences) > 1 and not re.search(SHARE, text):
        text = sentences[-2] + "，" + text
    # Separate the requested share from the quantities in the premise.
    question = re.search(
        rf"(?:^|[，,]|分)(?P<target>每一?|一)个?(?P<recipient>[人份组队班])(?:能|可以)?"
        rf"(?:分|拿|得|领|摊)?到?(?:几|多少)(?P<unit>{AMOUNT_UNIT})?$", text)
    if not (question or PER_PERSON.search(text)) or not re.search(SHARE, text):
        return None
    if re.search(r"(?:不|别|禁止|取消)[^，,]{0,6}(?:分|摊)|[“”「」\"]|改写|润色|按比例|先留|剩下再", text):
        return None
    premise = text[:question.start("target")] if question else text
    groups = list(re.finditer(rf"({NUMBER})({GROUP_UNIT})", premise))
    amounts = list(re.finditer(rf"({NUMBER})({AMOUNT_UNIT})", premise))
    # A measure word such as 个 in 四个人 also matches the amount pattern.
    amounts = [a for a in amounts if not any(a.start() == g.start() for g in groups)]
    if len(amounts) != 1 or len(groups) != 1:
        return None
    # Decline mixed quantities and extra constraints ("先留两块", "再加两人").
    numbers = list(re.finditer(NUMBER, re.sub(r"一共|(?<=每)一", "", premise)))
    if len(numbers) != 2:
        return None
    count = _number(groups[0][1])
    value = _number(amounts[0][1])
    if count.denominator != 1 or count <= 0:
        return None
    label = "每人"
    for noun in ("组", "队", "班", "份"):
        if noun in groups[0][2]:
            label = "每" + noun
            break
    if question and ("每" + question["recipient"] != label or question["unit"] not in (None, amounts[0][2])):
        return None
    if any("每" + noun != label for noun in re.findall(r"每(?:一?个?)?([人份组队班])", text)):
        return None
    unit = amounts[0][2]
    quotient = value / count
    whole_items = unit in {
        "张", "本", "支", "只", "枚", "辆", "根", "件", "页", "瓶", "盒", "袋", "包",
    } or (unit not in {"元", "块钱", "小时", "分钟", "秒", "千克", "公斤", "克", "毫升", "升", "米", "厘米", "公里"}
          and re.search(r"还剩|余下|剩下|余几|余多少", text))
    if value.denominator == 1 and quotient.denominator != 1 and whole_items:
        whole, leftover = divmod(value.numerator, count.numerator)
        return f"{label}分到{_quantity(Fraction(whole), unit)}，还剩{_quantity(Fraction(leftover), unit)}。"
    return f"{label}分到{_quantity(quotient, unit)}。"


def _duration_seconds(match: re.Match) -> Fraction:
    n = match["n"]
    if match["half"] and match["tail"] or n == "半" and (match["half"] or match["tail"]):
        raise ValueError("ambiguous duration")
    value = Fraction(1, 2) if n == "半" else _number(n)
    if match["half"] or match["tail"]:
        value += Fraction(1, 2)
    return value * TIME_UNIT[match["unit"]]


def _weekly_total(text: str, history: Sequence[TurnMessage]) -> str | None:
    if not TOTAL.search(text) or not re.search(r"多久|多长|多少(?:分钟|小时|秒)|几(?:分钟|小时|秒)|总时长", text):
        return None
    requested_unit = re.search(r"(?:多少|几)个?(秒钟|秒|分钟|小时)", text)
    target = requested_unit[1] if requested_unit else None
    premise = text
    # Only accept a single clear premise. Do not add arbitrary past turns or
    # use model-authored timings as if they had been supplied by the user.
    if DURATION.search(text) is None and not SWITCH.search(text):
        # Limit borrowing from history to referential questions. A new named
        # activity must not inherit another activity's schedule by accident.
        query = re.split(r"[,，。;；]", text.rstrip("。!?！？"))[-1]
        if not re.fullmatch(
            rf"(?:那|这么算|算一下|帮我算下|算|请问|请|就|只|告诉我|前面|刚才|这样|按这个计划|那么|这(?:{NUMBER}|几)?天|这|我|们|的|每周|一周|每星期|每礼拜|练习|锻炼|运动|学习|读书|阅读|读|练|做|用|要|需要|时间|总时长|总时间|一共|总共|合计|总计|加起来|合起来|是|为|有|得|会|几|多少|分钟|小时|秒钟|秒|多久|多长|呢|呀|啊|[?？。!！])+",
            query,
        ):
            return None
        for msg in reversed(history[-6:]):
            if msg.role != "user":
                continue
            if SWITCH.search(msg.content):
                break
            if DURATION.search(msg.content):
                premise = msg.content
                break
            if not re.search(r"计划|安排|接着|继续|刚才|前面|再说|具体怎么", msg.content):
                break
    if re.search(r"或|可能|大约|有时|不一定|不确定|除外|除了|不练|不去|到星期|至星期|到周|至周|不到|至少|最多", premise):
        return None
    durations = list(DURATION.finditer(premise))
    if not durations:
        return None
    freq = FREQUENCY.search(premise)
    if freq and len(durations) == 1 and not WEEKDAY.search(premise):
        count = _number(freq[1])
        if count <= 0 or count.denominator != 1:
            return None
        seconds = count * _duration_seconds(durations[0])
    else:
        if freq:
            return None
        seconds = Fraction()
        seen_days: set[str] = set()
        cursor = 0
        for duration in durations:
            group = premise[cursor:duration.start()]
            days = [day.replace("天", "日") for day in WEEKDAY.findall(group)]
            if (not days or any(day in seen_days for day in days) or len(set(days)) != len(days)
                    or len(days) > 1 and not re.search(r"各|每次|每天|分别|都", group)):
                return None
            seen_days.update(days)
            seconds += len(days) * _duration_seconds(duration)
            cursor = duration.end()
        requested_days = re.search(rf"这({NUMBER})天", text)
        if (len(seen_days) < 2 or WEEKDAY.search(premise[cursor:])
                or requested_days and _number(requested_days[1]) != len(seen_days)):
            return None
    unit = target or durations[0]["unit"]
    return "一共" + _quantity(seconds / TIME_UNIT[unit], unit) + "。"


def exact_math_reply(history: Sequence[TurnMessage], text: str) -> str | None:
    """Return None when the message does not determine a single calculation."""
    if len(text) > 400:
        return None
    text = re.sub(r"\s+", "", unicodedata.normalize("NFKC", text))
    if not text or NEGATION.search(text) or META.search(text):
        return None
    try:
        return _expression(text) or _share(text) or _weekly_total(text, history)
    except (ValueError, ZeroDivisionError):
        return None
