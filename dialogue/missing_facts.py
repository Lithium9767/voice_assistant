"""Ask for an explicitly missing measurement before computing from it."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence
import unicodedata

from core.interfaces import TurnMessage

_NUMBER = r"(?:[0-9]+(?:\.[0-9]+)?|[零〇一二两三四五六七八九十百千万]+(?:点[零〇一二两三四五六七八九]+)?)"
_QUOTED = re.compile(r'“[^”]*”|「[^」]*」|『[^』]*』|《[^》]*》|"[^"]*"|`[^`]*`')
_TOPIC = re.compile(r"(?:^|[，。；,;])\s*(?:换个(?:话题|问题)|另一个(?:话题|问题|项目|活动|设备)|另外问|不说这个了|新一批)")
_VERBATIM = re.compile(r"逐字|原封不动|照(?:原话|原文)|(?:只|请|帮我|直接)(?:读出|朗读|念出|复读)|(?:复述|引用)(?:原文|原话)")
_HYPOTHETICAL = re.compile(r"(?<![不别])(?<!不用)(?<!不要)(?:先|请|就)?按.{0,28}(?:估算|试算|粗算|计算|算一下|来算|算算)|(?:假设|假定|不妨设|如果).{0,32}(?:估算|试算|粗算|计算|算一下|算算)|(?:先|请|帮我)(?:估算|估计|粗算)|(?:想|帮我)(?:粗略|大概)?估(?:一下|个数|一估)")
_DRAFT = re.compile(r"(?<![不别])(?<!不用)(?<!不要)(?:拟|起草|草拟|写|编|给(?:我)?)(?:出|份|段|个|条|一份|一段|一个|一条)?.{0,10}(?:草案|草稿|示例|虚构|占位)|(?:^|[，。,:：]|请|先|帮我)(?:假定|假设)(?:一个|一份|一条|一下)?")
_IMAGINED = re.compile(r"假设|假定|姑且|假如|如果|估计|推测|暂按|大概|约莫|可能(?:是|有|为)|理论(?:值|上)")
_MISSING = re.compile(
    r"未知|不明(?:确)?|不详|不清楚|不知道|不确定|无从得知|看不到|找不到|没找到|缺少|缺失|"
    r"没(?:有)?(?:去|做过|做)?(?:测(?:量|定)?|量|称(?:重)?|清点|登记|记下|汇总|统计|提供|标(?:注|明)?|写明|记录|查到|给出)|"
    r"未(?:曾|经)?(?:测(?:量|定)?|量|称(?:重)?|清点|登记|记录|汇总|统计|提供|标(?:注|明)?|给出)|"
    r"没有(?:总数|数据|测量值|读数|记录|电表数据)|(?:读数|记录|单位|数据)(?:丢了|缺失|被裁掉|看不清)"
)
_ASK_MISSING = re.compile(r"缺(?:少)?(?:的)?(?:什么|哪些|哪项|哪类|什么样的|哪种)|还需要(?:什么|哪些|哪项|哪类)|缺什么前提")
_ASK_NUMBER = re.compile(r"(?:多(?:少|长|重|久|大)|几(?:个|米|本|件|张|克|箱|升|天|次|秒|分)|(?:能不能|能否).{0,10}(?:算|换))")
_CONVERSION = re.compile(r"(?:换|转|折)算(?:为|成|到|至)|(?:换|转)成|单位(?:怎么|如何)换算")
_AVERAGE = re.compile(r"平均|每(?:个|件|本|张|页|份|人|台|箱|卷|袋|天|小时|分钟|秒|米|千米|公里|次|批|顿)|百公里")
_REMAINING = re.compile(r"(?:还|只|总共|最终|现在)?剩(?:余|下|下的)?|剩余(?:量|长度|重量|金额)")
_EXCLUSIVE = re.compile(r"(?:只|仅)(?:知道|清点了?|有(?:了)?|记录(?:了)?|记(?:了)?|登记(?:了)?|统计(?:了)?|掌握(?:了)?|量了|测了)(?P<fields>.+)")
_COUNT_FIELD = re.compile(r"数量|件数|本数|页数|张数|人数|份数|台数|卷数|袋数|箱数|次数|天数|公里数|里程|用时|时长|产量|印数")
_AVERAGE_UNIT = re.compile(r"每(?P<unit>千米|公里|小时|分钟|秒|米|天|个|件|本|张|页|份|人|台|箱|卷|袋|次|批|顿)")
_UNIT_FIELD = re.compile(r"单位|量纲|物理量|列头|表头|刻度旁的字|表示的是哪种")
_UNIT_TARGET = frozenset({"electricity", "money", "time", "length", "mass", "volume", "count"})
_FACT_UNKNOWN = re.compile(
    r"待定|未定|不确定|未知|不明|不详|没定|未(?:被|正式)?(?:定下|确认|通知|公布|公开|发布|敲定)|"
    r"没(?:有)?(?:定下|确认|通知|公布|公开|发布|敲定|收到|给出)|不知道|不清楚|还不知道|没有消息"
)
_FACT_QUESTION = re.compile(r"吗|么|呢|是否|是不是|有没有|能(?:不能|否)|什么|多少|哪个|哪些|哪项|哪类|哪儿|哪里|在哪|哪天|几点|何时|谁|有着落")
_BINARY_QUESTION = re.compile(r"(?:吗|呢|么)$|是否|是不是|有没有|能(?:不能|否)")
_FOLLOWUP_STATUS = re.compile(r"(?:已经|现在|到底|那)?(?:定下|确定|确认|通知|公布|发布|敲定|有消息|有着落)(?:了)?(?:吗|呢|么)")
_STRONG_FACT = re.compile(r"(?:刚(?:刚)?|已(?:经)?|现已|正式|最终)(?:被|正式)?(?:确认|通知|敲定|发布|公布|指定|落实)")
_OR_AMBIGUOUS = re.compile(r"(?:不清楚|不知道|不确定|没确认).{0,15}(?:是|用).{1,12}(?:还是|或是).{1,12}")
_UNIT_CONFIRM = re.compile(
    r"(?:原(?:始)?(?:读数|数值|数据)?(?:的)?单位|原读数(?:的单位)?|来源(?:的)?单位)\s*(?:已经|已)?(?:确认|确定|证实)?\s*(?:是|为|=)"
    r"|(?:已(?:经)?确认|实测(?:确认)?|确定这(?:个)?数)\s*(?:原读数)?(?:是|为|用)"
)
_NUMBER_UNIT = re.compile(
    rf"{_NUMBER}\s*(?:毫伏|微伏|伏特|伏|安培|毫安|千伏|分贝|毫米|厘米|千米|公里|米|毫升|升|"
    r"毫克|千克|公斤|克|美元|人民币|欧元|摄氏度|华氏度|千瓦时|瓦时|千帕|帕斯卡|赫兹|毫秒|秒|mv|kv|db|kpa|ml|kg)(?![a-z])"
)
_CLAUSES = re.compile(r"[，。；！？、；,;!?\n]+")


@dataclass(frozen=True)
class _Measure:
    name: str
    terms: str
    units: str
    total: str
    initial: str


@dataclass(frozen=True)
class _Field:
    label: str
    name: str
    question: str
    value: str


_MEASURES = (
    _Measure("electricity", r"耗电(?:量)?|用电(?:量)?|电能|电量|电表(?:读数|数据)?", r"千瓦时|千瓦小时|度电|瓦时|kwh|wh",
             "还需要这批的总耗电量，或能算出耗电量的起止电表读数。", "还需要扣除前的实际电量。"),
    _Measure("water", r"耗水(?:量)?|用水(?:量)?|水表(?:读数|数据)?", r"升水|立方米|吨水|升|毫升",
             "还需要这批的总用水量，或能算出用水量的起止水表读数。", "还需要使用前的实际水量。"),
    _Measure("fuel", r"油耗|(?:用|耗)油(?:量)?|燃料(?:消耗|用量)?|耗气(?:量)?", r"升油|升|毫升|立方米",
             "还需要同一统计范围内实际消耗的总量。", "还需要使用前的实际燃料存量。"),
    _Measure("money", r"(?:总)?费用|(?:总)?成本|花费|开支|耗资|(?:总)?金额|电费|水费|预算|余额|多少钱", r"元|块钱|角钱|分币|美元|欧元|英镑",
             "还需要这批的实际总费用。", "还需要扣除前实际有多少钱。"),
    _Measure("time", r"耗时|用时|工时|时长|持续时间|工作时间|行驶时间|实测用时", r"小时|分钟|秒钟|毫秒|小时钟|天|秒|分",
             "还需要这段过程的实际总用时。", "还需要扣除前的实际总时长。"),
    _Measure("length", r"长度|长短|距离|路程|总长|行驶里程|实测里程|多长", r"千米|公里|公尺|厘米|毫米|分米|英尺|英寸|米",
             "还需要这批的实际总长度。", "还需要剪除或使用前的实际总长度，也可以提供各段的实测长度。"),
    _Measure("mass", r"重量|质量|总重|净重|毛重|称重|多重", r"千克|公斤|毫克|市斤|斤|两|吨|克",
             "还需要这批的实际总重量。", "还需要取走前的实际总重量。"),
    _Measure("volume", r"体积|容量|容积|液量|(?:总)?水量|(?:总)?油量", r"毫升|微升|公升|立方米|立方厘米|升",
             "还需要这批的实际总体积。", "还需要取用前实际有多少液体。"),
    _Measure("material", r"耗材|用料|材料(?:用量|消耗)|纸张消耗", r"张纸|千克|公斤|克|米|升|件",
             "还需要这批实际消耗的材料总量。", "还需要领用前的实际材料存量。"),
    _Measure("count", r"件数|总数量|总数|原数量|库存(?:量|数量)?|实际数量", r"个|件|份|张|册|本|袋|箱|套|条|枚",
             "还需要这批的实际总数量。", "还需要取走之前的实际总数量，也可以提供每组的实点数量。"),
)
_FIELDS = (
    _Field("时间", r"时间|日期|排期|时刻|日程|开幕日", r"哪天|什么时候|何时|几点|几号",
           rf"周[一二三四五六日天末]|星期[一二三四五六日天]|{_NUMBER}(?:月|日|号|点|时)|[0-9]{{1,2}}:[0-9]{{2}}|明天|后天"),
    _Field("地点", r"地址|地点|场地|场馆|会合点|集合点|房间|办公室|会议室|教室", r"在哪(?:里|儿)?|哪里|哪个(?:地方|位置|门|馆|房间|教室)|哪一层",
           r"[\w\u3400-\u9fff]{1,22}(?:楼|馆|会议室|展厅|广场|大厦|门|教室|室|号|路|街|层)|[a-z][0-9]+"),
    _Field("负责人", r"负责人|联系人|联络人|值班人|对接人|经办人|责任人", r"谁(?:来)?负责|由谁|派给谁|找谁|哪位(?:老师|同学|同事)",
           r"(?:由[\w\u3400-\u9fff]{1,12}负责|(?:是|为|任命|指定)[\w\u3400-\u9fff]{1,12})"),
    _Field("费用", r"费用|价格|收费|票价|报价|成本|预算|金额", r"多少钱|收费多少|怎么收费",
           rf"{_NUMBER}\s*(?:元|块(?:钱)?|美元|欧元|英镑)|免费|不收费"),
)


def _plain(text: str) -> str:
    return _QUOTED.sub(" ", unicodedata.normalize("NFKC", text).casefold())


def _clauses(text: str) -> list[str]:
    return [part.strip() for part in _CLAUSES.split(text) if part.strip()]


def _human_evidence(history: Sequence[TurnMessage], newest: str) -> list[str]:
    evidence: list[str] = []
    for text in [*(_plain(item.content) for item in history[-10:] if item.role == "user"), newest]:
        if _TOPIC.search(text):
            evidence.clear()
        evidence.extend(_clauses(text))
    return evidence


def _measure_names(text: str) -> list[_Measure]:
    hits = [(measure, match.start(), match.end()) for measure in _MEASURES for match in re.finditer(measure.terms, text)]
    # For example, "水量" inside "用水量" is not a separate volume premise.
    return list(dict.fromkeys(measure for measure, start, end in hits if not any(
        first <= start and last >= end and last - first > end - start for _, first, last in hits
    )))


def _selected_measure(task: str, *, by_unit: bool) -> _Measure | None:
    named = _measure_names(task)
    if len(named) > 1:
        return None
    if named or not by_unit:
        return named[0] if named else None
    matching = [measure for measure in _MEASURES if measure.name in _UNIT_TARGET and re.search(
        rf"剩(?:余|下)?(?:多少|几)(?:{measure.units})(?:吗|呢|呀|啊|\s|$)", task
    )]
    return matching[0] if len(matching) == 1 else None


def _known_measure(part: str, measure: _Measure, *, stock: bool) -> bool:
    if _MISSING.search(part) or _IMAGINED.search(part) or _ASK_NUMBER.search(part):
        return False
    if stock and re.search(r"剪掉|扣掉|扣除|取走|取用|减去|拿掉|花掉|领走|用去|用掉|舀走|舀出|倒出|倒掉|移走|抽走|已经(?:剪|发|用|借|搬|拿|舀|倒)|还剩|剩余|每段", part):
        return False
    if not re.search(rf"{_NUMBER}\s*(?:{measure.units})(?![a-z])", part):
        if measure.name != "electricity" or not re.search(measure.terms, part) or not re.search(rf"{_NUMBER}\s*度", part):
            return False
    if measure.name in ("water", "fuel", "material") and not re.search(measure.terms, part):
        # A bare unit can refer to another material with the same dimension.
        return False
    return True


def _misses_measure(part: str, measure: _Measure, *, stock: bool) -> bool:
    if not _MISSING.search(part):
        return False
    named = _measure_names(part)
    if measure in named:
        # More than one named quantity in one clause is not a unique anchor.
        return len(named) == 1
    if stock and measure.name == "mass":
        return bool(re.search(r"(?:还|仍|一直)?(?:没(?:有)?|未)(?:挨个|逐个)?称(?:一称|过|过重)?", part))
    return False


def _only_other_records(part: str, measure: _Measure) -> bool:
    match = _EXCLUSIVE.search(part)
    if not match:
        return False
    fields = match["fields"]
    return bool(_COUNT_FIELD.search(fields) and not re.search(measure.terms, fields)
                and not re.search(rf"{_NUMBER}\s*(?:{measure.units})", fields)
                and not re.search(r"之前那|上一批|别的|旧项目|往年", part))


def _source_unit_missing(evidence: Sequence[str], newest: str) -> bool:
    present: bool | None = None
    current = set(_clauses(newest))
    for part in evidence:
        if _IMAGINED.search(part) or re.search(r"不知道怎么换算|不知道如何换算|不会换算", part):
            continue
        if _OR_AMBIGUOUS.search(part) or (_UNIT_FIELD.search(part) and _MISSING.search(part)):
            present = False
        elif _UNIT_CONFIRM.search(part):
            present = True
        elif not _MISSING.search(part):
            conversion = _CONVERSION.search(part)
            source = part[:conversion.start()] if conversion else part
            if _NUMBER_UNIT.search(source) and (part in current or re.search(r"读数|原值|实测|测得|这次记录", source)):
                present = True
    return present is False


def _fact_reply(evidence: Sequence[str], newest: str) -> str | None:
    if _DRAFT.search(newest) or not _FACT_QUESTION.search(newest):
        return None
    requests = _clauses(newest)
    selected = [field for field in _FIELDS if any(
        re.search(field.question, part) or (re.search(field.name, part) and _FACT_QUESTION.search(part))
        for part in requests if not _FACT_UNKNOWN.search(part) or _BINARY_QUESTION.search(part)
    )]
    if not selected and any(_FOLLOWUP_STATUS.fullmatch(part) for part in requests):
        named = [field for field in _FIELDS if re.search(field.name, newest)]
        selected = named if len(named) == 1 else []
    if not selected:
        return None
    missing = []
    for field in selected:
        known: bool | None = None
        for part in evidence:
            if _IMAGINED.search(part):
                continue
            named = bool(re.search(field.name, part))
            is_question = _FACT_QUESTION.search(part)
            if (named or re.search(field.question, part)) and _FACT_UNKNOWN.search(part) and not _BINARY_QUESTION.search(part):
                known = False
            elif not is_question and not _FACT_UNKNOWN.search(part) and (
                (named and (_STRONG_FACT.search(part) or re.search(field.value, part)))
                or (_STRONG_FACT.search(part) and re.search(field.value, part))
            ):
                known = True
        if known is False:
            missing.append(field.label)
    if not missing:
        return None
    labels = "和".join(missing)
    return f"目前还没有已确认的{labels}信息。"


def _measure_state(evidence: Sequence[str], measure: _Measure, *, stock: bool, exclusive: bool) -> bool | None:
    known: bool | None = None
    for part in evidence:
        if _IMAGINED.search(part) and not _MISSING.search(part):
            continue
        if _misses_measure(part, measure, stock=stock):
            known = False
        elif _known_measure(part, measure, stock=stock):
            known = True
        elif exclusive and _only_other_records(part, measure):
            known = False
    return known


def _missing_denominator(evidence: Sequence[str], task: str, measure: _Measure) -> str:
    match = _AVERAGE_UNIT.search(task)
    if not match:
        return ""
    unit = match["unit"]
    if unit in ("千米", "公里", "米", "小时", "分钟", "秒", "天"):
        family = "length" if unit in ("千米", "公里", "米") else "time"
        if family == measure.name:
            return ""
        axis = next(item for item in _MEASURES if item.name == family)
        return axis.total if _measure_state(evidence, axis, stock=False, exclusive=False) is False else ""

    known: bool | None = None
    labels = rf"{re.escape(unit)}数|总数量|实际数量|已完成的数量"
    for part in evidence:
        if re.search(labels, part) and _MISSING.search(part):
            known = False
        elif not (_IMAGINED.search(part) or _MISSING.search(part) or _ASK_NUMBER.search(part)) and re.search(
            rf"{_NUMBER}\s*{re.escape(unit)}", part
        ):
            known = True
    return f"还需要这批实际有多少{unit}。" if known is False else ""


def missing_fact_reply(history: Sequence[TurnMessage], text: str) -> str | None:
    """Return a short clarification when human evidence explicitly leaves a calculation underdetermined."""
    newest = _plain(text).strip()
    if not newest or _VERBATIM.search(newest) or _DRAFT.search(newest) or _HYPOTHETICAL.search(newest):
        return None
    evidence = _human_evidence(history, newest)
    if not (_ASK_MISSING.search(newest) or _ASK_NUMBER.search(newest)):
        return _fact_reply(evidence, newest)

    if _CONVERSION.search(newest):
        return "还需要确认原读数表示的物理量，以及它使用的计量单位。" if _source_unit_missing(evidence, newest) else None

    tasks = [(part, bool(_REMAINING.search(part))) for part in _clauses(newest)
             if (_REMAINING.search(part) or _AVERAGE.search(part))
             and (_ASK_NUMBER.search(part) or _ASK_MISSING.search(part)
                  or (_ASK_MISSING.search(newest) and not _MISSING.search(part)))]
    if not tasks:
        return _fact_reply(evidence, newest)
    if len(tasks) != 1:
        return None
    task, stock = tasks[0]
    if not stock and re.search(r"平均(?:行驶|行走|运行)?速度|平均时速", task):
        names = {"length": "实际行程距离", "time": "实际总用时"}
        missing = [names[measure.name] for measure in _MEASURES if measure.name in names
                   and _measure_state(evidence, measure, stock=False, exclusive=False) is False]
        return f"还需要{'和'.join(missing)}。" if missing else None
    measure = _selected_measure(task, by_unit=stock)
    if measure is None:
        return None

    known = _measure_state(evidence, measure, stock=stock, exclusive=not stock and bool(_ASK_MISSING.search(newest)))
    if stock:
        return measure.initial if known is False else None
    numerator = measure.total if known is False else ""
    return numerator + _missing_denominator(evidence, task, measure) or None
