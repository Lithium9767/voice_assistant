"""Evaluate explicitly joined measurements or summed groups with consistent units."""

import re
from fractions import Fraction

from .spoken_math import NUMBER, _number, _quantity

# The base units keep the calculation exact through any requested unit conversion.
SCALES = {unit: (dimension, Fraction(scale)) for dimension, units in (
    ("length", {"毫米": ".001", "厘米": ".01", "分米": ".1", "米": 1, "公里": 1000, "千米": 1000}),
    ("mass", {"毫克": ".001", "克": 1, "千克": 1000, "公斤": 1000}),
    ("volume", {"毫升": 1, "升": 1000}),
    ("time", {"秒": 1, "分钟": 60, "小时": 3600}),
) for unit, scale in units.items()}
UNIT = "|".join(sorted(SCALES, key=len, reverse=True))
MEASURE = re.compile(rf"({NUMBER})({UNIT})")
JOIN = re.compile(r"(?:[,，、]?)(?:和|与|加上|再加上|再加|加|并上|以及|接上|拼上|接着加上|另加)")
REMOVE = re.compile(r"(?:相接|相连|接在一起|拼在一起|合并|合起来|拼接|混合)?[,，]?(?:随后|然后|接着|再|又|其中)?(?:剪去|剪掉|剪下|减去|减掉|取走|用掉|用去|去掉|扣除|倒掉|倒出)(?:了)?")
JOIN_RESULT = r"(?:相接|相连|合并|拼接|合在一起|(?:端对端)?接(?:在一|起)来|接在一起)"
QUESTION = re.compile(rf"[,，。;；]?(?:{JOIN_RESULT})?[,，]?(?:一共|合计|总计|总共|总长(?:度)?|完整长度|合起来|剩下|还剩|共|还剩下)(?:长|重|是|有|为)?(?:多少|几)({UNIT})[呢吗呀啊?？。!！]*$")
COUNT_UNIT = "枚|张|个|颗|只|片|件|块|支|根|条|副|瓶|本|份|套|粒"
GROUP = re.compile(rf"({NUMBER})(?:个)?([大小长短新旧]{{0,2}})([盘箱筐盒袋包篮桶组排摞捆])(?:里|中)?(?:各有|各装|各放|各含|分别装有)({NUMBER})({COUNT_UNIT})([\u4e00-\u9fff]{{0,8}})")
GROUP_QUERY = re.compile(rf"(?:一共|总计|合计|总共|加起来|合起来)(?:是|有)?(?:多少|几)({COUNT_UNIT})([\u4e00-\u9fff]{{0,8}}?)[呢呀啊?？。!！]*$")
SINGLE_GROUP = re.compile(
    rf"每(?:个)?(?P<box>[层盒盘箱袋组排筐篮桶])(?:各|有|装有|装|放|放了)*"
    rf"(?P<each>{NUMBER})(?P<unit>{COUNT_UNIT})[,，](?:一共|共)?(?P<count>{NUMBER})(?:个)?(?P=box)"
    r"(?:都)?(?:一样|相同|相等|同样多)?$"
)
INTRO = re.compile(r"(?:请问|请|帮我|直接|先|来|再|算一下|算算|计算|算|总长度|长度|总量|质量|重量|体积|时长|这个题|一下|[：:,， ])*$")


def _start_ok(prefix: str) -> bool:
    # A standalone instruction may precede the quantities, but discount vague
    # estimates, excluded groups, added constraints and labelled alternatives.
    if re.search(r"不算|不计|排除|除了|可能|最多|至少|任选|或者|其中只有|比较|单算|只算|只问", prefix):
        return False
    if not prefix or INTRO.fullmatch(prefix):
        return True
    parts = re.split(r"[。!！,，:：;；]", prefix)
    return not re.search(NUMBER, prefix) and not parts[-1] and len(prefix) <= 32


def _measurement_total(text: str) -> str | None:
    question = QUESTION.search(text)
    if not question:
        return None
    data = text[:question.start()]
    amounts = list(MEASURE.finditer(data))
    if not 2 <= len(amounts) <= 7:
        return None
    prefix = data[:amounts[0].start()]
    if not _start_ok(prefix):
        descriptor = re.search(rf"(?:^|[，,：:。])({NUMBER})(?:段|份|缸|瓶|包|块|根|条)[\u4e00-\u9fff]{{0,8}}?(?:分别)?(?:长|重|装有|含有)$", prefix)
        if not descriptor or not _start_ok(prefix[:descriptor.start()].rstrip("，,：:。") + "，") or _number(descriptor[1]) != len(amounts):
            return None
    # The entire expression must be explained, including all words between
    # quantities. Bare commas do not determine a mathematical operation.
    if data[amounts[-1].end():] not in ("", "相接", "相连", "合并", "接在一起", "拼在一起"):
        return None
    dimension, target_scale = SCALES[question[1]]
    value = Fraction()
    previous = None
    for amount in amounts:
        kind, scale = SCALES[amount[2]]
        if kind != dimension:
            return None
        delta = _number(amount[1]) * scale
        if previous is not None:
            link = data[previous.end():amount.start()]
            if REMOVE.fullmatch(link):
                delta = -delta
            elif not JOIN.fullmatch(link):
                return None
        value += delta
        previous = amount
    if value < 0:
        return None
    return "结果是" + _quantity(value / target_scale, question[1]) + "。"


def _group_total(text: str) -> str | None:
    query = GROUP_QUERY.search(text)
    if not query:
        return None
    premise = text[:query.start()].rstrip(",，。;；")
    per = SINGLE_GROUP.search(premise)
    if per and per["unit"] == query[1] and _start_ok(premise[:per.start()]):
        count, each = _number(per["count"]), _number(per["each"])
        if count.denominator == each.denominator == 1:
            return "一共" + _quantity(count * each, per["unit"]) + query[2] + "。"
    parts = [s for s in re.split(r"[,，、;；。]", premise) if s]
    while parts and not re.search(NUMBER, parts[0]) and _start_ok(parts[0] + "，"):
        parts.pop(0)
    if not 2 <= len(parts) <= 6:
        return None
    groups = [GROUP.fullmatch(p) for p in parts]
    if not all(groups):
        return None
    containers = {g[3] for g in groups}
    object_names = {g[6] for g in groups}
    if len(containers) != 1 or len(object_names) != 1:
        return None
    object_name = object_names.pop()
    if object_name and query[2] and object_name != query[2]:
        return None
    total = Fraction()
    for g in groups:
        count, each = _number(g[1]), _number(g[4])
        if g[5] != query[1] or count.denominator != 1 or each.denominator != 1:
            return None
        total += count * each
    return "一共" + _quantity(total, query[1]) + (query[2] or object_name) + "。"


def measure_total(text: str) -> str | None:
    """Called on normalized current text after the shared arithmetic intent checks."""
    return _measurement_total(text) or _group_total(text)
