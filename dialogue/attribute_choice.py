"""Resolve a unique named candidate from properties explicitly reported by the user."""

from __future__ import annotations

from dataclasses import dataclass
import re
from typing import Sequence

from core.interfaces import TurnMessage
from .measure_totals import SCALES, UNIT
from .spoken_math import NUMBER, _number

_PUNCT = str.maketrans("，；：、／（）＝", ",;:、/()=")
_NAME = r"[\w\u3400-\u9fff·-]{1,12}"
_VALUE = re.compile(r"[\w\u3400-\u9fff·-]{1,20}")
_ROW = re.compile(rf"(?P<name>{_NAME}?)\s*(?P<labels>(?:的)?(?:全部标签|标签清单|标签))?\s*(?:是|为|[:(])\s*(?P<values>.+)")
_KEYED = re.compile(rf"(?P<key>{_NAME})\s*(?:=|:|为)\s*(?P<value>{_NAME})")
_HEADER = re.compile(r"^[^,:;。\n]{0,30}(?:如下|分别是|有这些|有(?:两|二|三|四|五|六|\d+)(?:种|款|个|项|套|份)|候选(?:项|名单)?|备选(?:项|名单)?|选项|清单|列表|(?:两|二|三|四|五|六|七|八|九|十|\d+)(?:种|款|个|项|份|张|套|块|本|台|件|只)[\w]{1,9})\s*:\s*")
_UNCERTAIN = re.compile(r"也许|可能|也可能|不一定|好像|据说|不知道|不确定|没说|不清楚|猜|如果|假如|或者|还是不是|是否|也有可能|等等|例如|比如|其他还有|至少|至多")
_UNSUPPORTED = re.compile(r"换个话题|另一个问题|先不说|引用|原话|原文|复述|解释|为什么|比较|相比|最[好差大小轻重快慢便贵]|[更较][大小好轻重快慢贵]|多少|[<>≤≥]|以上|以下|不超过|不少于|之[前后]|第[一二三四五\d]|[“”「」『』\"？?].*[:：]")
_INTENT = re.compile(r"先(?:说|问)|现在要|选|挑|哪|我(?:原来|之前|刚才|现在)?要|想要|需要|要求|想找|只要|改[用选成为要]|换[用成要为]|还[要得]|也要|得是|必须|不要|排除|避开")
_META = re.compile(r"(?:(?:这|两|两个|这些|所有|上述|全部|各项|这两个|这几项|各个|三个|三项|两项)?(?:条件|要求)(?:都|同时|全部)?(?:满足|符合)|(?:同时|都|全部)?(?:满足|符合)(?:这|两个|所有|上述|两项|这些)?(?:条件|要求)?)?(?:的)?(?:是|有)?哪(?:一)?(?:个|块|款|项|套|份|种|张|本|件|台|只|段|把|副|间|架|瓶|组|支|辆|双|条|座|家|位)(?P<noun>[\w]{0,8})")
_ONLY_NAME = re.compile(r"(?:(?:只(?:需要|要|用)?|直接|请|就|帮我)\s*)*(?:告诉我|报出|说出|回答|读出|说|报)(?:它的|候选(?:项)?的?|选项的?)?(?:名(?:字|称)|结果)(?:即可|就行|吧)?")
_SIMPLE_META = re.compile(r"(?:请|帮我)?(?:选|挑|指)(?:出|一下)(?:来|吧)?|其(?:余|他)(?:的|条件|要求)?(?:都)?(?:保持)?(?:不变|照旧)|(?:现在|临时)?(?:改|换)(?:了)?(?:主意|计划)|现在|好的?")
_PREFIX = re.compile(r"^(?:(?:我(?:现在|原来|之前|刚才)?|请|帮我|现在|原来|先|还是|那就|只|临时)\s*)*(?:筛选|选择|挑选|改成|改为|改要|换成|换为|改用|改选|想要|想找|需要|要求|必须(?:是|要)?|得是|要|选|挑|找)?")
_END_NOUN = re.compile(r"(?:的)?(?:那|这)(?:一)?(?:款|个|块|项|套|份|种|张|本|件|台|只|段|把|副|间|架|瓶|组|支|辆|双|条|座|家|位)(?P<noun>[\w]{0,7})$")
_JOIN = re.compile(r"(?:并且|而且|但是|但|却|而|、|还得|还要|也要|也得|又要|并要|同时还要|同时要|同时|并且要|加上|以及|且|和|且要|又)")
_NEG_WANT = re.compile(r"^(?:不能选|不能是|别选|不想要|不要|不选|排除|避开)")
_NEG_ATTR = re.compile(r"^(?:不(?!(?:同|锈|倒|织))|没(?:有)?|无)(.+)$")
_POS_ATTR = re.compile(r"^(?:有)(.+)$")
_KEEP = re.compile(r"其(?:余|他)(?:的|条件|要求)?(?:都)?(?:保持)?(?:不变|照旧)")
_CHANGE = re.compile(r"(?:改|换)(?:成|为|要|用|选)")
_ADDITIVE = re.compile(r"^(?:那)?(?:再加(?:上)?|加上|还要|还得|也要|同时还要|另外还要)")
_DATA_UNSAFE = re.compile(r"[?？“”「」『』\"<>]|不是说|不是指|我想|我需要|我原来|选哪个|只说|比较")


@dataclass(frozen=True)
class _Field:
    key: str
    value: str


@dataclass(frozen=True)
class _Candidate:
    name: str
    fields: tuple[_Field, ...]
    closed_labels: bool = False
    natural: bool = False


@dataclass(frozen=True)
class _Term:
    key: str
    value: str
    negative: bool


def _catalog(text: str) -> list[_Candidate] | None:
    if len(text) > 1400:
        return None
    text = _HEADER.sub("", text.strip().rstrip("。.; "), count=1)
    if _UNCERTAIN.search(text) or _DATA_UNSAFE.search(text):
        return None
    # Separate records only at a boundary followed by another named declaration.
    # A comma inside an attribute list stays with that record.
    delimiter = r"[;。\n]" if re.search(r"[;。\n]", text) else ","
    entries = re.split(delimiter + rf"\s*(?={_NAME}\s*(?:是|为|[:(]))", text)
    if not 2 <= len(entries) <= 12:
        return None
    rows = []
    for entry in entries:
        match = _ROW.fullmatch(entry.strip())
        if not match:
            return None
        name, description = match["name"], match["values"]
        if any(word in name for word in ("我想", "我原来", "我要", "请选", "选项有")):
            return None
        description = description.removesuffix(")")
        fields = []
        for atom in re.split(r"[,、/|;]|并且|而且|且", description):
            atom = atom.strip().removesuffix("的")
            keyed = _KEYED.fullmatch(atom)
            if keyed:
                fields.append(_Field(keyed["key"], keyed["value"]))
            elif _VALUE.fullmatch(atom):
                fields.append(_Field("", atom))
            else:
                return None
        if len(fields) > 8:
            return None
        keys = [f.key for f in fields if f.key]
        if len(keys) != len(set(keys)):
            return None
        rows.append(_Candidate(name, tuple(fields), bool(match["labels"])))
    return rows if len({row.name for row in rows}) == len(rows) else None


# A bare roster ("name + predicate") has no separator between the name and
# its properties. Require a grammatical predicate start and at least two rows.
_ADJECTIVES = ("干燥", "潮湿", "透明", "透光", "防水", "便携", "耐热", "耐寒", "防滑", "轻便", "柔软",
               "坚硬", "薄", "厚", "慢", "快", "轻", "重")
_PREDICATE = "|".join(sorted((*_ADJECTIVES, "当晚", "今天", "今日", "明天", "明日", "昨晚", "当日", "当天", "可以", "不能", "不可", "不",
                              "无", "有", "只有", "只", "能", "可", "支持", "提供", "配有",
                              "两项", "两样", "两种", "出场", "参加"), key=len, reverse=True))
_BARE = re.compile(rf"(.{{1,30}}?)({_PREDICATE})(.+)?$")
_MODALS = r"能够|可以|可|能|支持|提供|配有|带有|带|有|做|允许|准许"
_NEG_MODAL = r"禁止|不允许|不支持|不提供|不许|不能|不可|没法|无法|不准|没有|无|没|不"
_ALIASES = {
    "摸": "触摸", "触碰": "触摸", "触摸": "触摸",
    "借": "借用", "外借": "借用", "借到": "借用", "借得到": "借用", "借用": "借用",
    "折": "折叠", "折叠": "折叠", "折起来": "折叠",
    "看见里面": "透光", "看到里面": "透光", "看得见里面": "透光", "透": "透光",
    "上锁": "锁闭", "锁上": "锁闭", "锁住": "锁闭", "加锁": "锁闭",
    "便携": "携带", "携带": "携带", "提": "提起", "提起": "提起",
}
_INVERSE = {"潮湿": "干燥", "厚": "薄", "快": "慢", "重": "轻", "坚硬": "柔软"}
_WHEN = re.compile(r"^(今天|今日|当晚|明天|明日|昨晚|当日|当天)(?:也)?")
_BOTH = re.compile(r"(?:这|那)?两(?:项|样|种|个)(?:都|全)(不(?:做|具备|支持)?|没(?:有)?|没有|有|做|支持|具备)")
_SCOPE = re.compile(r"(?:同时|并且|而且|但是|可是|且|但|却|又|而|、|,|和|与)(?:也)?")
_TARGET_QUERY = re.compile(r"(?:按.{0,7}(?:条件|都成立))?(?:有)?哪(?:些|[个项份])(?:符合|合适)?|"
                           r"(?:符合|满足)(?:的)?(?:选项|组|款|项|候选)?(?:都|全部)?(?:报|说|列)(?:出来|出)?|"
                           r"有多(?:项|个|款|份)就(?:都|全部)(?:报|说|列)(?:出|出来)?|"
                           r"(?:两|这两|三)(?:条|项|点)(?:条件)?都要|结论呢|选哪个")
_REPORT_STATUS = re.compile(r"(?:请|并|并请)?(?:分别(?:说|报|列)(?:出)?|区分)(?:已)?(?:确认|确定)(?:的|项)?"
                            r"(?:和|与)(?:待核实|待确认|待查)(?:的|项)?")
_UNKNOWN_VALUE = re.compile(r"(?:未知|待查|待核实|待确认|未(?:知|测|填|核实|核对|确认|记录|登记|提供|注明))")

def _sense(text: str) -> tuple[str, bool]:
    """Normalize only full predicates, preserving sign and stated time restrictions."""
    text = text.strip().removesuffix("的")
    clock = _WHEN.match(text)
    period = ""
    if clock:
        period = {"今日":"今天", "明日":"明天", "当日":"当天"}.get(clock[1], clock[1]) + "/"
        text = text[clock.end():]
    text = re.sub(r"^(?:也|还|既|同样)", "", text)
    neg = re.match(_NEG_MODAL, text)
    if neg and text.startswith(("不锈", "不倒", "不织", "不同")):
        neg = None
    if neg:
        text = text[neg.end():]
    if not neg or text.startswith(("能", "可", "支持")):
        text = re.sub(rf"^(?:{_MODALS})", "", text)
    text = re.sub(r"^(薄|厚|轻|重)款$", r"\1", text)
    if text in _INVERSE:
        return period + _INVERSE[text], not bool(neg)
    return period + _ALIASES.get(text, text), bool(neg)

def _natural_catalog(text: str) -> list[_Candidate] | None:
    text = _HEADER.sub("", text.strip().rstrip("。.; "), count=1)
    if len(text)>1000 or _UNCERTAIN.search(text) or _DATA_UNSAFE.search(text):
        return None
    entries = re.split(r"[,;。\n]\s*", text)
    if not 2 <= len(entries) <= 12:
        return None
    records, pairs = [], set()
    for entry in entries:
        m = _BARE.fullmatch(entry.strip())
        if not m:
            return None
        owners = re.split("[与和、]", m[1])
        if any(not re.fullmatch(_NAME, n) or re.search(r"^(我|你|他|它|这|那|先|如果|只有)|[的:是为]", n) for n in owners):
            return None
        desc = entry.strip()[len(m[1]):]
        # Record explicit pairs for later "两项都..." only when a coordinate
        # phrase actually declares both labels together in the same clause.
        pair = re.search(r"(?:有|支持|提供|做)([^和与且但却又、]{1,8})[和与]([^和与且但却又、]{1,8})$", desc)
        if pair:
            pairs.add(tuple(sorted(pair.groups())))
        records.append((owners, desc))
    names = [n for owners, _ in records for n in owners]
    if len(names) != len(set(names)) or len(names)>12:
        return None
    shared = next(iter(pairs)) if len(pairs)==1 else ()
    rows = []
    for owners, desc in records:
        values = []
        desc = re.sub(r"(只(?:能)?展示)(?=不可|不能|不许)", r"\1但", desc)
        for piece in _SCOPE.split(desc):
            if not piece:
                return None
            both = _BOTH.fullmatch(piece)
            if both:
                if not shared:
                    return None
                negative = both[1].startswith(("不", "没"))
                values.extend(("无" if negative else "有")+x for x in shared)
            elif piece.startswith(("只有", "只做", "只支持", "仅有")):
                core = re.sub(r"^(?:只有|只做|只支持|仅有)", "", piece)
                values.append(core)
                if core in shared:
                    values.extend("无"+x for x in shared if x!=core)
            elif _VALUE.fullmatch(piece):
                values.append(piece)
            else:
                return None
        fields = tuple(_Field("", value) for value in values)
        rows.extend(_Candidate(name, fields, natural=True) for name in owners)
    return rows


def _correct_catalog(rows: list[_Candidate], text: str) -> list[_Candidate] | None:
    """Replace one existing field when its owner, field name and new value are explicit."""
    if len(text) > 120 or _UNCERTAIN.search(text):
        return None
    text = re.sub(r"^(?:更正(?:一下)?|纠正(?:一下)?|刚才说错了|我说错了)\s*[:,]?\s*", "", text)
    match = re.fullmatch(rf"({_NAME})的({_NAME}?)(?:改成|改为|改作|应为|应该是)({_NAME})[。.]?", text)
    if not match:
        return None
    name, key, value = match.groups()
    for index, row in enumerate(rows):
        if row.name == name and any(field.key == key for field in row.fields):
            fields = tuple(_Field(key, value) if field.key == key else field for field in row.fields)
            return [*rows[:index], _Candidate(name, fields, row.closed_labels, row.natural), *rows[index + 1:]]
    return None


def _term(atom: str, heading: str) -> _Term | None:
    atom = re.sub(r"^(?:先[问说]|换成找|改为找|得换(?:成)?|路上还是必须|新要求是)", "", atom.strip())
    atom = _PREFIX.sub("", atom)
    atom = atom.removeprefix("既")
    atom = re.sub(r"^(?:既)?(?:同时)?(?:满足|符合)", "", atom)
    neg = _NEG_WANT.match(atom)
    if neg:
        atom = atom[neg.end():]
    ending = _END_NOUN.search(atom)
    if ending:
        if not _known_noun(ending["noun"], heading):
            return None
        atom = atom[:ending.start()]
    if "的" in atom and not atom.endswith("的"):
        feature, _, noun = atom.rpartition("的")
        if noun and noun in heading:
            atom = feature
    atom = atom.removesuffix("的").strip()
    keyed = _KEYED.fullmatch(atom)
    key, value = (keyed["key"], keyed["value"]) if keyed else ("", atom)
    if not _VALUE.fullmatch(value) or _UNCERTAIN.search(value):
        return None
    return _Term(key, value, bool(neg))


def _known_noun(noun: str, heading: str) -> bool:
    return not noun or noun in heading or noun in ("物品", "选项", "对象", "候选项", "方案", "合适", "符合", "符合要求", "满足要求")


def _conditions(text: str, rows: list[_Candidate], heading: str) -> list[_Term] | None:
    if len(text) > 280 or not _INTENT.search(text) or _UNSUPPORTED.search(text) or _UNCERTAIN.search(text):
        return None
    keys = {f.key for row in rows for f in row.fields if f.key}
    terms = []
    for clause in re.split(r"[,;。!?？！\n]", text):
        clause = clause.strip()
        meta = _META.fullmatch(clause)
        if _TARGET_QUERY.fullmatch(clause) or _REPORT_STATUS.fullmatch(clause):
            continue
        if not clause or any(p.fullmatch(clause) for p in (_ONLY_NAME, _SIMPLE_META)) or clause in ("只要名字", "只要名称", "哪个合适", "哪一项合适"):
            continue
        if meta and _known_noun(meta["noun"], heading):
            continue
        change = re.fullmatch(r"([\w]+?)(?:改成|改为|换成|换为)([\w]+)", clause)
        if change and change[1] in keys:
            clause = "改成" + change[1] + "=" + change[2]
        # The trailing question can share a clause with its properties.
        question = re.search(r"的是哪(?:一)?(?:个|块|款|项|套|份|种|张|本|件|台|只|段|把|副|间|架|瓶|组|支|辆|双|条|座|家|位)([\w]{0,8})$", clause)
        if question and _known_noun(question[1], heading):
            clause = clause[:question.start()]
        clause = re.sub(r"^(?:[选挑](?=哪))", "", clause)
        clause = re.sub(r"^(?:哪(?:一)?[个项款块](?:是)?|既要|既|另外还要|再加上|两个条件是|要求是|条件是)", "", clause)
        for atom in _JOIN.split(clause):
            if not atom.strip():
                continue
            term = _term(atom, heading)
            if term is None:
                return None
            if not term.key and term.value not in {r.name for r in rows}:
                keys_for_value = {f.key for row in rows for f in row.fields
                                  if _polarity(f.value)[0] == _polarity(term.value)[0]}
                if len(keys_for_value) == 1:
                    term = _Term(keys_for_value.pop(), term.value, term.negative)
            terms.append(term)
    return list(dict.fromkeys(terms)) if 1 <= len(terms) <= 8 else None


def _polarity(value: str) -> tuple[str, bool]:
    neg = _NEG_ATTR.match(value)
    if neg:
        return neg[1], True
    pos = _POS_ATTR.match(value)
    return (pos[1] if pos else value), False


def _status(field: _Field, term: _Term, atoms: set[str]) -> bool | None:
    if term.key and field.key != term.key:
        return None
    if _UNKNOWN_VALUE.fullmatch(field.value):
        return None
    if field.value == term.value:
        return True
    actual, negative = _sense(field.value)
    wanted, wanted_negative = _sense(term.value)
    same = actual == wanted or ("/" not in wanted and actual.partition("/")[2] == wanted)
    # An unqualified prohibition (e.g. items which cannot be borrowed) also
    # excludes a request to use that same capability at a particular time.
    if same or (negative and "/" not in actual and wanted.partition("/")[2] == actual):
        return negative == wanted_negative
    if term.key and field.key == term.key:
        return False
    # Compact forms such as two adjacent property labels are accepted only when
    # the entire field partitions into supplied query atoms or peer labels.
    if term.value in field.value and not negative:
        unknown = field.value.replace(term.value, "", 1)
        if unknown in atoms:
            return True
    return None


def _relation(row: _Candidate, term: _Term, atoms: set[str], names: set[str]) -> bool | None:
    if re.search(r"看(?:得见|见|到)(?:里面|内部)", term.value):
        opaque = any(re.search(r"磨砂|半透明|雾面|不透视|看不清", field.value) for field in row.fields)
        if opaque and not any(re.search(r"看(?:得见|见|到)(?:里面|内部)", f.value) for f in row.fields):
            return None
    if not term.key and term.value in names:
        return row.name == term.value
    evidence = {_status(field, term, atoms) for field in row.fields} - {None}
    if len(evidence) == 1:
        return evidence.pop()
    if not evidence and row.closed_labels and not term.key:
        return False
    return None


def _lexicon(rows: list[_Candidate], terms: list[_Term]) -> set[str]:
    # Peer labels are discovered from repeated affixes: e.g. X/Y rows share one
    # entire feature, but differ in the other. Leave short accidental overlaps out.
    atoms = {term.value for term in terms} | {f.value for row in rows for f in row.fields}
    values = [f.value for row in rows for f in row.fields if not f.key]
    for a in values:
        for b in values:
            if a == b:
                continue
            for n in range(2, min(len(a), len(b))):
                if a[:n] == b[:n] and len(a[n:]) >= 2 and len(b[n:]) >= 2:
                    atoms.update((a[:n], a[n:], b[n:]))
                if a[-n:] == b[-n:] and len(a[:-n]) >= 2 and len(b[:-n]) >= 2:
                    atoms.update((a[-n:], a[:-n], b[:-n]))
    return atoms


def _alternatives(a: str, b: str) -> bool:
    # Only explicit morphology or a common categorical suffix demonstrates
    # incompatible values for an unkeyed label. Arbitrary omitted facts are unknown.
    x, nx = _polarity(a)
    y, ny = _polarity(b)
    if x == y and nx != ny:
        return True
    if len(a) == len(b) == 1:
        return any(a in pair and b in pair and a != b for pair in ("轻重", "冷热", "厚薄", "干湿", "软硬"))
    if len(a) != 2 or len(b) != 2 or a[1] != b[1] or a[0] == b[0]:
        return False
    labels = {
        "色": "红橙黄绿青蓝紫黑白灰棕银金粉褐", "边": "红橙黄绿青蓝紫黑白灰棕银金粉褐",
        "形": "圆方星", "号": "大小中", "级": "高低中一二三四五六七八九",
        "档": "高低中一二三四五六七八九",
    }
    if a[1] in "排向":
        return (a[0] == "横" and b[0] in "纵竖") or (b[0] == "横" and a[0] in "纵竖")
    return a[0] in labels.get(a[1], "") and b[0] in labels.get(a[1], "")


def _supported(rows: list[_Candidate], term: _Term, atoms: set[str], names: set[str]) -> bool:
    if term.value in names and not term.key:
        return True
    return any(_status(field, term, atoms) is not None for row in rows for field in row.fields)


def _decide(rows: list[_Candidate], terms: list[_Term], exactly_one: bool = False, list_all: bool = False) -> str | None:
    atoms, names = _lexicon(rows, terms), {r.name for r in rows}
    # An unsupported property is outside this catalog even if another predicate
    # happens to disqualify every row. It cannot justify a "no matches" claim.
    if not all(_supported(rows, term, atoms, names) for term in terms):
        return None
    candidates = []
    for row in rows:
        outcomes = []
        for term in terms:
            value = _relation(row, term, atoms, names)
            if value is None and not term.key:
                opposite = [v for v in atoms if _alternatives(v, term.value)]
                if any(_relation(row, _Term("", v, False), atoms, names) is True for v in opposite):
                    value = False
            outcomes.append(None if value is None else value != term.negative)
        if exactly_one:
            hits = outcomes.count(True)
            unknowns = outcomes.count(None)
            if hits <= 1 <= hits + unknowns:
                candidates.append((row.name, hits == 1 and not unknowns))
        elif False not in outcomes:
            # A row with unknowns could also match. It cannot establish uniqueness.
            candidates.append((row.name, all(v is True for v in outcomes)))
    if any(not proven for _, proven in candidates):
        if list_all or all(row.natural for row in rows):
            unknown = "、".join(name for name, proven in candidates if not proven)
            confirmed = "、".join(name for name, proven in candidates if proven)
            prefix = confirmed + "已确认符合。" if confirmed else ""
            return prefix + "还缺少" + unknown + "的条件信息。"
        return None
    if not candidates:
        return "没有一项恰好满足其中一个条件。" if exactly_one else "没有一项同时满足这些条件。"
    if len(candidates) == 1:
        return candidates[0][0] + "。"
    names_text = "、".join(name for name, _ in candidates)
    return names_text + ("。" if list_all else "都符合条件。请再给一个筛选条件。")


def _combine(previous: list[_Term], current: list[_Term], text: str) -> list[_Term] | None:
    if _KEEP.search(text):
        if not previous:
            return None
        result = list(previous)
        for term in current:
            if term in result:
                continue
            replace = [v for v in result if ((term.key and term.key == v.key) or
                      (not term.key and not v.key and (_alternatives(term.value, v.value) or term.value == v.value)))]
            if _CHANGE.search(text) and len(replace) != 1:
                return None
            result = [v for v in result if v not in replace] + [term]
        return result
    if _ADDITIVE.search(text):
        return previous + current if previous else None
    return current


_PREF = re.compile(r"(?:必须|一定|硬性要求)(?:要|是|为)?(?P<hard>[\w]{1,12})[。,;]"
                   r"(?P<soft>[\w]{1,12}?)优先(?:[。,;](?P<tail>[\w]{1,28}))?[。.]?$")
_REUSE = re.compile(r"(?:沿用|仍按|按)(?:原来(?:的)?|刚才的?|原)(?:规则|条件|要求)"
                    r"[,。]?(?:现在)?(?:应该|该)?[\w]{0,3}哪(?:一)?[段个项款组件份][\w]{0,3}[?？。]?")

def _priority(text: str, rows: list[_Candidate], heading: str):
    match = _PREF.fullmatch(text.strip())
    if not match:
        return None
    hard = _conditions("我需要"+match["hard"], rows, heading)
    soft = _conditions("我需要"+match["soft"], rows, heading)
    if not (hard and soft):
        return None
    if match["tail"]:
        tail = re.fullmatch(r"([\w]{1,8})的?(?:都|全)([\w]{1,10}?)(?:的时候|时)(?:也|仍)?可(?:以)?选", match["tail"])
        if not tail:
            return None
        soft_signal = _sense(soft[0].value)
        if (_sense(tail[1].removesuffix("的")) != _sense(hard[0].value) or
                _sense(tail[2]) != (soft_signal[0], not soft_signal[1])):
            return None
    return hard, soft


_XOR = re.compile(r"^(?:现在|改为|改成|我要|只要|选择|找出|选出|请|在)*([^,;。！？?和与]{1,15})[和与]"
                  r"([^,;。！？?]{1,15}?)(?:里|中)?(?:恰好|刚好|必须恰好|有且仅有)(?:只)?(?:占|符合|满足|有)?一(?:样|项|条|个)"
                  r"[。!?？!,;]*(?:哪些符合|有哪几项|选哪个|哪几款符合|都报出来)?[。!?？！]*$")
_MENU_FOLLOWUP = re.compile(r"^(?:先|原来)(?:问|说|把|选)?(?:这(?:些|两项)?|那(?:些|两项)?|哪个|哪[款个段项组]|原来)?"
                           r"(?:两项都|两样都|合格|优先|最大|最小)[^。！？?]{0,12}[。！？?]*$")
_RETAIN_PEERS = re.compile(r",(?:另外|其余|其他)(?:(?:两|三|四|五|\d+)(?:个|款|项|段))?(?:都)?不变$")

def _change_natural(rows: list[_Candidate], source: str) -> list[_Candidate] | None:
    source = _RETAIN_PEERS.sub("", source.strip().rstrip("。"))
    for idx, row in enumerate(rows):
        if not source.startswith(row.name):
            continue
        change = source[len(row.name):]
        if re.fullmatch(r"(?:刚|已|已经)?(?:撤下|撤回|下架|移除|取消)(?:了)?", change):
            return rows[:idx] + rows[idx+1:]
        if re.fullmatch(r"的锁(?:刚|已|已经)?(?:坏|损坏|失灵)(?:了)?", change):
            change = "不能上锁"
        else:
            match = re.fullmatch(r"(?:现在|刚改为|已改为|实际是|其实|现已|改成)([\w]{1,12})", change)
            if not match:
                return None
            change = match[1]
        key, _ = _sense(change)
        matches = [i for i, field in enumerate(row.fields) if not field.key and _sense(field.value)[0] == key]
        if len(matches) != 1:
            return None
        fields = list(row.fields)
        fields[matches[0]] = _Field("", change)
        return [*rows[:idx], _Candidate(row.name, tuple(fields), row.closed_labels, row.natural), *rows[idx+1:]]
    return None


# Bounds on one measured property are a set intersection. Unsupported units,
# different dimensions, extra requirements and vague quantities abstain.
_LIMIT = r"不超过|不大于|至多|上限(?:为|是)?|小于等于|不少于|不低于|至少|下限(?:为|是)?|大于等于|高于|超过|大于|低于|不足|小于"
_FILE_UNITS = r"KB|MB|GB|KiB|MiB|GiB"
_UNITS = rf"{_FILE_UNITS}|{UNIT}"
_DIMENSIONS = {"文件": "file", "文件大小": "file", "上传大小": "file", "上传": "file", "大小": "file",
               "长度": "length", "重量": "mass", "质量": "mass", "体积": "volume", "时长": "time"}
_PROPERTY = "|".join(sorted((*_DIMENSIONS, "容量"), key=len, reverse=True))
_MEASURED = re.compile(rf"(?P<name>[\w·-]{{1,12}}?)(?:的)?(?P<dimension>{_PROPERTY})?(?:为|是)?"
                       rf"(?P<op>{_LIMIT})?\s*(?P<n>{NUMBER})\s*(?P<unit>{_UNITS})")
_LIMIT_CLAUSE = re.compile(rf"(?:(?:现在|新)?要求(?:是|为)?|我要|找|选出|同时|且|还要|又|并且)*"
                           rf"(?P<dimension>{_PROPERTY})?(?P<op>{_LIMIT})\s*(?P<n>{NUMBER})\s*(?P<unit>{_UNITS})")

def _bounds(op, n):
    if not op:
        return (n, True, n, True)
    if op.startswith(("上限", "不超过", "不大于", "至多", "小于等于")):
        return (None, False, n, True)
    if op.startswith(("下限", "不少于", "不低于", "至少", "大于等于")):
        return (n, True, None, False)
    return (n, False, None, False) if op in ("高于","超过","大于") else (None, False, n, False)

def _intersection(bounds):
    lows = [(b[0], not b[1]) for b in bounds if b[0] is not None]
    highs = [(b[2], b[3]) for b in bounds if b[2] is not None]
    low, low_open = max(lows, default=(None, False))
    high, high_closed = min(highs, default=(None, True))
    if low is not None and high is not None and (low > high or (low == high and (low_open or not high_closed))):
        return None
    return (low, not low_open if low is not None else False, high, high_closed if high is not None else False)

def _measured_selection(messages: list[str], question: str) -> str | None:
    """Intersect explicit limits in a common unit, preserving open boundaries."""
    if len(question)>250 or not re.search(r"哪|选", question) or not re.search(_UNITS, question):
        return None
    query = re.split(r"[,。;?？！!]",question)
    clauses = [x.strip() for x in query if x.strip() and not _TARGET_QUERY.fullmatch(x.strip())]
    requests = [_LIMIT_CLAUSE.fullmatch(x) for x in clauses]
    if not requests or not all(requests) or not any(m["dimension"] for m in requests):
        return None
    usable = []
    for past in reversed(messages[-4:]):
        if len(past)>1000:
            return None
        past = past.strip().translate(_PUNCT).strip("。. ")
        entries = re.split(r"[;,。]", _HEADER.sub("",past,count=1))
        parsed = [_MEASURED.fullmatch(e.strip()) for e in entries]
        if 2<=len(parsed)<=12 and all(parsed):
            usable = parsed
            break
        if not _MENU_FOLLOWUP.fullmatch(past):
            return None
    if not usable or len({r["name"] for r in usable})!=len(usable):
        return None
    records = [*usable, *requests]
    measures = [SCALES.get(m["unit"], ("file", 1)) for m in records]
    dimensions = {d for d, _ in measures}
    if len(dimensions) != 1:
        return None
    dimension = dimensions.pop()
    if dimension == "file" and len({m["unit"] for m in records}) != 1:
        return None
    if any((_DIMENSIONS.get(m["dimension"], dimension) != dimension
            or (m["dimension"] == "容量" and dimension not in {"volume", "file"})) for m in records):
        return None
    try:
        bounds = [_bounds(m["op"], _number(m["n"]) * scale) for m, (_, scale) in zip(records, measures)]
        wanted = _intersection(bounds[len(usable):])
        size_bounds = bounds[:len(usable)]
    except ValueError:
        return None
    if wanted is None:
        return "没有一项能同时满足这两个范围要求。"
    names = []
    for row, actual in zip(usable, size_bounds):
        inside = _intersection([actual,wanted])
        if inside is not None and inside != actual:
            return ("部分文件只有大小范围。请提供具体大小，以便确定哪些符合条件。" if dimension == "file"
                    else f"{row['name']}只有范围，请提供具体数值，以便确定是否符合条件。")
        if inside is not None:
            names.append(row["name"])
    return "、".join(names)+"。" if names else "没有一项满足这些范围要求。"


def attribute_choice_reply(history: Sequence[TurnMessage], text: str) -> str | None:
    """Answer a supported selection using confirmed user facts and their latest corrections."""
    rows = None
    heading = ""
    previous = []
    priority = None
    # The most recent complete user catalog replaces all older catalogs/preferences.
    messages = [turn.content for turn in history[-10:] if turn.role == "user"]
    numeric = _measured_selection(messages, text.strip().translate(_PUNCT))
    if numeric is not None:
        return numeric
    for index, message in enumerate([*messages, text]):
        message = message.strip().translate(_PUNCT)
        latest = index == len(messages)
        # Permit the user to provide the catalog and ask a question in the same turn.
        segments = re.split(r"[。;\n]\s*(?=(?:现在|请|我(?:要|想)|帮我|选择|选出|只要|哪|沿用))", message, maxsplit=1)
        supplied = (_catalog(segments[0]) or _natural_catalog(segments[0])) if len(segments) == 2 or not latest else None
        if supplied is not None:
            rows, previous, priority = supplied, [], None
            header = _HEADER.match(segments[0])
            heading = header[0] if header else ""
            if len(segments) == 1:
                continue
            message = segments[1]
        elif rows is not None:
            corrected = _correct_catalog(rows, segments[0]) or _change_natural(rows, segments[0])
            if corrected is not None:
                rows = corrected
                if len(segments) == 1:
                    continue
                message = segments[1]
        if rows is None:
            continue
        # A stated change of external carrying/storage container can motivate
        # a separate explicit item choice. Do not strip an item's own properties.
        message = re.sub(r"^(?:临时|因为)?改用[\w]{1,6}(?:袋|盒|包),(?=得换)", "", message)
        if _REUSE.fullmatch(message) and latest:
            if priority is None:
                return "请再确认筛选条件和优先顺序。"
            hard, soft = priority
            preferred = _decide(rows, hard+soft)
            if preferred and preferred.startswith("没有一项"):
                return _decide(rows, hard)
            return preferred
        if not latest:
            policy = _priority(message, rows, heading)
            if policy:
                priority = policy
                previous = policy[0]
                continue
        xor = _XOR.fullmatch(message)
        terms = _conditions("我要"+xor[1]+"和"+xor[2] if xor else message, rows, heading)
        if not terms:
            if not latest and _MENU_FOLLOWUP.fullmatch(message):
                previous = []
                continue
            rows, previous, priority = None, [], None
            continue
        combined = _combine(previous, terms, message)
        if combined is None:
            rows, previous, priority = None, [], None
            continue
        if latest:
            list_all = bool(re.search(r"(?:都|全部)(?:报|列|说)|哪些符合", message) or _REPORT_STATUS.search(message))
            return _decide(rows, combined, exactly_one=bool(xor), list_all=list_all)
        known = _lexicon(rows, combined)
        names = {r.name for r in rows}
        if not all(_supported(rows, term, known, names) for term in combined):
            if _MENU_FOLLOWUP.fullmatch(message):
                previous = []
                continue
            rows, previous, priority = None, [], None
        else:
            previous = combined
            priority = None
    return None
