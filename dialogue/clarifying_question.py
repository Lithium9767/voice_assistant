"""Ask for information the user explicitly says is missing, using their own words."""
from __future__ import annotations

import re

from .spoken_math import NUMBER

ASK = re.compile(r"先.{0,10}(?:问|核实|确认|指出|核对)|需要补|该补|还差哪|缺.{0,3}(?:什么|哪|怎么)|缺哪些|该问什么|不(?:必|用)给结果|别替我选")
GAP = re.compile(r"还没|没(?:有|记|分|说|讲|测|给|量|问|标|拿|查|写|看到|定)|未(?:定|确认|记录|提供)|不(?:知道|清楚|确定)|待定|缺失")
REPLACED = re.compile(r"刚(?:查到|测出|确认|核实|问到|量出)|不过现在|但现在|后来查到|现在(?:已|有了|确定)|其实(?:是|有)")
SPLIT = re.compile(r"[,，。!！?？；;：:]")
SLOT_PREFIX = re.compile(r"(?:没(?:有)?|未)(?:记下|登记|记录|测量|统计|核实|说明|说清|说过|说|给出|提供|标明|注明|量过|测|确认)(.{1,28})$")
SLOT_SUFFIX = re.compile(r"(.{1,20}?)(?:我|我们)?(?:仍然|仍|还|尚)?(?:待定|未定|没定|没测|没量|未测量|未量过|未核实|未确认|没确认|没公布|没收到|未收到|没记录|未记录)(?:好|过|下来|了)?$")
ABSENT_POLICY = re.compile(r"(?:没有|缺少|未给|没给|没见到)([^，,。！？?]{0,12}?(?:统计口径|计算口径|统计范围|收费标准|书面规定|书面依据|书面确认|计费规则|正式通知|规则原文))")
CHOICE = re.compile(r"(?:是|选|去|在|走|用|属于|读作)([^，,。！？?还是]{1,12})还是([^，,。！？?]{1,12})[呢吗呀]?(?:[，,。！？?]|$)")
UNIT_NAME = re.compile(r"(?:毫|微|千|厘|分)?(?:克|升|米|安|伏|瓦)|分贝|帕斯卡|英寸|磅|盎司")
SPELLING = re.compile(r"(?:问清|确认|核实|说明|写出)(?:楚|一下)?(?:究竟|具体|到底)?(?:是|用|怎么写|写作)?哪[个几]个?字")
UNSPECIFIC = re.compile(r"^(?:过|好|清楚|实测|数据|数字|信息|依据|情况|这项|数值|结果|过了|了|任何资料|的|我|我们)$")
IGNORE = re.compile(r"翻译|译成|给.{0,3}起名|假设.{0,12}(?:算|取)|(?:请|只|原样|逐字|照读|照念)(?:读|念|照读|照念)?(?:：|:|“|「)")
NUMERIC_POLICY = re.compile(r"别.{0,3}(?:给|报|说).{0,3}(?:数字|数值)|不要.{0,4}(?:数字|数值)|不要给总数")


def _slot(value: str) -> str:
    value = re.sub(r"^(?:而且|另外|但|不过|也|其实|我自己|我|我们|现在|真实的|真实|当时)", "", value).strip()
    value = value.removeprefix("了").removesuffix("了").replace("自己被", "你被").replace("我被", "你被")
    if value.startswith("哪个"):
        value = "具体的" + value[2:]
    return value if 1 < len(value) <= 24 and not UNSPECIFIC.fullmatch(value) else ""


_CHECK_EVIDENCE = re.compile(
    r"(?:先|该|应(?:该)?|要|需要|可以|请|帮我|只|得)(?:让我|告诉我|提醒我|指出|问我|我|去|再|先|重点|一下)*"
    r"(?:去)?(?:查看|看|检查|查阅|查|翻看|翻|核对|核实|确认|补充|补问|追问|问)(?:一下|一下子)?"
    r"[^，,。！？?；;]{0,12}(?:哪|什么|哪些|依据|证据|凭证|资料)|"
    r"(?:缺(?:少|了)?|还差)(?:什么|哪)|(?:只|先)(?:追问|问|要|指出|提醒)[^，,。！？?；;]{0,7}(?:证据|依据|缺的资料)"
)
_FORGOT = re.compile(r"没(?:有)?(?:仔细)?(?:看(?:清楚|明白|清|过|到)?|注意(?:到)?|留意|核对(?:过)?|核实(?:过)?|记住)|"
                     r"不记得|记不(?:清(?:楚)?|得)|想不起来|忘(?:记|了)|不确定|不知道|不清楚|没法确定")
_SOURCE = r"(?:登记表|记录单|说明书|检查表|清单|原表|手册|单据|标签|铭牌|通知|日志|台账|原始记录|记录|表|单|票|标注)"
_DOC = re.compile(r"(?:逐(?:人|项|笔|次|条|票|单)明细|明细(?:表|记录)?|清单|台账|日志|名单|底稿|底表|原始数据|"
                  r"登记表|记录(?:表|单)?|对照表|流水|凭证|唯一(?:标识|编号)|去重(?:结果|标记|名单|清单|表)?)$")
_ABSENCE = re.compile(r"(?:没(?:有)?|未(?:曾)?|缺少|缺了|缺失)(?:留下|留存|保留|保存|提供|拿到|收到|记录过|做过|做|整理|登记|统计)?")
_MADE_AVAILABLE = re.compile(r"已(?:经)?(?:补齐|补录|补上|核对过|去过重|去重完毕)|后来(?:补齐|确认|想起来)|"
                             r"现在(?:想起来|想起|看清|知道|查到了)|但(?:刚刚|刚才)?(?:找到了|找回了)|已经想起")
_UNRELATED_ASK = re.compile(r"哪个更好|[该应]选哪|要不要选|帮我选|推荐|编(?:一个|个)|改写|转述|举例|评判|抄写|续写|有人(?:说|问)|"
                            r"把.{0,25}(?:翻译|改为|作为台词)|(?:不需要|不用|别|不要)(?:再)?(?:问|核对|确认|查|检查)")
_CLAUSES = re.compile(r"[,，。；;!！?？\n]+")
_ALTERNATIVE = re.compile(
    r"(?P<field>.{0,32}?)(?:到底|究竟)?(?:写的(?:是)?|写着|标(?:注|明)?的(?:是)?|显示(?:的)?是|"
    r"记(?:录)?的(?:是)?|处于|指向|选的是|用的是|代表|表示|对应|拨在|切到|设为|调到|标着|是|用|选)\s*(?P<a>[\w.·-]{1,13})\s*"
    r"还是\s*(?P<b>[\w.·-]{1,13}?)(?:来着|了|呢|呀|啊)?$")
_GENERIC = {"", "它", "当时", "上面", "到底", "究竟", "具体", "当时到底", "具体到底", "上的", "写", "写着", "上写", "显示"}

def _evidence_label(text: str) -> str:
    text = re.sub(r"^(?:(?:当时|刚才|具体|究竟|到底|我们|我|也|还|至于|在|过|清楚|清)+)", "", text.strip())
    text = re.sub(r"(?:我们|我)$", "", text)
    text = re.sub(r"(?:上(?:面)?(?:写|标|登记|显示|记)?(?:的)?|上标注的|写着|标着|究竟|到底)$", "", text)
    if text in _GENERIC or not re.fullmatch(r"[\w·-]{1,26}", text):
        return ""
    return text


def _forgotten_choice(parts: list[str], text: str) -> str | None:
    former = ""
    for part in parts:
        gap = _FORGOT.search(part)
        options = _ALTERNATIVE.fullmatch(part[gap.end():].strip() if gap else part.strip())
        if options and (gap or former):
            a, b = options["a"], options["b"]
            if a == b or re.search(r"问|查|打算|准备|推荐|应当|应该", a+b):
                return None
            label = _evidence_label(options["field"]) or former
            if not label:
                return None
            if NUMERIC_POLICY.search(text) and re.search(NUMBER, a+b):
                return f"请先核对{label}的原始标注。"
            return f"请核对{label}，确认是{a}还是{b}。"
        if gap:
            former = _evidence_label(part[gap.end():]) or _evidence_label(part[:gap.start()])
        elif part and not _CHECK_EVIDENCE.search(part):
            former = ""
    return None


def _missing_records(parts: list[str], text: str) -> str | None:
    if re.search(r"没有重复(?:记录|项|条目)|都不重复|并非没有|不是没有|每.{1,5}只(?:能|可)?(?:登记|计入)一次", text):
        return None
    fields = []
    for part in parts:
        if _FORGOT.search(part) or re.search(r"没(?:丢|删除|漏掉)|不是缺|并非缺", part):
            continue
        post = re.fullmatch(r"(.{2,30}?)(?:也|都|还)?(?:没(?:有)?|未)(?:保存|保留|留存|留|记|存档|提供|收到)(?:下来|过|了)?", part)
        if post:
            names = post[1]
        else:
            missing = _ABSENCE.search(part)
            if not missing:
                continue
            names = part[missing.end():].strip().removeprefix("任何")
        for name in re.split(r"、|和|以及|也没有|也没留", names):
            name = re.sub(r"^(?:也)?(?:没有|缺少|缺了|没保存|未保存)", "", name.strip()).removesuffix("了")
            if not _DOC.search(name) or not re.fullmatch(r"[\w·-]{2,27}", name):
                continue
            if name in ("去重", "排重"):
                name += "记录"
            if name not in fields:
                fields.append(name)
    if fields:
        return "能补充" + "、".join(fields) + "吗？"
    aggregate = re.search(r"只(?:有|留有|保存了|记了|拿到)(?:每[\w]{1,6}的?|各[\w]{1,6}的?)?(?:汇总(?:表|数|人数|数量)?|合计数|总(?:人|笔|条|件)?数)", text)
    if aggregate and re.search(r"去(?:重|掉重复)|排除重复|不重复|唯一(?:的人数|数量)", text):
        return "能提供可识别重复条目的逐条明细，或已去重的记录吗？"
    return None


def _conflicting_field(parts: list[str], text: str) -> str | None:
    if not re.search(r"互相矛盾|不一致|对不上|两.{0,4}有冲突|冲突|同一(?:份|件|个|台|批)", text):
        return None
    if re.search(r"昨天|今天|上次|这次|旧版|新版|原来|目前|则改|分别属于", text):
        return None
    observations = []
    for part in parts:
        m = re.fullmatch(rf"(?:[^，,]{{0,9}}?的)?(?P<source>[\w]{{0,8}}?{_SOURCE})(?:上)?(?:写(?:着|明|的是)?|标(?:明|注|的是)?|显示|记载)"
                         r"(?P<field>[\w]{1,14}?)(?:是|为|=)(?P<value>[\w.·-]{1,14})", part)
        if m:
            observations.append(m)
    if len(observations) == 2:
        a, b = observations
        if a["source"] != b["source"] and a["field"] == b["field"] and a["value"] != b["value"]:
            return f"请核对{a['field']}的原始依据，并确认{a['source']}和{b['source']}哪一份有效。"
    return None


def clarifying_question(text: str) -> str | None:
    if (len(text) > 350 or REPLACED.search(text) or IGNORE.search(text) or _MADE_AVAILABLE.search(text)
            or re.search(r"另(?:外一|一)(?:个|件)|另问|换个话题", text)):
        return None
    if "如果" in text and not re.search(r"如果(?:分不清|不确定|区分不出)", text):
        return None
    evidence = bool(_CHECK_EVIDENCE.search(text)) and not _UNRELATED_ASK.search(text)
    parts = [clause.strip() for clause in _CLAUSES.split(text) if clause.strip()]
    if evidence:
        conflict = _conflicting_field(parts, text)
        records = _missing_records(parts, text)
        if records or conflict:
            return records or conflict
    if not (ASK.search(text) or evidence) or not (GAP.search(text) or (evidence and _FORGOT.search(text))):
        return None
    if SPELLING.search(text) and re.search(r"读音|口头|同音|念作|只有拼音|没有文字|没写", text):
        return "请确认姓名或名称的具体用字，能提供书面写法吗？"
    policy = ABSENT_POLICY.search(text)
    if policy:
        subject = re.search(r"([^，,。！？?]{1,14}?)(?:要不要|是否|应不应该|能不能)(?:算进|计入|纳入|包含)", text)
        label = policy[1].removeprefix("了")
        if subject:
            return f"请先确认{label}，是否把{subject[1]}计入统计？"
        return f"请先核对{label}再确定。"
    source_unit = re.search(r"(?:不知道|不清楚|不确定).{0,12}?(" + UNIT_NAME.pattern + r")还是(" + UNIT_NAME.pattern + r")", text)
    if source_unit:
        return f"请确认原始读数使用的计量单位，是{source_unit[1]}还是{source_unit[2]}？"
    if re.search(r"没(?:给|有)(?:出)?实测|没量过|未测量", text) and re.search(r"别替我选|需要补哪些|要哪些依据", text):
        constraints = []
        if re.search(r"装进|塞进|放进|能装下|放得下", text):
            constraints.extend(["各候选物品的尺寸", "容纳空间的内部尺寸"])
        if re.search(r"重|轻|限重", text):
            constraints.append("各候选物品的实际重量")
        if constraints:
            return "请先提供" + "、".join(constraints) + "。"
    if evidence:
        alternative = _forgotten_choice(parts, text)
        if alternative:
            return alternative
    slots = []
    for phrase in SPLIT.split(text):
        if not GAP.search(phrase) or re.search(r"没(?:说错|问题)|没说过的|没见过的", phrase):
            continue
        if match := re.search(r"没(?:有)?分段计(步|数|时)", phrase):
            slot = {"步":"该时段单独的步数","数":"该时段单独的数量","时":"该时段单独的用时"}[match[1]]
        elif match := SLOT_PREFIX.search(phrase) or SLOT_SUFFIX.search(phrase):
            slot = _slot(match[1])
        elif match := re.search(r"(?:没有|缺少)(.{1,18}(?:读数|时长|长度|面积|高度|费用|日期|地址))$", phrase):
            slot = _slot(match[1])
        else:
            continue
        if slot and not re.search(r"不用|先问|别给|如果|还是要|不要|哪些依据|怎么才能", slot) and slot not in slots:
            slots.append(slot)
    if not slots:
        return None
    alt = CHOICE.search(text)
    if alt and not any("还是" in slot for slot in slots):
        alternatives = alt[1].strip() + "还是" + alt[2].rstrip("呀呢吗")
        if not NUMERIC_POLICY.search(text) and not re.search(NUMBER, alternatives) and not re.search(r"还是有|是否", alternatives):
            return "请核对" + "、".join(slots) + "，确认" + alternatives + "。"
    if NUMERIC_POLICY.search(text) and any(re.search(r"[0-9]", s) for s in slots):
        return None
    return "请先确认" + "、".join(slots) + "。"
