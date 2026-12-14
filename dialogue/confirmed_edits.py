"""Replay unambiguous user edits without storing state across conversations."""
from __future__ import annotations

import re
from .exact_edit import CLOCK, DAY, WHEN
from .turn_guidance import _STANDING

# Each match identifies a span in the original user text, not an LLM guess.
_FIELDS = {
    "日期": re.compile(DAY),
    "时间": re.compile(CLOCK),
    "日期时间": WHEN,
    "数量": re.compile(r"[0-9零一二两三四五六七八九十百千]+(?:分钟|小时|张|份|本|页|个|套|册|条|瓶|句|件|次|人|支|箱)"),
    "格式": re.compile(r"(?<![A-Za-z])(?:WAV|MP3|FLAC|PDF|DOCX?|PPTX?|JPE?G|PNG|CSV|TXT|ZIP|MP4|XLSX?)(?![A-Za-z])", re.I),
    "地点": re.compile(r"(?:在|地点[是为：:]?|集合点[是为：:]?)([\w·]{1,16}?)(?=集合|碰头|见面|等候|$)"),
    "负责人": re.compile(r"负责人[是为：:]([\w·]{1,8})$"),
}
_ALIAS = {"日子": "日期", "集合点": "地点", "地址": "地点", "截止时间": "时间",
          "截止": "时间", "文件格式": "格式", "份数": "数量"}
_LABEL = "|".join((*_FIELDS, *_ALIAS))
_CHANGE = re.compile(
    rf"(?:把|将)?({_LABEL})(?:也)?(能不能|能否|能|可以|要不要|建议)?"
    r"(?:改到|改成|换成|换到|改为|换为|挪到|调到|调至|调整至|调整到|调整为|改至|移到|移至|加到|改用)(.{1,24}?)"
    r"(可以吗|行吗|好吗|吗|怎么样)?$"
)
_REMOVE = re.compile(rf"(?:删除|去掉|取消)({_LABEL})$")
_KEEP = re.compile(rf"(?:(?:其余|其他|其它|剩下)(?:的|条件)?|{_LABEL})(?:都)?(?:照旧|不变|不动|照原样|保持原样)$")
_READ = re.compile(r"(?:请|直接|再|重新|重|完整|给我|帮我|再把|把|按原来的){0,4}(?:确定的|新的|原来的)?"
                   r"(?:要求|内容|安排|通知|全部|整句|结果)?(?:说|念|读|报)(?:一遍|一下|出来|完整|通知)$")
_ACCEPT = re.compile(r"(?:好的?[，,]?)?(?:那就|就按|确认|同意)(?:那个|这个|这样)?(?:改|换|办|定)?[吧了]?$")
_REJECT = re.compile(r"(?:算了|不改了|不用改了|不要改了|取消提议|还是按原来的)$")
_ASK = re.compile(r"(?:现在|最后|请问)?(?:在哪[里儿]?(?:集合|碰头|见面)?|地点是什么|几号|哪天|几点|什么格式|谁负责)$")
_UNCERTAIN = re.compile(r"或者|如果|之前|也许|可能|假设|待定|备选|不确定|还没|别改|不要|换个话题|取消了|原先|提议|建议|是否|可以吗|能否|[?？]")
_SEP = re.compile(r"[，,。；;！？!?\n]+")


# Infer the target of an unlabeled edit only from a typed value.
_DATE_EDIT = re.compile(rf"(?:改在|改到|挪到|移到|调至|改至|调整到)({DAY})(?:办|举行|进行)?(?:吧)?")
_COUNT_EDIT = re.compile(rf"(?:数量|份数|东西)(?:就按|按|换成|改成|调整为)({_FIELDS['数量'].pattern})(?:准备|来准备|来办)?(?:吧)?")


def _parse_edit(part):
    for pattern, field in ((_DATE_EDIT, "日期"), (_COUNT_EDIT, "数量")):
        match = pattern.fullmatch(part)
        if match:
            return field, match[1], False
    match = _CHANGE.fullmatch(part)
    if match:
        return _ALIAS.get(match[1], match[1]), match[3], bool(match[2] or match[4])
    return None


def _span(facts, key):
    found = []
    for i, clause in enumerate(facts):
        for m in _FIELDS[key].finditer(clause):
            a, b = m.span(1) if m.lastindex else m.span()
            found.append((i, a, b))
    return found[0] if len(found) == 1 else None


def _apply(facts, key, value):
    spot = _span(facts, key)
    if not spot:
        return False
    i, a, b = spot
    old = facts[i][a:b]
    if value is None:
        # Never delete adjacent facts from the same clause.
        if not re.fullmatch(r"(?:在|" + _LABEL + r")[是为：:]?" + re.escape(old) +
                            r"(?:集合|碰头|见面)?", facts[i]):
            return False
        facts.pop(i)
        return bool(facts)
    if key == "时间" and re.match(r"[凌晨早上午下傍晚]", old) and not re.match(r"[凌晨早上午下傍晚]", value):
        # An unqualified new hour could shift am/pm. Defer rather than assume.
        return False
    if key in ("地点", "负责人"):
        if not re.fullmatch(r"[\w·]{1,16}", value) or re.search(r"改|和|或|不|原来|那里|刚才|待定|取消|另|再|之前|的话|算了|照旧|不变|集合|见面", value):
            return False
    elif not _FIELDS[key].fullmatch(value):
        return False
    if key == "数量" and old[-1] != value[-1]:
        return False
    facts[i] = facts[i][:a] + value + facts[i][b:]
    return True


def updated_reply(history, text):
    """Unknown clauses, duplicate targets and ambiguous sources fall back to dialogue."""
    users = [t.content.strip() for t in history[-10:] if t.role == "user"]
    if not users or len(text) > 180 or len(users[0]) > 160 or _UNCERTAIN.search(users[0]):
        return None
    if any(len(u) > 200 or _STANDING.search(u) for u in users):
        return None
    if re.search(r"不要|不能|假如|先不|记得|请问|帮我|翻译|是否|待确认|取消|改成|改为|换到|改到", users[0]):
        return None
    facts = [p.strip() for p in _SEP.split(users[0]) if p.strip()]
    if not 2 <= len(facts) <= 9 or any(_parse_edit(p) for p in facts):
        return None
    pending = {}
    changed = False
    for n, utterance in enumerate(users[1:] + [text.strip()]):
        last = n == len(users) - 1
        read = confirm = False
        ask = None
        touched = set()
        if len(utterance) > 200:
            return None
        parts = [p.strip() for p in re.split(r"[，,。；;！!\n]+|(?<=[?？])", utterance) if p.strip()]
        if not parts or len(parts) > 10:
            return None
        for part in parts:
            tentative = part.endswith(("?", "？"))
            part = part.rstrip("?？")
            edit = _parse_edit(part)
            if tentative and not (_ASK.fullmatch(part) or edit):
                return None
            if _KEEP.fullmatch(part):
                continue
            if _READ.fullmatch(part):
                read = True
                continue
            if _ASK.fullmatch(part):
                if ask:
                    return None
                ask = part
                continue
            if _REJECT.fullmatch(part) and pending:
                pending.clear()
                confirm = True
                continue
            if _ACCEPT.fullmatch(part) and pending:
                if len(pending) > 1:
                    return "请确认要改哪一项，" + "还是".join(pending) + "？" if last else None
                key, val = pending.popitem()
                if not _apply(facts, key, val):
                    return None
                confirm = changed = True
                continue
            remove = _REMOVE.fullmatch(part)
            if not edit and not remove:
                return None
            if edit:
                key, value, proposal = edit
            else:
                key, value = _ALIAS.get(remove[1], remove[1]), None
            if value and key == "时间" and re.search(DAY, value):
                key = "日期时间" if re.search(CLOCK, value) else "日期"
            targets = {"日期", "时间"} if key == "日期时间" else {key}
            if touched.intersection(targets):
                return None
            touched.update(targets)
            if remove and tentative:
                return None
            if edit and (proposal or tentative):
                if not _apply(facts.copy(), key, value):
                    return None
                if key in pending and pending[key] != value:
                    return None
                pending[key] = value
            else:
                if targets.intersection({"日期", "时间"}):
                    pending.pop("日期时间", None)
                for target in targets:
                    pending.pop(target, None)
                if not _apply(facts, key, value):
                    return None
                changed = True
    if pending and not (read or ask or confirm):
        choices = "、".join(k + "改成" + v for k, v in pending.items())
        return "确认要把" + choices + "吗？"
    if ask and (changed or pending):
        key = next((k for word, k in (("哪天","日期"),("几号","日期"),("几点","时间"),
                                     ("格式","格式"),("谁","负责人")) if word in ask), "地点")
        span = _span(facts, key)
        if span:
            i, a, b = span
            return facts[i][a:b] + "。"
    if not ask and (confirm or (changed and not pending) or (read and pending)):
        return "，".join(facts) + "。"
    return None
