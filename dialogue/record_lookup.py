"""Read an explicit mapping or an applicable condition from the user's own record."""
from __future__ import annotations

import re
from typing import Sequence
from core.interfaces import TurnMessage

SEP = re.compile(r"[，,、。；;！!？?]")
PAIR = re.compile(r"(?P<left>[\w·-]{1,14}?)(?:只配|仅配|只对应|对应于|对应|专配|仅匹配)(?P<right>[\w·-]{1,14})$")
NEED = re.compile(r"(?:我|本次|这次|这一份|现在|手头|手中|拿到的)(?:拿到|拿|用|需要|手里|手上|手里拿|有)?(?:的|着)?(?:是|为)([\w·-]{1,14})$")
RULE = re.compile(r"(?P<when>.{2,30}?)(?:就|则)?(?:发放|发|领取|领|转入|进入|转到|归入|使用|给)(?P<value>[\w·-]{1,10})$")
TABLE = re.compile(r"条款|对应表|规则|对应关系|发放标准|判定标准")
ASK = re.compile(r"哪|什么|只说|只报|该[发领进用去转]|对应的")
RESET = re.compile(r"改口|废止|作废|取消|更正|说错|换个话题|不是这个|除外|好像|不确定|备选之一")
LABEL = re.compile(r"^(?:.{1,12}?(?:写着|写明|写的是|写)|(?:表内|表中|清单上|规定中))")
ONLY = re.compile(r"^(?:[据按]此|如果|若|当)|齐全时$")


def _normalize(clause: str) -> str:
    return re.sub(r"(?:但是|而且|同时|并且|但|且|却|还)|\s+", "", clause).replace("缺少", "缺").replace("没有", "缺")


def record_lookup(history: Sequence[TurnMessage], text: str) -> str | None:
    if (not ASK.search(text) or not 2 <= len(text) <= 260 or RESET.search(text)
            or re.search(r"解释|仿写|举例|朗读|翻译|改写|假设|不要.{0,5}(?:查|配|发)|如果我", text)):
        return None
    prior = []
    for m in history[-4:]:
        if m.role == "user":
            if RESET.search(m.content):
                prior.clear()
            else:
                prior.append(m.content)
    lookup = _normalize(text)
    for record in [text, *reversed(prior)]:
        if len(record) > 380:
            continue
        clauses = [LABEL.sub("", s.split("：")[-1].split(":")[-1]).strip() for s in SEP.split(record) if s]
        pairs = [m for s in clauses if (m := PAIR.fullmatch(s))]
        if len(pairs) >= 2 and len({m["left"] for m in pairs}) == len(pairs):
            supplied = [m[1] for s in SEP.split(text) if (m := NEED.fullmatch(s.strip()))]
            if len(supplied) != 1:
                continue
            names = [m["left"] for m in pairs if m["right"] == supplied[0]]
            return names[0] + "。" if len(names) == 1 else None
        if not TABLE.search(record) or record == text and not re.search(r"这一|现在|实际|本次", text):
            continue
        rules = [m for s in clauses if (m := RULE.fullmatch(s))]
        if len(rules) < 2 or len({m["value"] for m in rules}) != len(rules):
            continue
        # Match conditions expressed by the user. A quoted antecedent inside a
        # rule table is not an observation that the condition actually holds.
        observed = lookup if record != text else _normalize(re.split(r"本次|这一单|这一份|现在|实际情况", text)[-1])
        matches = []
        for m in rules:
            condition = ONLY.sub("", _normalize(m["when"]))
            if len(condition) >= 2 and condition in observed:
                start = observed.index(condition)
                if start and observed[start-1] in "不非没未":
                    continue
                matches.append(m["value"])
        if len(matches) == 1:
            return matches[0] + "。"
    return None
