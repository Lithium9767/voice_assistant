"""Add turn-specific grounding instructions only when the user's task calls for them."""

import re
from typing import Sequence

from core.interfaces import TurnMessage


VERIFY = re.compile(r"能不能确认|能否确认|是否|已经.+[了没]|究竟|到底|具体|在哪|几点|什么时候|多少钱|多少[元块]|能确定")
MISSING = re.compile(r"还[没未]|没(?:有)?(?:查|问|收到|看到|听到|拿到|公布|确定)|未(?:定|发|公布|核实)|不知道|不清楚|没消息|不确定")
DRAFT = re.compile(r"(?:帮我|替我|麻烦你|帮忙)(?:请|告诉|问问|提醒|跟|和).{1,10}|(?:写|拟|编|说)一(?:句|条|份|封).{0,12}(?:通知|消息|短信|留言)|(?:给|发给).{1,10}(?:写|发|留)一(?:句|条|封)")
FIELD = re.compile(r"(次数|数量|份数|时间|日期|地点|地址|入口|房间|格式|称呼|名字|姓名|颜色)(?:应该是|应为|应该改成|改为|改成|换成|改到)")
KEEP = re.compile(r"(?:其[他它余]|别的)(?:内容|条件|要求|部分)?(?:都)?(?:不变|保持不变|照旧|还按|仍按|照前面|沿用)|(?:还是|沿用)原来")
FIELD_TERMS = {
    "次数": r"次|遍", "数量": r"数量|份数|[一二三四五六七八九十\d]+[份件次个本]", "份数": r"份",
    "日期": r"周|星期|月|日|号", "时间": r"周|星期|月|日|[点时分]", "入口": r"入口|进楼|从.{0,5}门",
    "房间": r"房间|会议室|教室", "地点": r"地点|集合|碰头", "地址": r"地址|路|街",
    "格式": r"格式|文件|编码", "称呼": r"叫|称呼", "名字": r"名|叫", "姓名": r"名|叫", "颜色": r"色",
}

TOPIC_BREAK = re.compile(
    r"^(?:换(?:一个|个|下)话题|说(?:点|个)别的|(?:先)?(?:不聊|不说|不谈)这个(?:了)?|"
    r"(?:暂|先)不(?:聊|说)[^，,。！？!?；;：:\n]{1,13}了|"
    r"[^，,。！？!?；;：:\n]{1,18}(?:先放一放|先放一边|(?:以后|等会儿?|待会儿?|回头)再(?:说|聊)|先不聊了))"
    r"[。！!，,；;：:]\s*(?P<request>.+)$"
)
REFERS_BACK = re.compile(r"刚才|上面|上次|上一|前面|之前|那(?:个|条|句|项|份|种)|它们?|照旧|不变|原来|其[余他]|第.{1,3}[种项个条]|再来一个")


def standalone_request(text: str) -> str | None:
    """Detach a new self-contained request only after an explicit topic change."""
    switch = TOPIC_BREAK.match(text.strip())
    if switch:
        request = switch["request"].strip()
        if len(request) >= 6 and not REFERS_BACK.search(request):
            return request
    return None


def evidence_request(history: Sequence[TurnMessage], text: str) -> str | None:
    """Use user-provided evidence when checking a missing fact or measurement.

    Earlier assistant estimates are not observations. Explicit yes/no confirmations
    can refer to an assistant proposal and therefore need the normal full history.
    """
    if not history or re.search(r"假设|假如|估算|按你估|参照你的|复述|照读|照念|原样念|写一|拟一|翻译", text):
        return None
    asks_for_source = re.search(r"还缺|缺少哪|缺哪|缺什么|尚缺|还需要哪|能否据此|能从这些|能确定吗|能确认吗|能断定", text)
    if not asks_for_source and not (MISSING.search(text) and VERIFY.search(text)):
        return None
    facts = [m.content for m in history[-6:] if m.role == "user"]
    if not facts or any(re.match(r"^(?:对|确认|就按你说的|就用那个|照你说的)(?:[。！!，,]|$)", f.strip()) for f in facts):
        return None
    evidence = "\n".join(facts)
    if len(evidence) > 450:
        return None
    return ("我之前提供的信息：\n" + evidence + "\n我现在要问：" + text
            + "\n请依据我的记录判断。缺哪一项就明确说哪一项，不用猜测数值或结果。")


def translation_source(text: str) -> str | None:
    """Extract a standalone English source only when the user requests just its Chinese translation."""
    if not re.search(r"只给译文|只说译文|只要译文|只输出译文|回答一个.{0,4}中文词", text):
        return None
    src = r"(?:[“「\"])?([A-Za-z][A-Za-z0-9 '’,-]{0,130}?)(?:[”」\"])?"
    match = re.search(r"(?:把|将)\s*" + src + r"\s*(?:自然地?|直接)?(?:翻)?译成中文", text)
    if not match:
        match = re.search(r"(?:帮我)?翻译\s*" + src + r"\s*(?:[，,。；;]|$)", text)
    return match[1].strip() if match else None


def turn_guidance(history: Sequence[TurnMessage], text: str) -> str:
    if re.search(r"(?:一句|简短的?).{0,5}(?:鼓励|庆祝|祝贺)|(?:鼓励|祝贺)我", text):
        return "用一句贴合用户当前事情的鼓励或祝贺直接回应。"
    if DRAFT.search(text):
        return "直接说一条对方能收到的完整消息，带上用户提到的物品、地点或条件。不要承诺已经替用户联系。"
    if re.search(r"还缺|缺少|缺哪|还差什么|尚缺|还需要哪|缺什么|能否据此|能从这些", text):
        return "用户在问依据够不够。对照已给的资料，只指出真正缺少的条件或数据。助手先前猜的数值不算用户提供的数据。"
    if re.search(r"哪|选|有无|有没有", text) and re.search(r"同时|都[要满符]|还得|还必须|既要|并且|两[项条个]条件", text):
        return "逐个核对已有候选的全部条件。只说符合的名称；多项合格就都说，一项也没有就说明，资料缺失要点明。"
    if VERIFY.search(text) and MISSING.search(text):
        return "区分已知事实和还不能确认的具体结果，再说一个与当前问题相符的核实办法。没有提供的事实不要猜。"
    field = FIELD.search(text)
    if not field or not KEEP.search(text):
        return ""
    changed = FIELD_TERMS[field[1]]
    preserved: list[str] = []
    for msg in [m for m in history[-6:] if m.role == "user"][-2:]:
        if re.search(r"换个话题|另一个问题|先不说这个", msg.content):
            preserved.clear()
        for part in re.split(r"[,，;；。！？!?]", msg.content):
            clause = part.strip()
            if (not 2 <= len(clause) <= 48 or re.search(changed, clause)
                    or re.search(r"如果|或者|可能|待定|帮我|让我|说一遍|念.{0,5}给我", clause)):
                continue
            if clause not in preserved:
                preserved.append(clause)
    if not preserved:
        return ""
    return "改动的部分按本轮要求来。用户此前还给出了这些条件，请在成稿中保留：" + "；".join(preserved[-4:]) + "。"
