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


def turn_guidance(history: Sequence[TurnMessage], text: str) -> str:
    if DRAFT.search(text):
        return "直接说一条对方能收到的完整消息，带上用户提到的物品、地点或条件。不要承诺已经替用户联系。"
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
