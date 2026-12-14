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

_SWITCH = re.compile(
    r"^(?:(?:好[的啦]?|嗯|等等|打住|停一下)[，,。！!\s]+)?"
    r"(?P<cue>(?:我们|咱们|我)?(?:现在|再|另外|单独)?(?:来|想)?"
    r"(?:换|问|说|聊)(?:一?个|一?件|另一个|另外一件|下)(?:完全)?(?:无关的?|新的?|别的?|别的问题|不同的?)?"
    r"(?:话题|问题|事儿?|事情)|(?:我)?(?:另问|另外问)(?:一[句件个]|一下)?(?:事|问题)?|"
    r"(?:先)?(?:不(?:说|聊|谈)|别(?:说|聊|谈)|跳过|忘掉)(?:刚才|刚刚|上面|之前|原来|这[个件]|那[个件])[^，,。！？!?：:；;\n]{0,15}|"
    r"[^，,。！？!?：:；;\n]{1,18}?(?:先不(?:说|聊|谈)(?:了)?|先不管(?:了)?|先暂停|先放(?:在)?一边|到此为止))"
    r"[，,。！!：:；;\s]+(?P<request>.+)$"
)
_FOLLOWUP = re.compile(
    r"前文|上文|原先|接着|刚刚|你(?:说|提|列|选|推荐|刚|前面)|前者|后者|同样|同一|那[里儿边天两张位家几本段些款]|"
    r"这[两几些项条段]|刚定|照着|照上|按原|改成|换成|上一个|上边|以上|继续|沿用|那个|同名|"
    r"还(?:记得|剩|缺)|还[是用按]|原定|其中|照刚|[他她](?:的|们)|(?:第一|第二|最后)(?:班|位|名|件|家)|"
    r"再(?:写|算|说|念)(?:一遍|一次)|重复一遍|那[一二三四五六七八九十]|老地方|同一个|该选谁|原价|"
    r"^(?:请问|告诉我|帮我算算)?(?:总共|一共|合计|加起来|究竟|到底)?(?:花了多少|多少钱|几点出发|哪个合适|谁负责|地址在哪)"
)
_STANDING = re.compile(
    r"(?:接下来|从现在起|之后|以后|后面|这次对话|整个对话|每次|无论|不管).{0,18}"
    r"(?:一律|始终|一直|都(?:要|得|用|叫|按|只)|只(?:能|用)|请用|回答.{0,5}用)|记住我的偏好"
)

_FACT_QUERY = re.compile(
    r"^(?:请(?:问|你)?|麻烦你?|(?:你)?(?:能不能|能否|可以|能))?(?:帮我|给我)?(?:简单|简要)?"
    r"(?:(?:介绍(?:一下|下)?|解释(?:一下|下)?|说(?:一下|下|说)|讲(?:一下|下|讲)|对比(?:一下|下)?|什么是)(?P<intro>.+?)"
    r"|(?P<topic>.+?)(?:是什么|在哪里|在哪儿|在哪个城市|有什么区别|的区别))(?:呢|吗)?[。？?！!]?$"
)
_BARE_TOPIC_SWITCH = re.compile(
    r"^(?:(?:好的?|嗯|行|停一下|等一下)[，,。！!\s]*)?(?:我们|咱们|我)?(?:想|来|可以)?换(?:一?个|下)话题(?:吧)?[。！!？?]?$"
)
_CONTEXT_SUBJECT = re.compile(
    r"这|那|[我你他她它]|上[述文]|前[述者]|后者|刚才|所谓|该(?:校|项目|方案|公司|词)|"
    r"^(?:学校|大学|项目|方案|活动|产品|会议|联系人|地址|地点|时间|日期|"
    r"名字|名称|主题|结果|答案|原因|区别|意思)(?:的.*)?$"
)


def standalone_request(text: str) -> str | None:
    """Detach a new self-contained request only after an explicit topic change."""
    switch = TOPIC_BREAK.match(text.strip())
    if switch:
        request = switch["request"].strip()
        if len(request) >= 6 and not REFERS_BACK.search(request):
            return request
    return None


# A complete new request must supply its own object. Be conservative with
# references, user preferences and ambiguous follow-ups. No second model load.
_DIRECT_REQUEST = re.compile(
    r"^(?:请问|请|帮我|麻烦你|能不能|给我)*(?:"
    r"(?:怎么|如何|怎样)(?:做|煮|制作|清洗|清洁|修理|种植|烹饪|安装|使用|保存|画|写|炒|烤|蒸)"
    r"(?:一[个份道碗杯张])?(?P<object>[\w·]{1,18})"
    r"|(?:写|编|拟)(?:一?[首段篇封句条])?(?:关于)?(?P<topic>[\w·]{2,18}?)"
    r"(?:的)?(?:诗歌?|故事|短文|祝福语?|作文|散文|文案|演讲稿|贺词|歌词)"
    r"|(?P<city>[\u4e00-\u9fff]{2,10}?)(?:今天|明天|后天|本周|周末)?(?:的)?"
    r"(?:天气(?:怎么样|如何)?|气温(?:多少度|如何)?|(?:会不会|会|要)?下[雨雪]吗?))"
    r"[？?。！!]*$"
)
_DEPENDENT = re.compile(r"这|那|它|该|以上|上文|你|刚|继续|再|同样|剩下|原|其他|其余|之前|计划|方案|内容|材料|做法|主题|标题|步骤|细节|问题|安排|第二|第一")
_PREFERENCE = re.compile(r"过敏|忌口|不能吃|不吃|只吃|不喜欢|不要用|不能用|只用|只能|必须|偏好|记住|我喜欢|我家有|家里有|只有|只剩|手头有|冰箱里|避免")


def offline_forecast(text: str) -> str | None:
    """No live forecast source is configured in the offline dialogue backend."""
    match = _DIRECT_REQUEST.fullmatch(text.strip())
    if match and match["city"] and re.search(r"今天|明天|后天|周末|本周|现在|实时", text):
        return "我现在离线，查不到实时天气和预报。"
    return None


def _independent_request(history, request):
    match = _DIRECT_REQUEST.fullmatch(request)
    if not match or _DEPENDENT.search(request):
        return False
    subject = next(x for x in match.groups() if x)
    subject = re.sub(r"^(?:今天|明天|后天|周末|本周)", "", subject)
    if not subject or subject in ("一", "个", "字", "菜", "饭", "东西", "文章", "好"):
        return False
    # Compare literal spans only within each turn, never across boundaries.
    width = min(2, len(subject))
    terms = [subject[i:i+width].casefold() for i in range(len(subject)-width+1)]
    for turn in history:
        if turn.role == "user" and _PREFERENCE.search(turn.content):
            return False
        if any(word in turn.content.casefold() for word in terms):
            return False
    return True


def independent_question(history: Sequence[TurnMessage], text: str) -> str | None:
    """Detach an explicit switch or a factual question naming a new subject."""
    if not history:
        return standalone_request(text)
    request = standalone_request(text)
    if request is None:
        switch = _SWITCH.fullmatch(text.strip())
        if switch:
            request = switch["request"].strip()
            # A second switch clause can follow the instruction to leave the old topic.
            next_switch = _SWITCH.fullmatch(request)
            if next_switch:
                request = next_switch["request"].strip()
            if len(request) < 6:
                return None
        else:
            request = text.strip()
            if _BARE_TOPIC_SWITCH.fullmatch(request):
                return request
            fact = _FACT_QUERY.fullmatch(request)
            if not fact:
                if not _independent_request(history, request):
                    return None
            else:
                subject = (fact["intro"] or fact["topic"]).removesuffix("是什么").strip()
                if (not re.fullmatch(r"[\w· ./+#-]{1,32}", subject)
                        or _CONTEXT_SUBJECT.search(subject)
                        or any(subject.casefold() in turn.content.casefold() for turn in history)):
                    return None
    if REFERS_BACK.search(request) or _FOLLOWUP.search(request):
        return None
    if any(turn.role == "user" and _STANDING.search(turn.content) for turn in history):
        return None
    return request


_INVENTORY = re.compile(
    r"(?:(?P<meal>(?:我想|我要|我打算|想)(?:做|准备)(?:一[份顿道]|个)?(?:简单的?)?(?:早饭|午饭|晚饭|早餐|午餐|晚餐|家常菜))[，,。]\s*)?"
    r"(?P<place>家里|冰箱里|手头|手边|厨房里|我|我家|食材)(?:现在|目前)?(?:只有|有|只剩下|剩下|是|[：:])"
    r"(?P<items>[\u4e00-\u9fff、 ]{3,50})[。！!]?"
)
_EXCLUDE_INGREDIENTS = re.compile(
    r"(?:我)?(?:不想用|不想放|不放|不用|不要放|别放|去掉)(?P<drop>[\u4e00-\u9fff、]{1,18})[，,。]\s*"
    r"(?:还是|就)?(?:只用|用)?(?:剩下|其余|其他)的?(?:(?P<count>[一二两三四五六七八1-8])[种样]|食材|原料)?[，,。]?\s*"
    r"(?:请)?(?:给(?:我)?(?:一个|个|一种|一份)?(?:简短|简单)?(?:的)?(?:做法|食谱)|"
    r"(?:简短|简单)?(?:说说|说下|说一下)?怎么做)[。？?!！]?"
)
_COOKING_FOLLOWUP = re.compile(
    r"(?:请)?(?:告诉我|说说|讲讲)?(?:做)?(?:这道菜|这碗面|这碗汤|这顿饭|这盘菜|它)?(?:的)?(?:步骤|做法|怎么做)[。？?!！]?"
)


def remaining_ingredient_request(history: Sequence[TurnMessage], text: str, *, concise=False) -> str | None:
    """Build a positive pantry list for an explicit omission; leave the recipe to the model."""
    edit = _EXCLUDE_INGREDIENTS.fullmatch(text.strip())
    if not edit or not 1 <= len(history) <= 4:
        return None
    users = [turn.content.strip() for turn in history if turn.role == "user"]
    if not 1 <= len(users) <= 2 or (len(users) == 2 and not _COOKING_FOLLOWUP.fullmatch(users[1])):
        return None
    source = _INVENTORY.fullmatch(users[0])
    if not source or re.search(r"不|没|或|还|可能|如果|另外|再买|少放|过敏|必须|限时|低盐|[的也要请只]", source["items"]):
        return None
    if (not source["meal"] and source["place"] not in ("食材", "冰箱里", "厨房里")
            and not re.search(r"食谱|食材|这道菜|这碗[面汤]|这顿饭|这盘菜", "".join(users[1:]) + text)):
        return None
    items = [i.strip() for i in re.split(r"、|以及|和|与", source["items"])]
    excluded = re.split(r"[、]|以及|和|与", edit["drop"])
    if (not 2 <= len(items) <= 8 or len(set(items)) != len(items)
            or not all(re.fullmatch(r"[\u4e00-\u9fff]{1,8}", item) for item in items)
            or not set(excluded).issubset(items)):
        return None
    remaining = [item for item in items if item not in excluded]
    count = edit["count"]
    if not remaining or any(drop in item or item in drop for item in remaining for drop in excluded):
        return None
    if count and int(count.translate(str.maketrans("一二两三四五六七八", "122345678"))) != len(remaining):
        return None
    purpose = (source["meal"] + "。" if source["meal"] else "")
    if len(users) == 2:
        purpose += users[1].rstrip("。！？!?") + "。"
    if concise:
        return purpose + "只用" + "、".join(remaining) + "，怎么做一道简单的家常菜？"
    return purpose + "只用" + "、".join(remaining) + "。用一句话从动手讲到做好，热菜讲清怎么做熟。直接说步骤，省略开头和食材清单。"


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
