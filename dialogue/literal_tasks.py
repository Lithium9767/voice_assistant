"""Read an explicitly supplied utterance and solve small, unit-checked quantities."""

from __future__ import annotations

import re
import unicodedata
from typing import Sequence

from core.interfaces import TurnMessage
from .measure_totals import measure_total
from .spoken_math import NUMBER, _number, _quantity

# Preserve the body exactly, including punctuation, leading zeroes and whitespace.
READ = re.compile(
    r"(?:^|[，,。；;！!]\s*)(?:(?:就|只|直接|麻烦|请|帮我|替我|给我|你|再)\s*)*"
    r"(?:把(?:下面|以下|引号里|冒号后|它|这条|这一段|这句|这段)(?:的)?(?:这|那)?(?:句|句话|段|段话|话|原话|原文|内容|文字)?)?"
    r"(?:(?:原样|原封不动地?|照着|(?:按|照)(?:原话|原文|原样|文字)|逐字|一字(?:不差|不改|不漏)地?|逐字逐句地?|原原本本地?|直接)\s*)?"
    r"(?:说|念|读|复述|朗读|照念|照读|转述)(?:出来|出|给我听|一遍|一下)?"
    r"(?:(?:下面|以下|这里|这)(?:这|的|一)?(?:行|句|句话|段|段话|原文|原话|内容|文字)"
    r"|一(?:句|条)(?:[\u4e00-\u9fff]{0,5}(?:提示|提醒|通知))?)?"
    r"(?:[，,]\s*(?:不用|不要|无需)(?:解释|改字|改词|改动|补充))?"
    r"\s*(?:[：:]\s*|(?=[“「『\"]))"
)
OPEN_CLOSE = {"“": "”", "‘": "’", "「": "」", "『": "』", '"': '"'}
READ_TAIL = re.compile(r"[，,。；;!?！？\s]*(?:(?:请|就|只|要|直接|按|照|把|将|原样|原文|原句|逐字|逐个|这句|这段|上面|前面|的|念|读|说|复述|一遍|出来|给我听|不要改字|不要改动|不用解释|不要解释)+[。！!？?\s]*)?")
EXAMPLE = re.compile(r"例如|比如|举例|假设|假如|如果|示例|翻译|翻成|改写|润色|解释一下|别人说|他[说问]|她[说问]|不要(?:照读|照念|原样)|别(?:照读|照念)")
META_TAIL = re.compile(r"[，,。；;]\s*(?:然后|接着|再帮我|并且|最后请|同时请|请再|你再|不要照读|不要复述|语气|用.{1,6}(?:语气|口吻))")
LABEL = re.compile(r"(?:^|[，,。；;]\s*)(?:原句|原文|原话|内容|台词|句子|通知|留言|口令|号码|编号|标牌)(?:的内容)?(?:是|为|写着|如下)?\s*[：:]?\s*$")
SPELL = re.compile(r"(?:^|[，,。])(?:标牌|门牌|编号|代号|口令|号码|代码)(?:是|为|写着)\s*(?:字母)?\s*"
                   r"(?P<symbols>[A-Za-z0-9零〇一二三四五六七八九](?:\s*[、，,]\s*[A-Za-z0-9零〇一二三四五六七八九]){1,15})"
                   r"[。；，;,]\s*(?:请|就这样|照着|原样|帮我|按顺序|把它|直接)*(?:逐个|一个个|逐字)(?:念|读|说)(?:出来|一遍|给我听)?"
                   r"(?:[，,](?:不要|别)(?:把)?(?:零|字母|任何一位)(?:省掉|漏掉|省略))?[。！!]?$")


def _body(payload: str) -> str | None:
    payload = payload.strip()
    if not payload or len(payload) > 220 or any(c in payload for c in ("\n", "\r", "**", "\x00", "【被用户打断】", "【尚未出声即被用户打断】", chr(96))):
        return None
    closer = OPEN_CLOSE.get(payload[0])
    if closer:
        end = payload.find(closer, 1)
        if end <= 1 or not READ_TAIL.fullmatch(payload[end + 1:]):
            return None
        payload = payload[1:end]
    elif (any(payload.count(left) != payload.count(right) for left, right in OPEN_CLOSE.items() if left != right)
          or META_TAIL.search(payload)):
        return None
    return payload if payload.strip() and len(re.findall(r"[。！？!?]+", payload)) <= 2 else None


def verbatim_reply(text: str) -> str | None:
    text = text.strip()
    if not text or len(text) > 400:
        return None
    command = READ.search(text)
    if command and not EXAMPLE.search(text[:command.start()]):
        return _body(text[command.end():])
    spelling = SPELL.search(text)
    if spelling and not EXAMPLE.search(text[:spelling.start()]):
        return spelling["symbols"] + "。"
    # A labelled quotation followed by an explicit request to read it back.
    for pos, ch in enumerate(text[:160]):
        if ch not in OPEN_CLOSE or not LABEL.search(text[:pos]) or EXAMPLE.search(text[:pos]):
            continue
        end = text.find(OPEN_CLOSE[ch], pos + 1)
        if end > pos and re.search(r"(?:读|说|念|复述)", text[end + 1:]):
            return _body(text[pos:])
    return None


CONTAINER = r"箱|盒|袋|包|筐|桶|捆|盘|篮|罐|瓶|本|册|组"
ITEM = r"片|块|支|枝|张|枚|颗|个|只|粒|件|瓶|本|条|根|包|袋|份|斤|克|毫升|升|页|盒|罐|台|卷|套|册|束|米|副|双|封|次"
DISTANCE = {"公里": 1000, "千米": 1000, "公尺": 1, "米": 1}
TIME = {"天": 86400, "小时": 3600, "分钟": 60, "秒钟": 1, "秒": 1}
BOUND = re.compile(r"如果|假如|可能|大约|大概|左右|至少|至多|最多|预计|计划|打算|不确定|不清楚|或者|还是有|分别有|不知道|记不清|不记得|还没数|不够|欠了|比原来|还有别的|换个话题|另一(?:件|批|种)|退回|退货|返还|赠品|打折|找零|(?:没|没有|尚未|还没|未)(?:售|卖|取|送|分出|发出|领|用|花|付|扣)|百分之|[％%]|[负\-]\s*(?=" + NUMBER + r")")
META_MATH = re.compile(r"不要算|不用算|不用计算|别算|别计算|解释|照念|复述|举例|改写|翻译|怎么列式|怎么算|怎么计算|写.{0,3}(?:代码|算式|公式)")
SOLD = r"(?:售出|卖出|卖掉|卖了|卖走|用去|用掉|用完了|取走|拿走|送出|送掉|送走|分掉|分出|领走|消耗|损耗|损坏|破损|打碎|丢失|扣去|扣除|取出|发出|发掉|用了|吃掉|吃了)(?:去|掉|了)?"
RECIPIENT = r"(?:送给|卖给|分给|发给|交给|借给)(?:了)?(?:别组|邻组|另一组|同学|同事|老师|朋友|邻居|大家|客人|顾客|他|她|他们|她们)"
AMOUNT = re.compile(rf"({NUMBER})\s*({ITEM})")
PER = re.compile(rf"每(?:一|个)?({CONTAINER})(?:里|中)?(?:原本|原来|各|有|装有|能装|可以装|可装|放了|装了|装|放|是|放入|分装|含有|含|为)*\s*({NUMBER})\s*({ITEM})")
BOXES = re.compile(rf"({NUMBER})\s*(?:个)?({CONTAINER})")
SPEND = r"(?:花(?:掉|去|费)?|用掉|支出|支付|付出|付|扣除|扣去|减去|买[^，,。；;0-9]{1,8}?花)(?:了)?"
MONEY = re.compile(rf"({NUMBER})(?:块钱|元)")
ASIDE = re.compile(r"(?:写|拟|起草|想|示范|说|教我).{0,12}(?:招呼|文案|话术|开场白|宣传语|怎么说)")


def _premises(history: Sequence[TurnMessage], text: str):
    yield text
    if BOUND.search(text):
        return
    users = [s.content for s in history[-4:] if s.role == "user"]
    if users:
        prior = users[-1]
        if len(users) == 2 and ASIDE.search(prior) and not BOUND.search(prior) and not re.search(NUMBER + rf"(?:{ITEM}|{CONTAINER})", prior):
            prior = users[0]
        if len(prior) <= 240 and not re.search(r"换个话题|取消|说错|更正|[?？]", prior) and not BOUND.search(prior):
            yield unicodedata.normalize("NFKC", prior).replace(" ", "") + "。" + text


def _number_count(text: str) -> int:
    # Ignore conventional filler, which otherwise contributes spurious 一.
    return len(re.findall(NUMBER, re.sub(r"一共|一下|一遍|一盒盒|每一(?=[盒箱袋包组人])", "", text)))


def _inventory(text: str, query: str) -> str | None:
    per = list(PER.finditer(text))
    if len(per) != 1:
        return None
    rate = per[0]
    container, capacity, unit = rate[1], _number(rate[2]), rate[3]
    if capacity <= 0:
        return None
    before, after = text[:rate.start()], text[rate.end():]
    if re.search(r"装满|满几|满多少|可[以]?装几|能装几|能装多少|装订成|完整分成|装成几", query):
        stock = list(AMOUNT.finditer(before))
        if (len(stock) != 1 or stock[0][2] != unit or _number_count(text) != 2
                or not re.search(rf"(?:几|多少)(?:个)?{container}", query)):
            return None
        total = _number(stock[0][1])
        if capacity.denominator != 1 or total.denominator != 1:
            return None
        whole, remainder = divmod(total, capacity)
        return f"能装满{_quantity(whole, container)}，还剩{_quantity(remainder, unit)}。"

    if not re.search(rf"(?:剩|余|一共|总共|现有|还有).{{0,18}}(?:几|多少){unit}", query):
        return None
    counts = list(BOXES.finditer(before))
    losses = list(re.finditer(rf"(?:{SOLD}|{RECIPIENT})({NUMBER})({ITEM})", after))
    if (len(counts) != 1 or counts[0][2] != container or not losses or any(m[2] != unit for m in losses)
            or _number_count(text) != len(losses) + 2):
        return None
    count = _number(counts[0][1])
    remaining = count * capacity - sum(_number(m[1]) for m in losses)
    if count.denominator != 1 or remaining < 0:
        return None
    return "还剩" + _quantity(remaining, unit) + "。"


def _balance(text: str, query: str) -> str | None:
    if not re.search(r"(?:余额|还剩|余下|剩下|剩余|还[有剩]多少[元钱块])", query):
        return None
    amounts = list(MONEY.finditer(text))
    if len(amounts) < 2 or _number_count(text) != len(amounts):
        return None
    if not re.search(r"(?:原[先本来]?有|本[来有]+|起初有|开始有|手[里头]有|一共有|原来是|余额[是为有]?|[带存]了|钱包里?有|预算[是为有]?|原有|我有)$", text[:amounts[0].start()]):
        return None
    prev = amounts[0].end()
    for index, expense in enumerate(amounts[1:]):
        link = text[prev:expense.start()]
        if not re.search(SPEND + r"$", link) and not (index and re.fullmatch(r"[、,，]?(?:和|以及|及|还有)?", link) and link):
            return None
        prev = expense.end()
    balance = _number(amounts[0][1]) - sum(_number(m[1]) for m in amounts[1:])
    return "还剩" + _quantity(balance, "元") + "。" if balance >= 0 else None


def _rate(text: str, query: str) -> str | None:
    units = "|".join(DISTANCE) + "|" + ITEM
    periods = "|".join(TIME)
    target = re.search(rf"每(?:一)?({periods})(?:钟)?(?:能|可|平均|跑|走|骑|前进|行驶|移动|行进|行|通过|游|步行|是|为|传输|传|完成|生产|交付|处理|运送|运|读|看|写|用|打印|发|做|用掉|加工|装)*?(?:多少|几)({units})", query)
    if not target:
        return None
    spans = list(re.finditer(rf"({NUMBER})(?:个)?({periods})", text))
    quantities = [m for m in re.finditer(rf"({NUMBER})({units})", text)
                  if not any(t.start() == m.start() for t in spans)]
    if len(spans) != 1 or len(quantities) != 1 or _number_count(text) != 2:
        return None
    amount = quantities[0]
    source_unit, target_unit = amount[2], target[2]
    if source_unit != target_unit and not (source_unit in DISTANCE and target_unit in DISTANCE):
        return None
    requested = ""
    if target_unit in ("个", "件", "台", "张", "只", "份"):
        # With a generic counter, both object nouns must agree when supplied.
        requested = re.split(r"[。，、！？,.!?；;呢呀啊]", query[target.end():])[0]
        if requested and not text[amount.end():].startswith(requested):
            return None
    duration = _number(spans[0][1]) * TIME[spans[0][2]]
    if duration <= 0 or re.search(r"休息|停留|往返|来回|往回|加速|减速|还要|还需|时限|剩下.{0,5}(?:路|米)", text):
        return None
    rate = _number(amount[1]) * DISTANCE.get(source_unit, 1) * TIME[target[1]] / (duration * DISTANCE.get(target_unit, 1))
    return f"平均每{target[1]}{_quantity(rate, target_unit)}{requested}。"


def quantity_reply(history: Sequence[TurnMessage], text: str) -> str | None:
    if len(text) > 400:
        return None
    query = unicodedata.normalize("NFKC", text).replace(" ", "")
    if not re.search(r"多少|几", query) or BOUND.search(query) or META_MATH.search(query):
        return None
    try:
        measured = measure_total(query)
        if measured is not None:
            return measured
        for premise in _premises(history, query):
            reply = _inventory(premise, query) or _balance(premise, query) or _rate(premise, query)
            if reply is not None:
                return reply
    except (ValueError, ZeroDivisionError):
        return None
    return None


def literal_reply(history: Sequence[TurnMessage], text: str) -> str | None:
    if not text.strip() or len(text) > 400:
        return None
    return verbatim_reply(text.strip()) or quantity_reply(history, text)
