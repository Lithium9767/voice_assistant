"""Present a short playback transcript as evidence for a follow-up question."""
import re
from collections.abc import Callable, Iterable, Iterator

REFERENCE = re.compile(r"刚才.{0,10}(?:你说|你给|你列|你提|答复)|你的(?:建议|方案|上一句)|你刚才|沿用.{0,4}规则|上一句|原话|"
                       r"前者|后者|第[一二三四五六七八九十两\d]+(?:个|条|种|项)|最后(?:一个|一条|一种)|你推荐")
TASK = re.compile(r"缺|没.{0,6}(?:测|查|定|记|印|看|给|统计)|不知道|需要.{0,4}依据|先核对|先核实|不能确定|"
                  r"哪些|哪项|哪个|哪一|选哪|符合|合格|限定|只说|只给|只要.{0,3}(?:名称|名字)|都报|几个候选|"
                  r"同时.{0,8}(?:又|还|要|必须)|根据.{0,8}(?:记录|条件|规则)")
SHORT = re.compile(r"只(?:说|报|给|答|回答|输出)(?:一个|出|我)?(?:名字|名称|型号|术语|译文|位置|结果|地点|词|答案)")
TERM_ONLY = re.compile(r"只(?:说|报|给|答|回答|输出)(?:一个|出)?(?:术语|名称|名字|词)(?:[，,:：。；;]|就好|即可|$)")
TERM_ANSWER = re.compile(r"(?:叫(?:做|作)?|称(?:为|作)|(?:名称|名字|术语)是)\s*[“「\"]?([\w·-]{1,14})[”」\"]?[。！.!]?\s*$")


def term_stream(chunks: Iterable[str], cancelled: Callable[[], bool]) -> Iterator[str]:
    """For a one-term answer only, release the extracted term or the original wording."""
    iterator = iter(chunks)
    try:
        reply = "".join(iterator).strip()
    finally:
        close = getattr(iterator, "close", None)
        if close:
            close()
    if reply and not cancelled():
        match = TERM_ANSWER.search(reply)
        if match and not re.search(r"可能|也许|不是|不叫|无法|不确定|或|也叫|有时|大概|我猜|好像|似乎", reply):
            yield match[1] + "。"
        else:
            yield reply

def record_messages(messages: list[dict[str, str]], question: str) -> list[dict[str, str]]:
    """Keep complete short histories; factor output instructions away from the evidence."""
    if len(messages) < 4:
        return messages
    if (not TASK.search(question) or "\n" in question
            or messages[-1]["content"].startswith("（刚才我打断了你的回答。）")):
        return messages
    # Earlier assistant suggestions are available when the user explicitly refers
    # to them; speculative earlier values do not become user-confirmed facts.
    needs_assistant = bool(REFERENCE.search(question))
    history = [m for m in messages[1:-1] if m["role"] == "user" or needs_assistant]
    if not history or sum(len(m["content"]) for m in history) + len(question) > 555:
        return messages
    evidence = "\n".join(("用户：" if m["role"] == "user" else "助手当时说：") + m["content"] for m in history)
    rules = ("只输出名称、术语或结果，不复述问题。" if SHORT.search(question) else
             "有多项同时符合就列全；证据不够只问缺失的信息。")
    return [
        {"role":"system", "content":"你是中文语音助手。依据用户实际给过的资料回答最新问题，直接用一两句中文口语。"},
        {"role":"user", "content":f"对话记录：\n{evidence}\n最新问题：{question}\n{rules}"},
    ]
