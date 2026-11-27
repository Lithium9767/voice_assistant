"""本地 Qwen 流式对话，输出可直接送入分句器的中文口语。"""

from __future__ import annotations

import re
import threading
from typing import Iterator, Sequence

from llama_cpp import Llama

from core.interfaces import Dialogue, TurnMessage
from .attribute_choice import attribute_choice_reply
from .clarifying_question import clarifying_question
from .context_view import record_messages, term_stream, TERM_ONLY
from .exact_edit import CLOCK, DAY, exact_edit_reply
from .literal_tasks import quantity_reply, verbatim_reply
from .missing_facts import missing_fact_reply
from .ordered_choice import exact_choice_reply
from .record_lookup import record_lookup
from .spoken_math import exact_math_reply
from .turn_guidance import evidence_request, standalone_request, translation_source, turn_guidance

DEFAULT_SYSTEM_PROMPT = (
    "你是中文语音助手。只回答用户最新的请求。改口时以新要求为准，保留其余已知细节；"
    "没有说过的信息不要猜。直接给出一两句可以朗读的最终答复。"
)
INTERRUPTED_MARKERS = ("【尚未出声即被用户打断】", "【被用户打断】")
_TIME_CHANGE = re.compile(rf"(?:改|调|换|推迟|延后|提前|挪)(?:成|至|为|到|在)?\s*(?:{DAY}|{CLOCK})")
_KEEP_OTHERS = re.compile(r"(?:其[余他它]|别的)(?:内容|要求|条件)?(?:都)?(?:保持)?(?:不变|照旧)")
_EMOJI = re.compile(r"[\U0001f1e6-\U0001f1ff\U0001f300-\U0001faff\u2600-\u27bf\ufe0e\ufe0f\u200d]")
_COPYABLE = re.compile(
    r"(?<![A-Za-z0-9])[A-Za-z][A-Za-z0-9_-]{1,24}(?![A-Za-z0-9])"
    r"|(?:每(?:人|位|组|队|桌|箱)[\u4e00-\u9fff]{0,3}?)?"
    r"[零〇一二两三四五六七八九十百千万0-9]+(?:\.\d+)?(?:份|条|张|册|本|套|件|箱|台|页|段|句|封|瓶|包)"
)


def _unchanged_details(history: Sequence[TurnMessage], text: str) -> list[str]:
    """Find exact strings worth copying when the user changes only a time."""
    if not _KEEP_OTHERS.search(text) or not _TIME_CHANGE.search(text) or _COPYABLE.search(text):
        return []
    details: dict[str, None] = {}
    for turn in [m for m in history[-6:] if m.role == "user"][-2:]:
        if re.search(r"换个话题|另一个问题|先不说这个", turn.content):
            details.clear()
        for clause in re.split(r"[。！？；，,;]", turn.content):
            if re.search(r"不要|不用|不必|可能|或者|还是用|取消|暂定|如果", clause):
                continue
            for match in _COPYABLE.finditer(clause):
                details[match.group()] = None
    return list(details)[:6]


def _visible_chunks(deltas: Iterator[str]) -> Iterator[str]:
    """Hide a model reasoning block even when the tag spans native token deltas."""
    tag = "<think>"
    pending = ""
    for delta in deltas:
        pending += delta
        while pending:
            if "<" not in pending:
                if tag == "<think>":
                    yield pending
                pending = ""
                break
            index = pending.find(tag)
            if index >= 0:
                if tag == "<think>" and index:
                    yield pending[:index]
                pending = pending[index + len(tag):]
                tag = "</think>" if tag == "<think>" else "<think>"
                continue
            # Retain only a suffix that might still grow into a tag.
            keep = next((n for n in range(min(len(tag) - 1, len(pending)), 0, -1)
                         if tag.startswith(pending[-n:])), 0)
            cut = len(pending) - keep
            if tag == "<think>" and cut:
                yield pending[:cut]
            pending = pending[cut:]
            break
    if tag == "<think>" and pending:
        yield pending


def _plain_chunks(deltas: Iterator[str]) -> Iterator[str]:
    """保留链接标题和普通数字，移除 Markdown 排版与链接地址。"""
    at_line_start = True
    prefix = ""
    in_label = after_label = False
    url_depth = 0
    for delta in _visible_chunks(deltas):
        output = []
        for char in _EMOJI.sub("", delta):
            if url_depth:
                url_depth += (char == "(") - (char == ")")
                continue
            if after_label:
                after_label = False
                if char == "(":
                    url_depth = 1
                    continue
            if char == "[":
                in_label = True
                continue
            if char == "]" and in_label:
                in_label = False
                after_label = True
                continue
            if char in "\r\n":
                output.append(prefix + " ")
                prefix = ""
                at_line_start = True
                continue
            if char in "*`_~":
                continue
            if at_line_start:
                if char.isspace():
                    if prefix.isdigit():
                        output.append(prefix + " ")
                    prefix = ""
                    continue
                if not prefix and char in "#>•":
                    continue
                if prefix.isdigit() and char in "、)）":
                    prefix = ""
                    continue
                if re.fullmatch(r"[-+]|[0-9]{1,3}\.?", prefix + char):
                    prefix += char
                    continue
                at_line_start = False
                output.append(prefix)
                prefix = ""
            output.append(char)
        if output:
            yield "".join(output)
    if prefix:
        yield prefix


def _spoken_chunks(deltas: Iterator[str]) -> Iterator[str]:
    """第二句结束即停止取词，跨块识别中文、英文句末和小数点。"""
    sentences = 0
    at_end = after_digit = pending_period = False
    for chunk in _plain_chunks(deltas):
        for index, char in enumerate(chunk):
            if pending_period:
                pending_period = False
                if not char.isdigit() and not at_end:
                    sentences += 1
                    at_end = True
                    if sentences == 2:
                        if index:
                            yield chunk[:index]
                        return
            if char == "." and after_digit:
                pending_period = True
            elif char in "。？！?!.":
                if not at_end:
                    sentences += 1
                    at_end = True
                    if sentences == 2:
                        yield chunk[:index + 1]
                        return
            elif not char.isspace():
                at_end = False
            after_digit = char.isdigit()
        yield chunk


class LocalLlamaDialogue(Dialogue):
    def __init__(
        self,
        model_path: str,
        *,
        n_ctx: int = 1024,
        n_threads: int = 4,
        n_batch: int = 128,
        max_tokens: int = 80,
        temperature: float = 0.0,
        top_p: float = 0.9,
        repeat_penalty: float = 1.02,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        warmup: bool = True,
    ):
        self._llm = Llama(
            model_path=model_path,
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_batch=n_batch,
            verbose=False,
        )
        metadata = getattr(self._llm, "metadata", {})
        if metadata.get("general.architecture") == "qwen3":
            # Apply the model publisher's non-thinking branch before decoding the first token.
            from llama_cpp.llama_chat_format import Jinja2ChatFormatter

            template = metadata["tokenizer.chat_template"]
            self._llm.chat_handler = Jinja2ChatFormatter(
                template="{% set enable_thinking = false %}" + template,
                bos_token="", eos_token="<|im_end|>", stop_token_ids=[self._llm.token_eos()],
            ).to_chat_handler()
        self.max_tokens = max_tokens
        self.temperature = temperature
        self.top_p = top_p
        self.repeat_penalty = repeat_penalty
        self.system_prompt = system_prompt
        self._cancel = threading.Event()
        self._state_lock = threading.Lock()
        self._model_lock = threading.Lock()
        self._open_stream = None
        if warmup:
            self.warmup()

    def warmup(self) -> None:
        """预热系统提示词 KV Cache，压低首轮 TTFT。"""
        with self._model_lock:
            self._llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": "你好"},
                ],
                max_tokens=1,
                temperature=0.0,
            )

    def _begin_turn(self) -> threading.Event:
        cancelled = threading.Event()
        with self._state_lock:
            self._cancel.set()
            self._cancel = cancelled
        return cancelled

    def _fixed_reply(self, text: str, cancelled: threading.Event) -> Iterator[str]:
        with self._model_lock:
            if cancelled.is_set():
                return
            if self._open_stream is not None:
                self._open_stream.close()
                self._open_stream = None
        if not cancelled.is_set():
            yield text

    def stream_grounded(
        self, history: Sequence[TurnMessage], text: str, reference: str
    ) -> Iterator[str]:
        """将调用方提供的参考答案转为口语，先校验事实再交给 TTS。"""
        if not reference.strip():
            return self.stream(history, text)
        from .grounded_answer import grounded_messages, ready_to_speak, verified_stream

        cancelled = self._begin_turn()
        spoken = ready_to_speak(reference)
        if spoken is not None:
            return self._fixed_reply(spoken, cancelled)
        candidate = self._generate(grounded_messages(text, reference), cancelled)
        return verified_stream(candidate, reference, cancelled.is_set)

    def stream(self, history: Sequence[TurnMessage], text: str) -> Iterator[str]:
        cancelled = self._begin_turn()
        fresh = standalone_request(text)
        if fresh is not None:
            history, text = (), fresh
        exact = (verbatim_reply(text) or missing_fact_reply(history, text) or clarifying_question(text) or quantity_reply(history, text)
                 or exact_math_reply(history, text) or exact_edit_reply(history, text)
                 or attribute_choice_reply(history, text) or record_lookup(history, text) or exact_choice_reply(history, text))
        if exact is not None:
            return self._fixed_reply(exact, cancelled)
        source = translation_source(text)
        if source is not None:
            return self._generate([{"role": "system", "content": "请把用户的英文直接翻译成自然的中文。只输出译文。"},
                                   {"role": "user", "content": source}], cancelled)
        evidence = evidence_request(history, text)
        if evidence is not None:
            return self._generate([{"role": "system", "content": self.system_prompt},
                                   {"role": "user", "content": evidence}], cancelled)
        user_question = text
        details = _unchanged_details(history, text)
        guidance = turn_guidance(history, text)
        if details:
            text += "\n成稿中请保留这些已知细节：" + "、".join(details) + "。"
        if guidance:
            text += "\n" + guidance
        messages = [{"role": "system", "content": self.system_prompt}]
        interrupted = False
        for msg in [*history[-6:], TurnMessage("user", text)]:
            content = msg.content
            if msg.role == "assistant":
                interrupted = msg.interrupted or content.endswith(INTERRUPTED_MARKERS)
                for marker in INTERRUPTED_MARKERS:
                    content = content.removesuffix(marker)
                if not content:
                    continue
            elif msg.role == "user" and interrupted:
                # Keep playback metadata out of the assistant's examples of what to say.
                content = "（刚才我打断了你的回答。）" + content
                interrupted = False
            messages.append({"role": msg.role, "content": content})
        if self.system_prompt == DEFAULT_SYSTEM_PROMPT:
            messages = record_messages(messages, user_question)
        candidate = self._generate(messages, cancelled)
        return term_stream(candidate, cancelled.is_set) if TERM_ONLY.search(user_question) else candidate

    def _fit_context(self, messages: list[dict[str, str]]) -> list[dict[str, str]] | None:
        """给 Qwen ChatML 边界和回答预留空间，超长时优先移除整轮旧对话。"""
        context = self._llm.n_ctx()
        budget = context - min(max(1, self.max_tokens), max(1, context // 4)) - 8
        contents = [msg["content"].encode("utf-8") for msg in messages]
        # Bytes upper-bound the BPE token count. Most spoken turns need no extra tokenization.
        if sum(len(value) + 8 for value in contents) <= budget:
            return messages
        costs = [len(self._llm.tokenize(value, add_bos=False)) + 8 for value in contents]
        start = 1
        total = sum(costs)
        while total > budget and start < len(messages) - 1:
            total -= costs[start]
            start += 1
            while start < len(messages) - 1 and messages[start]["role"] != "user":
                total -= costs[start]
                start += 1
        if total > budget:
            return None
        return [messages[0], *messages[start:]]

    def _generate(self, messages: list[dict[str, str]], cancelled: threading.Event) -> Iterator[str]:
        with self._model_lock:
            if cancelled.is_set():
                return
            # A consumer may keep a cancelled generator suspended at its last yield.
            if self._open_stream is not None:
                self._open_stream.close()
            messages = self._fit_context(messages)
            raw = None
            if messages is not None:
                raw = self._llm.create_chat_completion(
                    messages=messages,
                    max_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    repeat_penalty=self.repeat_penalty,
                    stop=list(INTERRUPTED_MARKERS),
                    stream=True,
                )
            self._open_stream = raw
        if raw is None:
            if not cancelled.is_set():
                yield "这句话有点长，请把最想问的部分再说一遍。"
            return

        def deltas() -> Iterator[str]:
            while not cancelled.is_set():
                with self._model_lock:
                    if cancelled.is_set():
                        break
                    chunk = next(raw, None)
                if chunk is None or cancelled.is_set():
                    break
                delta = chunk["choices"][0]["delta"].get("content", "")
                if delta:
                    yield delta

        try:
            for chunk in _spoken_chunks(deltas()):
                if cancelled.is_set():
                    break
                yield chunk
        finally:
            with self._model_lock:
                if self._open_stream is raw:
                    raw.close()
                    self._open_stream = None

    def cancel(self) -> None:
        with self._state_lock:
            self._cancel.set()
