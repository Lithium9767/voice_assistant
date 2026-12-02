"""本地 Qwen 流式对话，输出可直接送入分句器的中文口语。"""

from __future__ import annotations

import re
import threading
from typing import Iterator, Sequence

from llama_cpp import Llama

from core.interfaces import Dialogue, TurnMessage
from .context_view import record_messages, term_stream, TERM_ONLY
from .exact_edit import CLOCK, DAY
from .explicit_reply import explicit_reply
from .profiles import SMALL_MODEL_PROMPT
from .spoken_output import INTERRUPTED_MARKERS, _spoken_chunks
from .turn_guidance import (
    evidence_request, independent_question, remaining_ingredient_request,
    standalone_request, translation_source, turn_guidance,
)

DEFAULT_SYSTEM_PROMPT = (
    "你是中文语音助手。只回答用户最新的请求。改口时以新要求为准，保留其余已知细节；"
    "没有说过的信息不要猜。直接给出一两句可以朗读的最终答复。"
)
_TIME_CHANGE = re.compile(rf"(?:改|调|换|推迟|延后|提前|挪)(?:成|至|为|到|在)?\s*(?:{DAY}|{CLOCK})")
_KEEP_OTHERS = re.compile(r"(?:其[余他它]|别的)(?:内容|要求|条件)?(?:都)?(?:保持)?(?:不变|照旧)")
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
        self._light_qwen = (metadata.get("general.architecture") == "qwen2"
                            and bool(re.search(r"\bqwen2(?:\.5)?[- _]0\.5b\b", metadata.get("general.name", ""), re.I)))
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
        fresh = independent_question(history, text) if self._light_qwen else standalone_request(text)
        if fresh is not None:
            history, text = (), fresh
        exact = explicit_reply(history, text)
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
        if self._light_qwen and self.system_prompt in (DEFAULT_SYSTEM_PROMPT, SMALL_MODEL_PROMPT):
            recipe = remaining_ingredient_request(history, text)
            if recipe is not None:
                return self._generate([
                    {"role": "system", "content": "用一两句中文回答用户最后的问题。照用户确认的事实说，缺什么就问什么。"},
                    {"role": "user", "content": recipe},
                ], cancelled)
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
