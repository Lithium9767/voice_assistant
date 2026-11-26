"""本地 Qwen 流式对话，输出可直接送入分句器的中文口语。"""

from __future__ import annotations

import re
import threading
from typing import Iterator, Sequence

from llama_cpp import Llama

from core.interfaces import Dialogue, TurnMessage

DEFAULT_SYSTEM_PROMPT = (
    "你是中文语音助手。参考前文，按用户最新的要求回答。用一两句口语，不用标题、列表或Markdown。"
)
INTERRUPTED_MARKERS = ("【尚未出声即被用户打断】", "【被用户打断】")


def _plain_chunks(deltas: Iterator[str]) -> Iterator[str]:
    """保留链接标题和普通数字，移除 Markdown 排版与链接地址。"""
    at_line_start = True
    prefix = ""
    in_label = after_label = False
    url_depth = 0
    for delta in deltas:
        output = []
        for char in delta:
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
        temperature: float = 0.6,
        top_p: float = 0.9,
        repeat_penalty: float = 1.18,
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

    def stream(self, history: Sequence[TurnMessage], text: str) -> Iterator[str]:
        cancelled = threading.Event()
        with self._state_lock:
            self._cancel.set()
            self._cancel = cancelled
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
        return self._generate(messages, cancelled)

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
