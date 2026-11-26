"""成员 3：100% 离线运行在树莓派上的本地流式对话引擎（llama.cpp + Qwen2.5-0.5B-Instruct）。

特点：
- 精简系统提示词 + 启动预热，显著压低首字延迟（TTFT）；
- 开启 repeat_penalty=1.18，彻底修复 0.5B 小模型复读问题；
- 原生保留【被用户打断】截断历史，支持中途立刻 cancel() 停止生成。
"""

from __future__ import annotations

import threading
from typing import Iterator, Sequence

from llama_cpp import Llama

from core.interfaces import Dialogue, TurnMessage

DEFAULT_SYSTEM_PROMPT = (
    "你是树莓派本地中文语音助手，用简洁口语化中文回答，每次1到2句话。"
    "若历史含【被用户打断】，直接回应新问题，不要重复旧内容。"
)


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
        self._lock = threading.Lock()
        if warmup:
            self.warmup()

    def warmup(self) -> None:
        """预热系统提示词 KV Cache，压低首轮 TTFT。"""
        with self._lock:
            self._llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": "你好"},
                ],
                max_tokens=1,
                temperature=0.0,
            )

    def stream(self, history: Sequence[TurnMessage], text: str) -> Iterator[str]:
        self._cancel.clear()
        messages = [{"role": "system", "content": self.system_prompt}]
        # 保留最近 6 条历史，控制上下文长度以压低树莓派 prefill 延迟
        for msg in history[-6:]:
            messages.append({"role": msg.role, "content": msg.content})
        messages.append({"role": "user", "content": text})

        with self._lock:
            stream = self._llm.create_chat_completion(
                messages=messages,
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                top_p=self.top_p,
                repeat_penalty=self.repeat_penalty,
                stream=True,
            )
            for chunk in stream:
                if self._cancel.is_set():
                    break
                delta = chunk["choices"][0]["delta"].get("content", "")
                if delta:
                    yield delta

    def cancel(self) -> None:
        self._cancel.set()
