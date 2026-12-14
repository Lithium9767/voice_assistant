"""Run a local GGUF with a private, CPU-only llama.cpp server and stream speech-ready text."""

from __future__ import annotations

from collections.abc import Iterator, Sequence
from contextlib import closing, contextmanager, suppress
import http.client
import json
from pathlib import Path
import secrets
import socket
import subprocess
from tempfile import TemporaryDirectory
import threading
import time

from core.interfaces import Dialogue, TurnMessage
from .confirmed_edits import updated_reply
from .explicit_reply import explicit_reply
from .grounded_answer import grounded_messages, ready_to_speak, verified_stream
from .spoken_output import INTERRUPTED_MARKERS, _spoken_chunks
from .turn_guidance import (
    independent_question, offline_forecast, remaining_ingredient_request, standalone_request,
)

SYSTEM_PROMPT = (
    "你是中文口语助手，直接回答用户最后一次发言。参考对话里的具体资料，"
    "助手之前的提议或猜测必须经用户确认才能当事实。用户改口时只更新改动的部分。"
    "如果满足条件的答案不止一个，就按用户的要求给全。确实缺少关键事实时，问清具体缺什么。"
    "有足够资料就直接作答，遵守用户要求的措辞，只说一两句可以朗读的最终回复。"
)
LIVE_SYSTEM_PROMPT = "用一两句口语回答，不分点，以最新确认信息为准，缺资料先问。"


def _messages(history: Sequence[TurnMessage], text: str, *, prompt_budget: int,
              live: bool = False) -> list[dict[str, str]]:
    system_prompt = LIVE_SYSTEM_PROMPT if live else SYSTEM_PROMPT
    if live:
        # Count user turns, since an interrupted turn need not have an assistant reply.
        user_positions = [i for i, turn in enumerate(history) if turn.role == "user"]
        recent = user_positions[-2:]
        history = history[recent[0]:] if recent else ()
    # Keep short exchanges beyond the last three when the context has room.
    # Character counts are a cheap estimate; the server applies its tokenizer
    # and _generate retries by whole turns on an actual context overflow.
    remaining = prompt_budget - len(system_prompt) - len(text) - 32
    start = len(history)
    while start:
        cost = len(history[start - 1].content) + 16
        if cost > remaining and (live or len(history) - start >= 6):
            break
        remaining -= cost
        start -= 1
    while 0 < start < len(history) and history[start].role == "assistant":
        start += 1

    result = [{"role": "system", "content": system_prompt}]
    interrupted = False
    for turn in [*history[start:], TurnMessage("user", text)]:
        content = turn.content
        if turn.role == "assistant":
            interrupted = turn.interrupted or content.endswith(INTERRUPTED_MARKERS)
            for marker in INTERRUPTED_MARKERS:
                content = content.removesuffix(marker)
        elif turn.role == "user" and interrupted:
            content = "（我打断刚才的回答。）" + content
            interrupted = False
        if content.strip():
            result.append({"role": turn.role, "content": content})
    return result


class _ContextExceeded(Exception):
    pass


class NativeDialogue(Dialogue):
    """One active conversation turn using a locally owned server."""

    def __init__(self, port: int, api_key: str, max_tokens: int, *,
                 n_ctx: int = 2048, live_profile: bool = False):
        self._port = port
        self._headers = {"Content-Type": "application/json", "Authorization": "Bearer " + api_key}
        self._max_tokens = max_tokens
        self._prompt_budget = n_ctx - max_tokens
        self._live_profile = live_profile
        self._lock = threading.Lock()
        self._active = threading.Event()
        self._socket = None
        self._closed = False
        self.server_pid: int | None = None

    def _replace_turn(self, *, start=False, close=False):
        with self._lock:
            if start and self._closed:
                raise RuntimeError("本地对话服务已关闭。")
            self._closed |= close
            self._active.set()
            old_socket, self._socket = self._socket, None
            if start:
                self._active = threading.Event()
            event = self._active
        if old_socket is not None:
            # Also wakes a reader blocked on response headers or the next token.
            with suppress(OSError):
                old_socket.shutdown(socket.SHUT_RDWR)
            # HTTPResponse.makefile() holds an extra reference. On Windows a
            # concurrent read can survive shutdown until the peer sends again.
            with suppress(OSError):
                socket.close(old_socket.detach())
        return event

    def cancel(self):
        self._replace_turn()

    def close(self):
        self._replace_turn(close=True)

    def stream(self, history: Sequence[TurnMessage], text: str) -> Iterator[str]:
        stop = self._replace_turn(start=True)
        fresh = independent_question(history, text) if self._live_profile else standalone_request(text)
        if fresh is not None:
            history, text = (), fresh
        exact = explicit_reply(history, text)
        if self._live_profile and not history and exact is None:
            exact = offline_forecast(text)
        if self._live_profile and history and exact is None:
            exact = updated_reply(history, text)
            if exact is None:
                # Use a confirmed positive list rather than repeating a dropped
                # ingredient in the prompt. Keep standing instructions intact.
                recipe = remaining_ingredient_request(history, text, concise=True)
                if recipe:
                    history, text = (), recipe
        if exact is not None:
            return (part for part in (exact,) if not stop.is_set())
        messages = _messages(history, text, prompt_budget=self._prompt_budget, live=self._live_profile)
        return self._generate(messages, stop)

    def stream_grounded(self, history: Sequence[TurnMessage], text: str, reference: str) -> Iterator[str]:
        if not reference.strip():
            return self.stream(history, text)
        stop = self._replace_turn(start=True)
        spoken = ready_to_speak(reference)
        if spoken is not None:
            return (part for part in (spoken,) if not stop.is_set())
        candidate = self._generate(grounded_messages(text, reference), stop)
        return verified_stream(candidate, reference, stop.is_set)

    def _generate(self, messages, stop):
        while not stop.is_set():
            try:
                with closing(self._deltas(messages, stop)) as deltas:
                    for chunk in _spoken_chunks(deltas):
                        if stop.is_set():
                            return
                        yield chunk
                return
            except _ContextExceeded:
                # Retry only server-rejected input, before any text reached the client.
                if len(messages) <= 2:
                    if not stop.is_set():
                        yield "这段话有点长，请把最想问的部分再说一遍。"
                    return
                first = 2
                while first < len(messages) - 1 and messages[first]["role"] != "user":
                    first += 1
                messages = [messages[0], *messages[first:]]

    def raw_completion(self, messages, *, cache_prompt, seed, max_tokens=None, stats=None):
        """Stream actual content events for a fixed chat prompt, bypassing task rules."""
        stop = self._replace_turn(start=True)
        return self._deltas(messages, stop, cache_prompt=cache_prompt, seed=seed,
                            max_tokens=max_tokens, stats=stats)

    def warm_prefix(self, *, timeout: float) -> None:
        """Populate slot zero with the same chat template and system message as a real turn."""
        if timeout <= 0:
            raise TimeoutError("本地模型前缀预热超时。")
        messages = _messages((), "好", prompt_budget=self._prompt_budget, live=self._live_profile)
        stop = self._replace_turn(start=True)
        with closing(self._deltas(messages, stop, cache_prompt=True, max_tokens=1, timeout=timeout)) as deltas:
            for _ in deltas:
                pass

    def _deltas(self, messages, stop, *, max_tokens=None, cache_prompt=None,
                seed=4453, stats=None, timeout=180):
        payload = {
            "messages": messages, "stream": True, "max_tokens": self._max_tokens if max_tokens is None else max_tokens,
            "temperature": 0, "seed": seed, "stop": list(INTERRUPTED_MARKERS),
            "chat_template_kwargs": {"enable_thinking": False},
        }
        if cache_prompt is None and self._live_profile:
            cache_prompt = True
        if cache_prompt is not None:
            payload.update(cache_prompt=cache_prompt, id_slot=0)
        if stats is not None:
            payload["stream_options"] = {"include_usage": True}
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        # HTTPConnection talks directly to the loopback socket, even under an HTTP proxy.
        connection = http.client.HTTPConnection("127.0.0.1", self._port, timeout=timeout)
        sock = None
        try:
            if stop.is_set():
                return
            connection.connect()
            sock = connection.sock
            with self._lock:
                if stop.is_set():
                    return
                self._socket = sock
            connection.request("POST", "/v1/chat/completions", data, self._headers)
            with connection.getresponse() as response:
                if response.status != 200:
                    raw = response.read(8192).decode("utf-8", "replace")
                    if response.status in (400, 413) and (
                        "exceed_context_size" in raw or "exceeds the available context size" in raw
                    ):
                        raise _ContextExceeded
                    raise RuntimeError(f"本地模型返回 HTTP {response.status}：{raw[:500]}")
                for line in response:
                    if stop.is_set():
                        return
                    if not line.startswith(b"data:"):
                        continue
                    value = line[5:].strip()
                    if value == b"[DONE]":
                        return
                    packet = json.loads(value)
                    if packet.get("error"):
                        raise RuntimeError("本地生成中断：" + str(packet["error"])[:500])
                    if stats is not None:
                        for key in ("usage", "timings", "system_fingerprint"):
                            if packet.get(key) is not None:
                                stats[key] = packet[key]
                    for choice in packet.get("choices", []):
                        if stats is not None and choice.get("finish_reason") is not None:
                            stats["finish_reason"] = choice["finish_reason"]
                        text = choice.get("delta", {}).get("content")
                        if text:
                            yield text
                if not stop.is_set():
                    raise ConnectionError("本地模型在回复完成前断开。")
        except (OSError, http.client.HTTPException):
            if not stop.is_set():
                raise
        finally:
            with self._lock:
                if self._socket is sock:
                    self._socket = None
            connection.close()


def _wait_for_model(process, port, headers, alias, deadline):
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError(f"llama-server 已退出（{process.returncode}）。请检查模型及服务器版本。")
        connection = http.client.HTTPConnection("127.0.0.1", port, timeout=2)
        try:
            connection.request("GET", "/v1/models", headers=headers)
            with connection.getresponse() as response:
                if response.status == 200 and any(
                    row.get("id") == alias for row in json.load(response).get("data", [])
                ):
                    return
        except (OSError, http.client.HTTPException, ValueError):
            pass
        finally:
            connection.close()
        time.sleep(.15)
    raise TimeoutError("本地模型加载超时。")


@contextmanager
def open_native_dialogue(model_path, *, executable, n_threads=4, n_threads_batch=None,
                         n_ctx=2048, max_tokens=96, startup_timeout=180, batch_size=None,
                         live_profile=False):
    """Start and own a local llama.cpp b12651-compatible server until the context exits."""
    model = Path(model_path).resolve(strict=True)
    binary = Path(executable).resolve(strict=True)
    if not binary.is_file() or not model.is_file():
        raise ValueError("请提供 GGUF 和 llama-server 可执行文件的路径。")
    if n_threads_batch is None:
        n_threads_batch = n_threads
    if min(n_threads, n_threads_batch, max_tokens) < 1 or n_ctx <= max_tokens + 64 or startup_timeout <= 0:
        raise ValueError("推理线程、加载超时和生成长度应为正数，上下文应能容纳输入及输出。")
    if batch_size is not None and batch_size < 1:
        raise ValueError("batch_size must be positive")
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    alias = "dialogue-" + secrets.token_hex(8)
    key = secrets.token_urlsafe(32)
    with TemporaryDirectory(prefix="voice-dialogue-") as directory:
        key_file = Path(directory) / "key"
        key_file.write_text(key + "\n", encoding="ascii")
        args = [
            str(binary), "-m", str(model), "--offline", "--no-webui",
            "--host", "127.0.0.1", "--port", str(port), "--api-key-file", str(key_file),
            "--alias", alias, "--parallel", "1", "-ngl", "0", "--ctx-size", str(n_ctx),
            "--threads", str(n_threads), "--threads-batch", str(n_threads_batch), "--jinja",
            "--reasoning", "off", "--reasoning-format", "deepseek", "--reasoning-budget", "0",
        ]
        if batch_size is not None:
            args.extend(["--batch-size", str(batch_size)])
        if live_profile:
            args.append("--cache-prompt")
        process = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        service = NativeDialogue(port, key, max_tokens, n_ctx=n_ctx, live_profile=live_profile)
        service.server_pid = process.pid
        try:
            deadline = time.monotonic() + startup_timeout
            _wait_for_model(process, port, service._headers, alias, deadline)
            if live_profile:
                service.warm_prefix(timeout=deadline - time.monotonic())
            yield service
        finally:
            service.close()
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()
