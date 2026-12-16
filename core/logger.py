"""统一 JSONL 事件日志（对应实践方案第 6 节与第 9 节）。

所有模块通过 logger.event(name, **kv) 写入带高精度单调时钟（t_mono_ms）
与墙钟时间戳（ts）的 JSON 行，供 eval/analyze_logs.py 直接做五段延迟分解。
"""

from __future__ import annotations

import json
import os
import threading
import time
from collections.abc import Callable
from typing import Any


class EventLogger:
    def __init__(self, log_path: str | None = None, echo: bool = False):
        self.log_path = log_path
        self.echo = echo
        self._lock = threading.Lock()
        self._listeners: list[Callable[[dict], None]] = []
        self._t0 = time.perf_counter()
        self._fp = None
        if log_path:
            parent = os.path.dirname(log_path)
            if parent:
                os.makedirs(parent, exist_ok=True)
            self._fp = open(log_path, "a", encoding="utf-8")

    def add_listener(self, listener: Callable[[dict], None]) -> None:
        with self._lock:
            if listener not in self._listeners:
                self._listeners.append(listener)

    def remove_listener(self, listener: Callable[[dict], None]) -> None:
        with self._lock:
            if listener in self._listeners:
                self._listeners.remove(listener)

    def event(self, name: str, **kv: Any) -> dict:
        rec = {
            "event": name,
            "t_mono_ms": round((time.perf_counter() - self._t0) * 1000.0, 3),
            "ts": round(time.time(), 4),
            **kv,
        }
        line = json.dumps(rec, ensure_ascii=False)
        with self._lock:
            if self._fp is not None:
                self._fp.write(line + "\n")
                self._fp.flush()
            if self.echo:
                print(f"[EVENT] {line}")
            listeners = list(self._listeners)
        for listener in listeners:
            try:
                listener(rec)
            except Exception:
                pass
        return rec

    def close(self) -> None:
        with self._lock:
            if self._fp is not None:
                self._fp.close()
                self._fp = None
