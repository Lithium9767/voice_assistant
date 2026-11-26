"""预滚环形缓冲（对应实践方案第 2.3 节：打断时补回用户开头约 0.8 秒音频）。"""

from __future__ import annotations

from collections import deque
from typing import List

import numpy as np

from core.interfaces import FRAME_MS


class AudioRingBuffer:
    def __init__(self, max_seconds: float = 1.5, frame_ms: int = FRAME_MS):
        self.frame_ms = frame_ms
        max_frames = max(1, int(round(max_seconds * 1000.0 / frame_ms)))
        self._buf: deque[np.ndarray] = deque(maxlen=max_frames)

    def push(self, frame: np.ndarray) -> None:
        self._buf.append(frame.copy())

    def preroll(self, seconds: float = 0.8) -> List[np.ndarray]:
        """返回最近 seconds 秒的音频帧列表（按时间先后排序）。"""
        n_frames = max(1, int(round(seconds * 1000.0 / self.frame_ms)))
        items = list(self._buf)
        return items[-n_frames:]

    def clear(self) -> None:
        self._buf.clear()
