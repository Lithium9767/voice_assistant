"""全套离线 Mock 模拟件，让 5 名成员在各自电脑上无需树莓派即可跑通完整链路。"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import dataclass
from typing import Callable, Iterator, List, Optional, Sequence, Tuple

import numpy as np

from core.interfaces import (
    ASR,
    AudioSource,
    BackchannelDecision,
    BackchannelFilter,
    Dialogue,
    FRAME_MS,
    FRAME_SAMPLES,
    Player,
    QA,
    RouteLabel,
    Router,
    SAMPLE_RATE,
    TTS,
    TurnMessage,
    VAD,
    WakeWordDetector,
)


@dataclass
class ScriptedEvent:
    """在脚本化测试中，定义某个时间点开始一段模拟说话（带人声能量与对应文本）。"""
    start_sec: float
    duration_sec: float
    text: str


class ScriptedMockMic(AudioSource):
    """按时间轴生成 20ms 音频帧：有说话时填充高幅值信号，静音时填 0，模拟实时麦克风。"""

    def __init__(self, events: Sequence[ScriptedEvent], total_sec: float, realtime: bool = True):
        self.events = list(events)
        self.total_frames = int(round(total_sec * 1000.0 / FRAME_MS))
        self.realtime = realtime
        self._idx = 0
        self._speech_map: dict[int, str] = {}
        for ev in self.events:
            s = int(round(ev.start_sec * 1000.0 / FRAME_MS))
            e = int(round((ev.start_sec + ev.duration_sec) * 1000.0 / FRAME_MS))
            for f in range(s, e):
                self._speech_map[f] = ev.text

    def read(self) -> Optional[np.ndarray]:
        if self._idx >= self.total_frames:
            return None
        if self.realtime:
            time.sleep(FRAME_MS / 1000.0)
        idx = self._idx
        self._idx += 1
        if idx in self._speech_map:
            # 在帧里编码当前说话段落编号，并用幅值 5000 表示有人声
            frame = np.full(FRAME_SAMPLES, 5000, dtype=np.int16)
            # 将对应 event 索引写入第 0 个采样点（仅用于 MockASR 还原对应台词）
            ev_id = next(i for i, e in enumerate(self.events) if e.text == self._speech_map[idx])
            frame[0] = 5000 + ev_id
            return frame
        return np.zeros(FRAME_SAMPLES, dtype=np.int16)


class EnergyMockVAD(VAD):
    """基于帧能量的轻量模拟 VAD（高幅值返回 0.95，静音返回 0.02）。"""

    def __init__(self, threshold_amp: int = 1000):
        self.threshold_amp = threshold_amp

    def is_speech(self, frame: np.ndarray) -> float:
        amp = float(np.mean(np.abs(frame)))
        return 0.95 if amp >= self.threshold_amp else 0.02


class MockASR(ASR):
    """配合 ScriptedMockMic 使用的模拟流式识别：检测到语音结束静音持续 200ms 即判停。"""

    def __init__(self, events: Sequence[ScriptedEvent], endpoint_silence_frames: int = 10, final_delay_sec: float = 0.05):
        self.events = list(events)
        self.endpoint_silence_frames = endpoint_silence_frames
        self.final_delay_sec = final_delay_sec
        self.reset()

    def feed(self, frame: np.ndarray) -> None:
        amp = float(np.mean(np.abs(frame)))
        if amp >= 1000:
            self._saw_speech = True
            self._silence_frames = 0
            ev_id = int(frame[0]) - 5000
            if 0 <= ev_id < len(self.events):
                self._current_text = self.events[ev_id].text
        elif self._saw_speech:
            self._silence_frames += 1

    def partial(self) -> str:
        return self._current_text

    def endpoint(self) -> bool:
        return self._saw_speech and self._silence_frames >= self.endpoint_silence_frames

    def final(self) -> str:
        if self.final_delay_sec > 0:
            time.sleep(self.final_delay_sec)
        return self._current_text

    def reset(self) -> None:
        self._saw_speech = False
        self._silence_frames = 0
        self._current_text = ""


class MockRouter(Router):
    """规则路由模拟件：包含“是什么/怎么办/多少”走 qa，其余走 chat。"""

    def route(self, text: str) -> RouteLabel:
        if any(k in text for k in ("停下", "静音", "关机")):
            return "cmd"
        if any(k in text for k in ("怎么办", "头晕", "心脏病")):
            return "qa"
        return "chat"


class MockQA(QA):
    """内置小型 FAQ 字典的模拟问答。"""

    def __init__(self):
        self._kb = {
            "头晕": "头晕并不一定代表心脏病，建议先休息并测量血压，如果持续加重请及时就医检查。",
        }

    def answer(self, text: str) -> Tuple[str, float, float]:
        for k, v in self._kb.items():
            if k in text:
                return v, 0.92, 0.45
        return "", 0.10, 0.0


class MockDialogue(Dialogue):
    """按固定延迟流式吐出预设长回答的模拟对话模型，支持立即 cancel()。"""

    def __init__(self, first_token_delay: float = 0.15, chunk_delay: float = 0.06):
        self.first_token_delay = first_token_delay
        self.chunk_delay = chunk_delay
        self._cancel = threading.Event()

    def stream(self, history: Sequence[TurnMessage], text: str) -> Iterator[str]:
        self._cancel.clear()
        if "树莓派" in text or "介绍" in text:
            reply = (
                "当然可以，"
                "树莓派是一款信用卡大小的单板计算机。"
                "我们用它搭载了流式语音识别和轻量化语音合成模块。"
                "当你觉得回答太长时，可以随时直接开口打断我并切换新话题。"
            )
        elif "天气" in text or "换个话题" in text:
            reply = "好的，我们立刻切到新话题。今天天津天气晴朗，很适合去实验室调试树莓派！"
        else:
            reply = f"我听到你说“{text}”了，这是一个来自模拟对话引擎的流式回复。"

        time.sleep(self.first_token_delay)
        step = 4
        for i in range(0, len(reply), step):
            if self._cancel.is_set():
                return
            yield reply[i : i + step]
            time.sleep(self.chunk_delay)

    def cancel(self) -> None:
        self._cancel.set()


class MockTTS(TTS):
    """按句长模拟合成耗时（可配置 RTF）并返回对应时长的静音帧，支持 cancel()。"""

    def __init__(self, rtf: float = 0.25, sec_per_char: float = 0.18):
        self.rtf = rtf
        self.sec_per_char = sec_per_char
        self._cancel = threading.Event()

    def synth(self, sentence: str, sid: int = 0) -> Iterator[np.ndarray]:
        self._cancel.clear()
        audio_sec = max(0.4, len(sentence) * self.sec_per_char)
        synth_time = audio_sec * self.rtf
        # 分成 4 小块睡眠，支持句内快速取消
        for _ in range(4):
            if self._cancel.is_set():
                return
            time.sleep(synth_time / 4.0)
        if self._cancel.is_set():
            return
        n_samples = int(audio_sec * SAMPLE_RATE)
        yield np.zeros(n_samples, dtype=np.int16)

    def cancel(self) -> None:
        self._cancel.set()


class MockPlayer(Player):
    """模拟实时音频播放队列：按音频真实时长播放，支持 flush() 瞬间停播并回调 on_sentence_done。"""

    def __init__(self, speed_scale: float = 1.0):
        self.speed_scale = speed_scale
        self._q: queue.Queue = queue.Queue()
        self._cb: Optional[Callable[[int, str], None]] = None
        self._flush_event = threading.Event()
        self._stop_event = threading.Event()
        self._idle_event = threading.Event()
        self._idle_event.set()
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def on_sentence_done(self, cb: Callable[[int, str], None]) -> None:
        self._cb = cb

    def play(self, chunk: np.ndarray, sentence_id: int | None = None, sentence_text: str = "") -> None:
        self._idle_event.clear()
        self._q.put(("chunk", chunk, sentence_id, sentence_text))

    def mark_sentence_end(self, sentence_id: int, sentence_text: str) -> None:
        self._idle_event.clear()
        self._q.put(("end", None, sentence_id, sentence_text))

    def flush(self) -> None:
        self._flush_event.set()
        while True:
            try:
                self._q.get_nowait()
            except queue.Empty:
                break
        self._idle_event.set()

    def set_gain(self, gain: float) -> None:
        self.current_gain = float(gain)

    def wait_idle(self, timeout: float | None = None) -> None:
        self._idle_event.wait(timeout=timeout)

    def close(self) -> None:
        self._stop_event.set()
        self.flush()
        self._q.put(("quit", None, None, ""))
        self._thread.join(timeout=2.0)

    def _loop(self) -> None:
        while not self._stop_event.is_set():
            try:
                kind, payload, sid, stext = self._q.get(timeout=0.05)
            except queue.Empty:
                if self._q.empty():
                    self._idle_event.set()
                continue

            if kind == "quit":
                break
            if kind == "chunk":
                self._flush_event.clear()
                dur = (len(payload) / float(SAMPLE_RATE)) / self.speed_scale
                # 以 10ms 粒度睡眠，保证 flush() 可以在 ~10ms 内瞬间打断停播
                end_t = time.perf_counter() + dur
                while time.perf_counter() < end_t:
                    if self._flush_event.is_set() or self._stop_event.is_set():
                        break
                    time.sleep(0.01)
            elif kind == "end":
                if not self._flush_event.is_set() and self._cb is not None:
                    self._cb(sid, stext)
                if self._q.empty():
                    self._idle_event.set()


class MockBackchannelFilter(BackchannelFilter):
    """阶段二零硬件联调用：默认附和语词表 + 时长门控（成员 1 可直接替换为 asr/backchannel.py）。"""

    BACKCHANNEL_WORDS = {"嗯", "嗯嗯", "啊", "哦", "好", "好的", "对", "对对", "行", "明白", "知道了", "是的", "没错"}

    def __init__(self, max_ms: float = 700.0):
        self.max_ms = float(max_ms)

    def classify(self, partial_text: str, speech_ms: float) -> BackchannelDecision:
        cleaned = partial_text.strip("，。！？、,.!? ")
        if not cleaned:
            return "barge_in" if speech_ms >= self.max_ms else "undecided"
        if cleaned in self.BACKCHANNEL_WORDS and speech_ms < self.max_ms:
            return "backchannel"
        return "barge_in"


class MockWakeWordDetector(WakeWordDetector):
    """阶段二零硬件联调用：按脚本事件触发唤醒词（成员 4 可直接替换为 qa/kws.py）。"""

    def __init__(self, keyword: str = "你好小派", trigger_frames: Sequence[int] = ()):
        self.keyword = keyword
        self._trigger_frames = set(trigger_frames)
        self._idx = 0

    def feed(self, frame: np.ndarray) -> str | None:
        hit = self.keyword if self._idx in self._trigger_frames else None
        self._idx += 1
        return hit

    def reset(self) -> None:
        pass
