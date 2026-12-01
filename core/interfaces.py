"""第 0 天冻结的统一模块接口约定（对应实践方案第 6 节）。

所有音频帧约定：16 kHz、单声道、int16 numpy.ndarray，默认每帧 20 ms（320 个采样点）。
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Iterator, Literal, Sequence, Tuple

import numpy as np

SAMPLE_RATE = 16000
FRAME_MS = 20
FRAME_SAMPLES = SAMPLE_RATE * FRAME_MS // 1000  # 320 samples

RouteLabel = Literal["qa", "chat", "cmd"]
DuplexMode = Literal["single", "multi"]
BackchannelDecision = Literal["backchannel", "barge_in", "undecided"]


@dataclass
class TurnMessage:
    role: Literal["user", "assistant", "system"]
    content: str
    interrupted: bool = False

    def to_dict(self) -> dict:
        return {
            "role": self.role,
            "content": self.content,
            "interrupted": self.interrupted,
        }


class AudioSource(ABC):
    """音频采集源（真实麦克风 / WAV 文件模拟）。"""

    @abstractmethod
    def read(self) -> np.ndarray | None:
        """读取一帧 20ms int16 单声道音频；流结束返回 None。"""

    def close(self) -> None:
        pass


class VAD(ABC):
    """语音活动检测（成员 1 / 成员 5）。"""

    @abstractmethod
    def is_speech(self, frame: np.ndarray) -> float:
        """输入 20ms int16 帧，返回 [0.0, 1.0] 范围的人声概率。"""

    def reset(self) -> None:
        pass


class ASR(ABC):
    """流式/整句语音识别接口（成员 1）。"""

    @abstractmethod
    def feed(self, frame: np.ndarray) -> None:
        """喂入一帧 16kHz int16 音频。"""

    @abstractmethod
    def partial(self) -> str:
        """返回当前流式中间识别文本。"""

    @abstractmethod
    def endpoint(self) -> bool:
        """判断是否检测到说话结束（判停）。"""

    @abstractmethod
    def final(self) -> str:
        """返回本句最终识别文本。"""

    @abstractmethod
    def reset(self) -> None:
        """重置识别流状态。"""


class Dialogue(ABC):
    """多轮对话生成接口（成员 3：云端 LLM 流式 + 本地 Seq2Seq 兜底）。"""

    @abstractmethod
    def stream(self, history: Sequence[TurnMessage], text: str) -> Iterator[str]:
        """按增量文本块（token/短语）流式产出回复。"""

    @abstractmethod
    def cancel(self) -> None:
        """取消当前正在进行的流式生成（用于打断）。"""


class QA(ABC):
    """单轮知识库问答接口（成员 4：TF-IDF 基线 -> BM25 + 向量检索）。"""

    @abstractmethod
    def answer(self, text: str) -> Tuple[str, float, float]:
        """返回 (best_answer, top1_score, score_margin)。"""


class Router(ABC):
    """交互管理与意图路由接口（成员 4）。"""

    @abstractmethod
    def route(self, text: str) -> RouteLabel:
        """路由到 'qa'（单轮问答）、'chat'（多轮对话）或 'cmd'（系统指令）。"""


class TTS(ABC):
    """语音合成接口（成员 2：Tacotron2 基线 -> sherpa-onnx VITS/Matcha）。"""

    @abstractmethod
    def synth(self, sentence: str, sid: int = 0) -> Iterator[np.ndarray]:
        """输入单个句子，流式或分块产出 float32/int16 PCM 音频块（附带采样率见 sample_rate 属性）。"""

    @property
    def sample_rate(self) -> int:
        return SAMPLE_RATE

    @abstractmethod
    def cancel(self) -> None:
        """取消当前合成（用于打断）。"""


class Player(ABC):
    """音频播放队列接口（成员 2 / 成员 5）。"""

    @abstractmethod
    def play(self, chunk: np.ndarray, sentence_id: int | None = None, sentence_text: str = "") -> None:
        """送入待播放音频块。"""

    @abstractmethod
    def mark_sentence_end(self, sentence_id: int, sentence_text: str) -> None:
        """标记某句音频块已全部入队，实际播放完毕后触发 on_sentence_done 回调。"""

    @abstractmethod
    def flush(self) -> None:
        """打断时立即清空播放缓冲并停止当前声音输出。"""

    @abstractmethod
    def on_sentence_done(self, cb: Callable[[int, str], None]) -> None:
        """注册句子实际播完的回调函数，用于打断感知的对话历史截断。"""

    def set_gain(self, gain: float) -> None:
        """阶段二可选扩展：调整输出音量增益（0.0–1.0），用于 single 模式 Audio Ducking 平滑压低。"""
        pass

    def current_sentence_progress(self) -> Tuple[int | None, str, float]:
        """阶段二可选扩展：返回当前正在播报句子的 (sentence_id, text, progress_ratio[0..1])，用于半句打断截断。"""
        return (None, "", 0.0)

    def wait_idle(self, timeout: float | None = None) -> None:
        pass

    def close(self) -> None:
        pass


class BackchannelFilter(ABC):
    """阶段二可选扩展（成员 1）：单人模式附和语与实质打断极速门控。"""

    @abstractmethod
    def classify(self, partial_text: str, speech_ms: float) -> BackchannelDecision:
        """根据短时流式识别文本与持续人声时长，返回 'backchannel' / 'barge_in' / 'undecided'。"""

    def reset(self) -> None:
        pass


class WakeWordDetector(ABC):
    """阶段二可选扩展（成员 4）：自定义中文唤醒词检测（用于 multi 模式待机唤醒与播报期打断门控）。"""

    @abstractmethod
    def feed(self, frame: np.ndarray) -> str | None:
        """喂入一帧 16kHz int16 音频；命中唤醒词返回词文本，否则返回 None。"""

    def reset(self) -> None:
        pass
