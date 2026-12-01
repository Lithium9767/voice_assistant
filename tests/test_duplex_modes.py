"""阶段二双模式全双工（single 软打断拒附和 / multi 唤醒词门控 / 半句截断）单元测试。"""

from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from typing import Iterator, Sequence, Tuple

import numpy as np

from core.config import load_config
from core.engine import VoiceAssistantEngine
from core.interfaces import (
    ASR,
    AudioSource,
    BackchannelDecision,
    BackchannelFilter,
    Dialogue,
    FRAME_SAMPLES,
    Player,
    QA,
    RouteLabel,
    Router,
    TTS,
    TurnMessage,
    VAD,
    WakeWordDetector,
)
from core.logger import EventLogger


class _RuleBackchannelFilter(BackchannelFilter):
    BACKCHANNELS = {"嗯", "嗯嗯", "好的", "对", "明白", "知道了"}

    def classify(self, partial_text: str, speech_ms: float) -> BackchannelDecision:
        t = partial_text.strip("，。！？ ")
        if not t:
            return "undecided"
        if t in self.BACKCHANNELS and speech_ms < 700:
            return "backchannel"
        return "barge_in"


class _ScriptedMic(AudioSource):
    def __init__(self, frames: list[np.ndarray]):
        self._frames = frames
        self._i = 0

    def read(self) -> np.ndarray | None:
        if self._i >= len(self._frames):
            return None
        f = self._frames[self._i]
        self._i += 1
        return f


class _ThresholdVAD(VAD):
    def is_speech(self, frame: np.ndarray) -> float:
        return 0.9 if np.max(np.abs(frame)) > 1000 else 0.05


class _StubASR(ASR):
    """Frame-coded ASR: value 2000 -> turn1, 3000 -> '嗯嗯'(backchannel), 4000 -> '先去加油站'(barge-in)."""

    def __init__(self):
        self.reset()

    def feed(self, frame: np.ndarray) -> None:
        v = int(frame[0])
        if v == 2000:
            self._text = "介绍一下路线"
            self._saw_speech = True
            self._sil = 0
        elif v == 3000:
            self._text = "嗯嗯"
            self._saw_speech = True
            self._sil = 0
        elif v == 4000:
            self._text = "先去加油站"
            self._saw_speech = True
            self._sil = 0
        else:
            if self._saw_speech:
                self._sil += 1
                if self._sil >= 3:
                    self._ended = True

    def partial(self) -> str:
        return self._text

    def endpoint(self) -> bool:
        return self._ended

    def final(self) -> str:
        return self._text

    def reset(self) -> None:
        self._text = ""
        self._saw_speech = False
        self._sil = 0
        self._ended = False


class _StubRouter(Router):
    def route(self, text: str) -> RouteLabel:
        return "chat"


class _StubQA(QA):
    def answer(self, text: str) -> Tuple[str, float, float]:
        return "", 0.0, 0.0


class _StubDialogue(Dialogue):
    def stream(self, history: Sequence[TurnMessage], text: str) -> Iterator[str]:
        if "加油站" in text:
            yield "好的，前方五百米右转去加油站。"
        else:
            yield "前方直行，下一路口右转进入主干道。"

    def cancel(self) -> None:
        pass


class _StubTTS(TTS):
    def synth(self, sentence: str, sid: int = 0) -> Iterator[np.ndarray]:
        yield np.zeros(FRAME_SAMPLES, dtype=np.int16)

    def cancel(self) -> None:
        pass


class _DuckingPlayer(Player):
    def __init__(self, partial_ratio: float = 0.0):
        import threading

        self.gains: list[float] = []
        self.flushed = 0
        self._cb = None
        self._cur: Tuple[int | None, str, float] = (None, "", 0.0)
        self._partial_ratio = partial_ratio
        self._idle_ev = threading.Event()
        self._idle_ev.set()

    def play(self, chunk: np.ndarray, sentence_id: int | None = None, sentence_text: str = "") -> None:
        self._idle_ev.clear()
        self._cur = (sentence_id, sentence_text, self._partial_ratio)

    def mark_sentence_end(self, sentence_id: int, sentence_text: str) -> None:
        self._pending = (sentence_id, sentence_text)

    def set_gain(self, gain: float) -> None:
        self.gains.append(gain)

    def current_sentence_progress(self) -> Tuple[int | None, str, float]:
        return self._cur

    def flush(self) -> None:
        self.flushed += 1
        self._cur = (None, "", 0.0)
        self._idle_ev.set()

    def on_sentence_done(self, cb) -> None:
        self._cb = cb

    def wait_idle(self, timeout: float | None = None) -> None:
        # Simulate ongoing speech playback (~0.35s) unless interrupted by flush()
        self._idle_ev.wait(timeout=min(0.35, timeout or 0.35))


class _StubKWS(WakeWordDetector):
    def feed(self, frame: np.ndarray) -> str | None:
        return "你好小派" if int(frame[0]) == 5000 else None


class TestPhase2DuplexModes(unittest.TestCase):
    def test_config_loads_duplex_section(self):
        cfg = load_config()
        self.assertEqual(cfg.duplex_options["mode"], "single")
        self.assertAlmostEqual(cfg.duplex_options["ducking_gain"], 0.3)
        self.assertEqual(cfg.duplex_options["backchannel_max_ms"], 700)

    def test_single_mode_backchannel_ducks_and_recovers_without_flush(self):
        sil = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        u1 = np.full(FRAME_SAMPLES, 2000, dtype=np.int16)
        bc = np.full(FRAME_SAMPLES, 3000, dtype=np.int16)
        # Turn 1 speech -> endpoint -> wait for SPEAKING -> short backchannel '嗯嗯' -> silence
        frames = [u1] * 4 + [sil] * 15 + [bc] * 5 + [sil] * 10
        player = _DuckingPlayer()
        with tempfile.TemporaryDirectory() as td:
            log_path = str(Path(td) / "bc.jsonl")
            logger = EventLogger(log_path=log_path, echo=False)
            eng = VoiceAssistantEngine(
                mic=_ScriptedMic(frames),
                vad=_ThresholdVAD(),
                asr=_StubASR(),
                router=_StubRouter(),
                qa=_StubQA(),
                dialogue=_StubDialogue(),
                tts=_StubTTS(),
                player=player,
                logger=logger,
                trigger_frames=3,
                mode="single",
                backchannel_filter=_RuleBackchannelFilter(),
                ducking_gain=0.3,
                backchannel_max_ms=700,
            )
            # Slow down mic slightly so worker enters SPEAKING before backchannel frames arrive
            orig_read = eng.mic.read
            import time

            def paced_read():
                time.sleep(0.005)
                return orig_read()

            eng.mic.read = paced_read  # type: ignore[method-assign]
            eng.run()
            logger.close()
            events = Path(log_path).read_text(encoding="utf-8")

        self.assertIn("ducking_start", events)
        self.assertIn("backchannel_ignored", events)
        self.assertNotIn("barge_in_triggered", events)
        self.assertIn(0.3, player.gains)
        self.assertEqual(player.gains[-1], 1.0)

    def test_multi_mode_ignores_bystander_and_triggers_on_kws_with_partial_history(self):
        sil = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        u1 = np.full(FRAME_SAMPLES, 2000, dtype=np.int16)
        bystander = np.full(FRAME_SAMPLES, 4000, dtype=np.int16)
        kw = np.full(FRAME_SAMPLES, 5000, dtype=np.int16)
        frames = [u1] * 4 + [sil] * 15 + [bystander] * 8 + [sil] * 4 + [kw] + [bystander] * 4 + [sil] * 10
        player = _DuckingPlayer(partial_ratio=0.5)
        with tempfile.TemporaryDirectory() as td:
            log_path = str(Path(td) / "multi.jsonl")
            logger = EventLogger(log_path=log_path, echo=False)
            eng = VoiceAssistantEngine(
                mic=_ScriptedMic(frames),
                vad=_ThresholdVAD(),
                asr=_StubASR(),
                router=_StubRouter(),
                qa=_StubQA(),
                dialogue=_StubDialogue(),
                tts=_StubTTS(),
                player=player,
                logger=logger,
                trigger_frames=3,
                mode="multi",
                kws=_StubKWS(),
            )
            orig_read = eng.mic.read
            import time

            def paced_read():
                time.sleep(0.005)
                return orig_read()

            eng.mic.read = paced_read  # type: ignore[method-assign]
            eng.run()
            logger.close()
            events = Path(log_path).read_text(encoding="utf-8")

        self.assertIn("kws_barge_in", events)
        self.assertGreaterEqual(player.flushed, 1)
        # Partial-sentence truncation wrote half of the spoken sentence + interruption marker
        interrupted_msgs = [m for m in eng.history if m.role == "assistant" and m.interrupted]
        self.assertTrue(interrupted_msgs)
        self.assertIn("【被用户打断】", interrupted_msgs[0].content)
        self.assertGreater(len(interrupted_msgs[0].content), len("【被用户打断】"))


if __name__ == "__main__":
    unittest.main()
