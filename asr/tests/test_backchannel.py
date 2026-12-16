"""成员 1（阶段二）：asr/backchannel.py 附和语判定器单元测试与单人软打断引擎联调测试。"""

from __future__ import annotations

import tempfile
import time
import unittest
from pathlib import Path

import numpy as np

from asr.backchannel import RuleBackchannelFilter
from core.engine import VoiceAssistantEngine
from core.interfaces import BackchannelFilter, FRAME_SAMPLES
from core.logger import EventLogger
from tests.test_duplex_modes import (
    _DuckingPlayer,
    _ScriptedMic,
    _StubASR,
    _StubDialogue,
    _StubQA,
    _StubRouter,
    _StubTTS,
    _ThresholdVAD,
)


class TestRuleBackchannelFilter(unittest.TestCase):
    def setUp(self) -> None:
        self.filt = RuleBackchannelFilter(max_ms=700.0)

    def test_implements_interface(self):
        self.assertIsInstance(self.filt, BackchannelFilter)

    def test_d6a_backchannel_prompts_all_recognized(self):
        prompts = ["嗯", "嗯嗯", "好的", "对对对", "明白", "知道了", "行", "哦好的"]
        for p in prompts:
            self.assertEqual(
                self.filt.classify(p, 320.0),
                "backchannel",
                f"Expected backchannel for {p!r}",
            )

    def test_d6b_barge_in_prompts_all_triggered(self):
        prompts = [
            "等一下，先去加油站",
            "先别说了，换个话题聊聊今天天气",
            "停一下，我想问别的问题",
            "不对，改成周日下午两点",
            "等等，你讲得太长了，说重点就行",
            "先不讲这个了，图书馆几点关门",
        ]
        for p in prompts:
            self.assertEqual(
                self.filt.classify(p, 260.0),
                "barge_in",
                f"Expected barge_in for {p!r}",
            )

    def test_negation_never_misclassified_as_backchannel(self):
        for neg in ["不对", "不好", "不行", "不是", "别", "停", "等一下", "不要"]:
            self.assertEqual(self.filt.classify(neg, 200.0), "barge_in", f"Failed on {neg!r}")

    def test_homophone_tolerance_for_short_asr_typos(self):
        for typo in ["恩", "恩恩", "喔", "喔好的", "队队", "明摆"]:
            self.assertEqual(self.filt.classify(typo, 300.0), "backchannel", f"Failed on {typo!r}")

    def test_duration_gate_overrides_backchannel(self):
        self.assertEqual(self.filt.classify("嗯嗯", 699.0), "backchannel")
        self.assertEqual(self.filt.classify("嗯嗯", 700.0), "barge_in")
        self.assertEqual(self.filt.classify("", 700.0), "barge_in")

    def test_default_timeout_on_twenty_millisecond_frames(self):
        filt = RuleBackchannelFilter()
        self.assertEqual(filt.classify("对对对", 840), "backchannel")
        self.assertEqual(filt.classify("对对对", 860), "barge_in")
        self.assertEqual(filt.classify("不对", 100), "barge_in")

    def test_empty_partial_short_speech_is_undecided(self):
        self.assertEqual(self.filt.classify("", 200.0), "undecided")
        self.assertEqual(self.filt.classify("，。 ", 300.0), "undecided")

    def test_isolated_partial_waits_for_more_text_or_speech_limit(self):
        filt = RuleBackchannelFilter(max_ms=850)
        for ms in (240, 260, 840):
            self.assertEqual(filt.classify("你", ms), "undecided")
        self.assertEqual(filt.classify("你。", 260), "undecided")
        self.assertEqual(filt.classify("你先", 320), "barge_in")
        self.assertEqual(filt.classify("你先别说了", 480), "barge_in")
        self.assertEqual(filt.classify("你", 850), "barge_in")

    def test_single_word_commands_and_backchannels_still_decide_immediately(self):
        for word in ("停", "等", "别"):
            self.assertEqual(self.filt.classify(word, 100), "barge_in")
        for word in ("嗯", "好", "对", "恩"):
            self.assertEqual(self.filt.classify(word, 100), "backchannel")

    def test_engine_integration_single_mode_backchannel_and_bargein(self):
        sil = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        u1 = np.full(FRAME_SAMPLES, 2000, dtype=np.int16)
        bc = np.full(FRAME_SAMPLES, 3000, dtype=np.int16)  # _StubASR -> "嗯嗯"
        frames = [u1] * 4 + [sil] * 15 + [bc] * 5 + [sil] * 10
        player = _DuckingPlayer()
        with tempfile.TemporaryDirectory() as td:
            log_path = str(Path(td) / "bc_real_filter.jsonl")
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
                backchannel_filter=RuleBackchannelFilter(max_ms=700.0),
                ducking_gain=0.3,
                backchannel_max_ms=700,
            )
            orig_read = eng.mic.read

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
        self.assertEqual(player.gains[-1], 1.0)


if __name__ == "__main__":
    unittest.main()
