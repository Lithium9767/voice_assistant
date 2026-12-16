"""Deterministic live-engine interleavings. No sound device is opened."""
from __future__ import annotations

import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np

from core.engine import State, VoiceAssistantEngine
from tests.test_duplex_modes import (
    _RuleBackchannelFilter, _StubASR, _StubDialogue, _StubKWS, _StubQA,
    _StubRouter, _StubTTS, _ThresholdVAD,
)


class LiveThreadTests(unittest.TestCase):
    def setUp(self):
        self.log = []
        self.mic = Mock()
        self.player = Mock()
        self.player.current_sentence_progress.return_value = (None, "", 0)
        self.player.on_sentence_done.side_effect = lambda cb: setattr(self, "complete", cb)
        self.player.mark_sentence_end.side_effect = lambda sid, text: self.complete(sid, text)
        self.asr = _StubASR()
        self.owners = []
        original = self.asr.reset

        def reset():
            self.owners.append(threading.get_ident())
            original()

        self.asr.reset = reset
        self.logger = Mock()
        self.logger.event.side_effect = lambda name, **kw: self.log.append((name, kw))
        self.engine = VoiceAssistantEngine(
            mic=self.mic, vad=_ThresholdVAD(), asr=self.asr, router=_StubRouter(),
            qa=_StubQA(), dialogue=_StubDialogue(), tts=_StubTTS(),
            player=self.player, logger=self.logger, trigger_frames=1,
            backchannel_filter=_RuleBackchannelFilter(), kws=_StubKWS(),
        )

    def finish(self):
        for worker in (self.engine._turn_worker, self.engine._tts_worker):
            worker.join(3)
            self.assertFalse(worker.is_alive())

    def test_resets_from_controls_are_consumed_by_capture(self):
        def controls():
            self.engine.set_mode("multi")
            self.engine.clear_history()
            self.engine.set_mode("single")
        other = threading.Thread(target=controls)
        other.start()
        other.join(2)
        self.assertEqual(self.owners, [])
        self.mic.read.side_effect = [np.zeros(320, dtype=np.int16), None]
        self.engine.run()
        self.assertEqual(self.owners, [threading.get_ident()])

    def test_playback_ends_during_ducking_before_next_frame(self):
        entered, done = threading.Event(), threading.Event()
        self.player.wait_idle.side_effect = lambda timeout: (entered.set(), done.wait(3))
        self.addCleanup(done.set)
        self.engine._start_turn("介绍一下天大")
        self.assertTrue(entered.wait(3))

        def frames():
            yield np.full(320, 3000, dtype=np.int16)
            self.assertEqual(self.asr.partial(), "嗯嗯")
            done.set()
            self.finish()
            self.assertEqual(self.player.set_gain.call_args.args, (1.0,))
            self.assertTrue(all(owner == threading.get_ident() for owner in self.owners))
            for _ in range(5):
                yield np.zeros(320, dtype=np.int16)
        samples = frames()
        self.mic.read.side_effect = lambda: next(samples, None)
        self.engine.run()
        self.assertEqual(self.asr.partial(), "")
        self.assertEqual(len(self.engine.history), 2)
        self.assertEqual(self.engine.state, State.LISTENING)
        self.assertFalse(any(n == "asr_final" for n, _ in self.log))

    def test_old_endpoint_cannot_start_turn_after_clear(self):
        def final():
            other = threading.Thread(target=self.engine.clear_history)
            other.start()
            other.join(2)
            self.assertFalse(other.is_alive())
            return "清空前的旧话"
        self.asr.endpoint = lambda: True
        self.asr.final = final
        self.mic.read.side_effect = [np.zeros(320, dtype=np.int16), None]
        self.engine.run()
        self.assertEqual(self.engine.history, [])
        self.player.play.assert_not_called()

    def test_failed_dialogue_recovers_with_normal_playback_and_history(self):
        self.engine.dialogue.stream = Mock(side_effect=RuntimeError("test failure"))
        self.engine._start_turn("问题")
        self.finish()
        errors = [fields for name, fields in self.log if name == "dialogue_error"]
        self.assertEqual(errors, [{"turn_id": 1, "error": "test failure"}])
        self.assertEqual(self.engine.history[-1].role, "assistant")
        self.assertIn("请再说一遍", self.engine.history[-1].content)
        self.assertEqual(self.engine.state, State.LISTENING)

    def test_cancelled_turn_does_not_speak_fallback(self):
        def fail(*args):
            self.engine.clear_history()
            raise RuntimeError("cancelled")
        self.engine.dialogue.stream = fail
        self.engine._start_turn("取消")
        self.finish()
        self.player.play.assert_not_called()
        self.assertEqual(self.engine.history, [])

    def test_thinking_prompt_has_deadline_and_cannot_leak(self):
        order = []
        self.engine.dialogue.stream = lambda *_: iter(["回复。"])
        self.engine.on_chat_thinking = lambda: order.append("thinking")
        self.player.flush.side_effect = lambda: order.append("flush")
        self.player.play.side_effect = lambda *a, **kw: order.append("official")
        with patch("core.engine.threading.Timer") as timer:
            self.engine._start_turn("快速回答")
            self.finish()
            self.assertEqual(order, ["official"])
            self.assertEqual(timer.call_args.args[0], 0.8)
            timer.return_value.cancel.assert_called()
            def fire():
                _, callback = timer.call_args.args
                callback()
            fire()
            self.assertEqual(order, ["official"])
            timer.return_value.start.side_effect = fire
            self.engine._start_turn("慢速回答")
            self.finish()
            self.assertEqual(order, ["official", "thinking", "flush", "official"])
            self.assertNotIn("想想", self.engine.history[-1].content)
