import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np

from core.engine import State, VoiceAssistantEngine


class ControlledPlayer:
    def __init__(self):
        self.audio = []
        self.markers = []
        self.waiting = [threading.Event() for _ in range(3)]
        self.resume = [threading.Event() for _ in self.waiting]
        self._wait_count = 0
        self._lock = threading.Lock()

    def on_sentence_done(self, callback):
        self.callback = callback

    def play(self, chunk, sentence_id, sentence_text):
        self.audio.append((sentence_id, sentence_text, int(chunk[0])))

    def mark_sentence_end(self, sentence_id, sentence_text):
        self.markers.append((sentence_id, sentence_text))

    def playback_done(self, index):
        self.callback(*self.markers[index])

    def flush(self):
        pass

    def wait_idle(self, timeout=None):
        with self._lock:
            index = self._wait_count
            self._wait_count += 1
        self.waiting[index].set()
        if not self.resume[index].wait(4):
            raise TimeoutError("Test must release each playback wait")

    def release(self):
        for event in self.resume:
            event.set()


class EngineTurnTests(unittest.TestCase):
    def setUp(self):
        self.player = ControlledPlayer()
        self.addCleanup(self.player.release)
        self.events = []
        self.synth = SimpleNamespace(synth=lambda text: iter([np.ones(1)]), cancel=lambda: None)
        self.dialogue = SimpleNamespace(
            stream=lambda history, text: iter([f"{text}答复一。", f"{text}答复二。"]),
            cancel=lambda: None,
        )
        self.engine = VoiceAssistantEngine(
            mic=None,
            vad=SimpleNamespace(reset=lambda: None),
            asr=SimpleNamespace(reset=lambda: None, feed=lambda frame: None),
            router=SimpleNamespace(route=lambda text: "chat"),
            qa=None,
            dialogue=self.dialogue,
            tts=self.synth,
            player=self.player,
            logger=SimpleNamespace(event=lambda name, **fields: self.events.append((name, fields))),
        )

    def wait(self, event):
        self.assertTrue(event.wait(3), "Worker did not reach the expected test barrier")

    def join(self, thread):
        thread.join(timeout=3)
        self.assertFalse(thread.is_alive())

    def test_faq_polish_gates_with_high_score_bypass_and_multi_returns_to_idle(self):
        calls = []
        def polish(answer, score, margin, history):
            calls.append((answer, score, margin))
            yield "已润色。"

        self.engine.mode = "multi"
        self.engine.idle_wakeup = True
        self.engine.qa_reply_stream = polish
        self.engine.qa_margin_threshold = 0.1
        self.engine.router = SimpleNamespace(route=lambda text: "qa")
        self.engine.qa = SimpleNamespace(answer=lambda text: {
            "命中": ("标准答案", 0.9, 0.2),        # passes both gates
            "低分差": ("标准答案", 0.8, 0.01),      # grey zone: margin blocks
            "高分低差": ("标准答案", 0.9, 0.01),    # score >= 0.85: margin bypassed
        }[text])
        for index, text in enumerate(("命中", "低分差", "高分低差")):
            self.engine._start_turn(text)
            self.wait(self.player.waiting[index])
            worker = self.engine._tts_worker
            self.player.resume[index].set()
            self.join(worker)
        self.assertEqual(calls, [("标准答案", 0.9, 0.2), ("标准答案", 0.9, 0.01)])
        self.assertEqual(self.engine.state.value, "IDLE")

    def test_asr_names_are_corrected_for_routing_answers_and_history(self):
        pairs = (
            ("请简单介绍一下书没派是什么", "请简单介绍一下树莓派是什么"),
            ("难开大学在哪", "南开大学在哪"),
            ("介绍一下难开大学", "介绍一下南开大学"),
            ("书没派？", "树莓派？"),
            ("这本书没派上用场", "这本书没派上用场"),
            ("这本书没派人来取", "这本书没派人来取"),
            ("出版社的书没派完", "出版社的书没派完"),
            ("在这里很难开大学课程", "在这里很难开大学课程"),
        )
        for original, corrected in pairs:
            with self.subTest(original=original):
                mic, asr, router, qa, dialogue, player = [Mock() for _ in range(6)]
                mic.read.side_effect = [np.zeros(320, dtype=np.int16), None]
                asr.endpoint.return_value = True
                asr.final.return_value = original
                router.route.return_value = "qa"
                qa.answer.return_value = ("", 0, 0)  # Also exercise the chat fallback.
                dialogue.stream.return_value = iter(["回答。"])
                engine = VoiceAssistantEngine(
                    mic, self.engine.vad, asr, router, qa, dialogue, self.synth, player, self.engine.logger
                )
                engine.run()
                router.route.assert_called_once_with(corrected)
                qa.answer.assert_called_once_with(corrected)
                dialogue.stream.assert_called_once_with([], corrected)
                self.assertEqual(engine.history[0].content, corrected)
                self.assertIn(("asr_final", {"turn_id": 1, "text": original}), self.events)

    def test_consecutive_interruptions_keep_history_and_reject_old_callbacks(self):
        old_workers = []
        for index, question in enumerate(("第一轮", "第二轮")):
            self.engine._start_turn(question)
            old_workers.append(self.engine._tts_worker)
            self.wait(self.player.waiting[index])
            self.player.playback_done(index * 2)
            self.engine._trigger_barge_in()

        self.engine._start_turn("第三轮")
        self.wait(self.player.waiting[2])
        self.player.playback_done(1)
        self.player.playback_done(3)
        for index, worker in enumerate(old_workers):
            self.player.resume[index].set()
            self.join(worker)
        self.assertEqual(self.engine.state, State.SPEAKING)
        self.player.playback_done(4)
        self.player.playback_done(4)
        self.player.playback_done(5)
        self.player.resume[2].set()
        self.join(self.engine._tts_worker)
        assistant = [message for message in self.engine.history if message.role == "assistant"]
        self.assertEqual(
            [(message.content, message.interrupted) for message in assistant],
            [
                ("第一轮答复一。【被用户打断】", True),
                ("第二轮答复一。【被用户打断】", True),
                ("第三轮答复一。第三轮答复二。", False),
            ],
        )
        self.assertEqual(self.engine.state, State.LISTENING)

    def test_late_synthesis_cannot_consume_or_enqueue_for_new_turn(self):
        entered = threading.Event()
        release = threading.Event()
        self.addCleanup(release.set)

        def synth(text):
            if text.startswith("旧"):
                yield np.array([1])
                entered.set()
                if not release.wait(4):
                    raise TimeoutError("Test must release old synthesis")
                yield np.array([99])
            else:
                yield np.array([2])

        self.synth.synth = synth
        self.engine._start_turn("旧回合")
        self.wait(entered)
        old_tts = self.engine._tts_worker
        self.engine._trigger_barge_in()
        self.engine._start_turn("新回合")
        release.set()
        self.wait(self.player.waiting[0])
        self.join(old_tts)
        self.assertEqual([chunk for _, _, chunk in self.player.audio], [1, 2, 2])
        self.assertEqual([text for _, text in self.player.markers], ["新回合答复一。", "新回合答复二。"])
        self.player.playback_done(0)
        self.player.playback_done(1)
        self.player.resume[0].set()
        self.join(self.engine._tts_worker)
        self.assertEqual(self.engine.history[1].content, "【被用户打断】")
        self.assertEqual(self.engine.history[-1].content, "新回合答复一。新回合答复二。")


if __name__ == "__main__":
    unittest.main()
