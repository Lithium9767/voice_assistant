"""Exercise the actual playback thread without accessing PortAudio or a speaker."""

import importlib
import queue
import sys
import threading
import unittest
from unittest.mock import Mock, patch

import numpy as np


class SoundDevicePlayerTests(unittest.TestCase):
    def setUp(self):
        self.stream = Mock()
        self.playback_queue = queue.Queue()
        self.blocked = threading.Event()
        self.resume = threading.Event()
        self.pause_expired = False
        with patch.dict(sys.modules, {
            "sherpa_onnx": Mock(), "soundfile": Mock(),
            "sounddevice": Mock(OutputStream=Mock(return_value=self.stream)),
        }):
            module = importlib.import_module("tts.sherpa_tts")
            with patch.object(module.queue, "Queue", return_value=self.playback_queue):
                self.player = module.SoundDevicePlayer(sample_rate=16000)
        self.addCleanup(self.player.close)
        self.addCleanup(self.resume.set)
        self.finished = []
        self.player.on_sentence_done(lambda sid, text: self.finished.append((sid, text)))

    def _pause(self):
        self.blocked.set()
        self.pause_expired = not self.resume.wait(timeout=5)

    def _restart(self):
        self.assertTrue(self.blocked.wait(timeout=2))
        self.player.flush()
        self.player.set_gain(1.0)
        self.player.play(np.full(320, 0.5, np.float32), 2, "new")
        self.player.mark_sentence_end(2, "new")
        self.resume.set()
        self.player.wait_idle(timeout=2)
        self.assertFalse(self.pause_expired, "flush/enqueue blocked on playback")
        self.assertEqual(self.finished, [(2, "new")])
        self.assertEqual(self.player.current_sentence_progress(), (2, "new", 1.0))

    def _hold_after_dequeue(self, kind):
        # Force a round trip through get() so we can intercept the following item.
        original_get = self.playback_queue.get

        def get(*args, **kwargs):
            item = original_get(*args, **kwargs)
            if item[0] == kind and item[2] == 1:
                self._pause()
            return item

        self.playback_queue.get = get
        self.player.play(np.zeros(0, np.float32))

    def test_flush_invalidates_chunk_already_removed_from_queue(self):
        self._hold_after_dequeue("chunk")
        self.player.play(np.ones(640, np.float32), 1, "old")
        self._restart()
        self.assertEqual(self.stream.write.call_count, 1)
        np.testing.assert_array_equal(self.stream.write.call_args.args[0], 0.5)

    def test_flush_while_computing_gain_discards_block_before_write(self):
        arange = np.arange

        def delayed_arange(*args, **kwargs):
            self._pause()
            return arange(*args, **kwargs)

        self.player.set_gain(0.3)
        with patch.object(np, "arange", delayed_arange):
            self.player.play(np.ones(320, np.float32), 1, "old")
            self._restart()
        self.assertEqual(self.stream.write.call_count, 1)
        np.testing.assert_array_equal(self.stream.write.call_args.args[0], 0.5)

    def test_flush_invalidates_dequeued_end_marker(self):
        self._hold_after_dequeue("end")
        self.player.play(np.ones(320, np.float32), 1, "old")
        self.player.mark_sentence_end(1, "old")
        self._restart()
        self.assertEqual(self.stream.write.call_count, 2)

    def test_flush_does_not_wait_for_write_or_resume_stale_audio(self):
        def write(block):
            if not self.blocked.is_set():
                self._pause()

        self.stream.write.side_effect = write
        self.player.play(np.ones(1600, np.float32), 1, "old")
        self.player.mark_sentence_end(1, "old")
        self._restart()
        # Only the 20 ms block already handed to the device and the new block.
        self.assertEqual(self.stream.write.call_count, 2)
        self.assertNotIn(1, self.player._sentence_played)

    def test_idle_check_is_serialized_with_enqueue(self):
        observations = queue.Queue()
        original_empty = self.playback_queue.empty

        def empty():
            observations.put(self.player._state_lock.locked())
            return original_empty()

        self.playback_queue.empty = empty
        self.assertTrue(observations.get(timeout=2), "timeout path must own state lock")


if __name__ == "__main__":
    unittest.main()
