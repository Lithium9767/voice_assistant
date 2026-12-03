"""Digital silence must not create a turn when decoding with ASR hotwords."""

import importlib
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

from core.interfaces import FRAME_SAMPLES


class SherpaSilenceTests(unittest.TestCase):
    def test_silence_before_speech_and_after_reset_never_yields_a_hypothesis(self):
        with patch.dict(sys.modules, {"sherpa_onnx": Mock(), "soundfile": Mock()}):
            adapter = importlib.import_module("asr.sherpa_asr").SherpaStreamingASR
        asr = adapter.__new__(adapter)
        asr._rec = Mock()
        asr._rec.is_ready.return_value = False
        asr._rec.is_endpoint.return_value = True
        asr._rec.get_result.return_value = "不"
        asr.tail_padding_sec = .25
        asr.reset()
        silence = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        for _ in range(200):
            asr.feed(silence)
        self.assertEqual(asr.partial(), "")
        self.assertFalse(asr.endpoint())
        self.assertEqual(asr.final(), "")
        asr._stream.accept_waveform.assert_not_called()

        # A single least-significant-bit sample suffices. Keep the following
        # silent frame in the decoder so that a real utterance can end.
        quiet = silence.copy()
        quiet[0] = -1
        asr.feed(quiet)
        asr.feed(silence)
        self.assertEqual(asr._stream.accept_waveform.call_count, 2)
        self.assertTrue(asr.endpoint())
        self.assertEqual(asr.final(), "不")
        asr.reset()
        self.assertFalse(asr.endpoint())
        self.assertEqual(asr.final(), "")
