"""成员 1：WeNetASR 封装、端点检测与 CER 指标单元测试（零权重可离线运行）。"""

from __future__ import annotations

import unittest

import numpy as np

from asr.bench_asr import compute_cer, normalize_text
from asr.wenet_asr import WeNetASR, compute_rms
from core.interfaces import ASR, FRAME_SAMPLES


class TestASRMetrics(unittest.TestCase):
    def test_normalize_and_exact_cer(self):
        self.assertEqual(normalize_text("树莓派，是什么！？"), "树莓派是什么")
        cer, dist, n = compute_cer("树莓派是什么？", "树莓派是什么")
        self.assertEqual(dist, 0)
        self.assertEqual(n, 6)
        self.assertAlmostEqual(cer, 0.0)

    def test_cer_substitution_and_deletion(self):
        cer, dist, n = compute_cer("简单介绍一下树莓派是什么", "简单介绍一下树莓牌是什么")
        self.assertEqual(dist, 1)
        self.assertEqual(n, 12)
        self.assertAlmostEqual(cer, 1 / 12, places=4)


class TestWeNetASRAdapter(unittest.TestCase):
    def test_interface_and_energy_endpointing(self):
        captured = {}

        def fake_decode(pcm16: np.ndarray) -> str:
            captured["samples"] = len(pcm16)
            return "天津大学在哪里"

        asr = WeNetASR(
            _decoder_fn=fake_decode,
            energy_threshold=0.02,
            min_speech_ms=100,
            silence_ms=120,
        )
        self.assertIsInstance(asr, ASR)

        silence = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        speech = (np.ones(FRAME_SAMPLES, dtype=np.int16) * 3000)
        self.assertLess(compute_rms(silence), 0.001)
        self.assertGreater(compute_rms(speech), 0.05)

        # Leading silence should not trigger endpoint
        for _ in range(10):
            asr.feed(silence)
        self.assertFalse(asr.endpoint())

        # 6 frames of speech (120ms >= 100ms)
        for _ in range(6):
            asr.feed(speech)
        self.assertFalse(asr.endpoint())

        # 6 frames of trailing silence (120ms >= 120ms) -> endpoint triggers
        for _ in range(6):
            asr.feed(silence)
        self.assertTrue(asr.endpoint())

        text = asr.final()
        self.assertEqual(text, "天津大学在哪里")
        self.assertEqual(captured["samples"], 12 * FRAME_SAMPLES)

        # Reset clears buffer & endpoint state
        asr.reset()
        self.assertFalse(asr.endpoint())
        self.assertEqual(asr.final(), "")


if __name__ == "__main__":
    unittest.main()
