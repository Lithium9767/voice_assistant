import unittest

import numpy as np

from asr.beamforming import delay_and_sum, estimate_doa_gcc_phat
from asr.bench_beamforming import ratio_db, segment_snr, synthetic_source


class TestReSpeakerBeamforming(unittest.TestCase):
    def test_dominant_target_in_orthogonal_interference(self):
        target = synthetic_source(0, seed=37, amplitude=0.6)
        background = synthetic_source(90, seed=83, amplitude=0.26)
        direction = estimate_doa_gcc_phat(target + background)
        self.assertLess(abs((direction + 180) % 360 - 180), 15)
        before = ratio_db(target[:, 0], background[:, 0])
        after = ratio_db(delay_and_sum(target, direction), delay_and_sum(background, direction))
        self.assertGreaterEqual(after - before, 3)

    def test_off_axis_and_wraparound_angles_in_other_sample_rate(self):
        for angle in (83, 172, 246, 353):
            with self.subTest(angle=angle):
                signal = synthetic_source(angle, seed=5, amplitude=0.6, sr=8000)
                direction = estimate_doa_gcc_phat(signal, sr=8000)
                self.assertLess(abs((direction - angle + 180) % 360 - 180), 5)

    def test_first_six_microphones_and_pcm16_output(self):
        data = synthetic_source(125, seed=2, amplitude=0.2)
        data = np.rint(data * 32768).astype(np.int16)
        with_echo = np.pad(data, ((0, 0), (0, 2)), constant_values=32767)
        self.assertEqual(estimate_doa_gcc_phat(data), estimate_doa_gcc_phat(with_echo))
        mono = delay_and_sum(with_echo, 125)
        self.assertEqual(mono.dtype, np.int16)
        self.assertEqual(mono.shape, (len(data),))
        np.testing.assert_array_equal(mono, delay_and_sum(data.astype(float) / 32768, 125))

    def test_silence_has_no_bearing_and_zero_output(self):
        pcm = np.zeros((512, 6), dtype=np.int16)
        with self.assertRaises(ValueError):
            estimate_doa_gcc_phat(pcm)
        self.assertFalse(np.any(delay_and_sum(pcm, 90)))
        with self.assertRaises(ValueError):
            delay_and_sum(pcm[:, :4], 0)

    def test_segment_snr_requires_positive_excess_over_background(self):
        noise = np.ones(64)
        samples = np.concatenate((2 * noise, noise))
        self.assertAlmostEqual(segment_snr(samples, slice(0, 64), slice(64, 128)), 10 * np.log10(3))
        self.assertIsNone(segment_snr(samples, slice(64, 128), slice(0, 64)))


if __name__ == "__main__":
    unittest.main()
