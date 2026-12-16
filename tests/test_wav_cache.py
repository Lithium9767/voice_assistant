"""FAQ 音频缓存回归测试，不加载模型或打开声卡。"""

import tempfile
import unittest
from pathlib import Path
from threading import Event, Thread
from unittest.mock import Mock, patch

import numpy as np
import soundfile as sf

from tts.wav_cache import WavCachedTTS


class WavCacheTests(unittest.TestCase):
    text = "天津大学位于天津市。"

    def setUp(self):
        root = tempfile.TemporaryDirectory()
        self.addCleanup(root.cleanup)
        self.directory = Path(root.name) / "cache"
        self.samples = np.linspace(-0.9, 0.9, 4901, dtype=np.float32)
        self.engine = Mock(sample_rate=22050)
        self.engine.synth.side_effect = lambda *args, **kwargs: iter(
            [self.samples[:2205], self.samples[2205:]]
        )
        self.cache = self.wrap()
        self.path = self.cache.cache_path(self.text)

    def wrap(self, voice="matcha-v1"):
        return WavCachedTTS(self.engine, allowed_sentences=[self.text, "另一句。"],
                            voice_signature=voice, cache_dir=self.directory)

    def speak(self, cache=None):
        return np.concatenate(list((cache or self.cache).synth(self.text)))

    def test_streams_first_chunk_then_reuses_lossless_audio_across_instances(self):
        def slow_source(sentence):
            yield self.samples[:2205]
            self.assertTrue(first_returned)
            yield self.samples[2205:]

        first_returned = False
        self.engine.synth.side_effect = slow_source
        source = self.cache.synth(self.text)
        np.testing.assert_array_equal(next(source), self.samples[:2205])
        self.assertFalse(self.path.exists())
        first_returned = True
        list(source)
        self.assertEqual(sf.info(self.path).subtype, "FLOAT")
        warm = list(self.wrap().synth(self.text))
        self.assertEqual([len(c) for c in warm], [2205, 2205, 491])
        self.assertEqual(warm[0].dtype, np.float32)
        np.testing.assert_array_equal(np.concatenate(warm), self.samples)
        self.engine.synth.assert_called_once_with(self.text)

    def test_bypass_private_text_and_nondefault_speaker(self):
        for _ in range(2):
            list(self.cache.synth("不属于题库的回复"))
            list(self.cache.synth(self.text, sid=4))
        self.assertFalse(self.directory.exists())
        self.assertEqual(self.engine.synth.call_count, 4)
        self.engine.synth.assert_called_with(self.text, sid=4)

    def test_key_includes_text_voice_and_sample_rate(self):
        self.speak()
        list(self.cache.synth("另一句。"))
        self.speak(self.wrap(voice="other-speed"))
        self.engine.sample_rate = 16000
        self.speak(self.wrap())
        self.assertEqual(self.engine.synth.call_count, 4)
        self.assertEqual(len(list(self.directory.glob("*.wav"))), 4)

    def test_matcha_speaks_faq_numbers_and_skips_old_digit_cache(self):
        cases = {
            "天津公交615路。": "天津公交六一五路。",
            "于2022年8月11日开放。": "于二零二二年八月十一日开放。",
            "卫津路92号，雅观路135号。": "卫津路九十二号，雅观路一百三十五号。",
            "09:30到11:00。": "九点三十分到十一点。",
            "不超过0.1%。": "不超过百分之零点一。",
        }
        cache = WavCachedTTS(self.engine, allowed_sentences=cases, voice_signature="matcha-v1",
                             cache_dir=self.directory)
        for original, spoken in cases.items():
            with self.subTest(original=original):
                self.assertNotEqual(cache.cache_path(original), self.cache.cache_path(original))
                self.assertEqual(cache.cache_path(original), cache.cache_path(spoken))
                list(cache.synth(original))
                self.engine.synth.assert_called_once_with(spoken)
                self.engine.synth.reset_mock()
                list(cache.synth(original))
                self.engine.synth.assert_not_called()
        self.assertEqual(cache.cache_path(self.text), self.cache.cache_path(self.text))

    def test_number_expansion_only_for_allowed_matcha_default_voice(self):
        text = "天津公交615路。"
        for voice, allowed, sid in [
            ("matcha-v1", [], -1), ("vits", [text], -1), ("matcha-v1", [text], 3)
        ]:
            cache = WavCachedTTS(self.engine, allowed_sentences=allowed, voice_signature=voice,
                                 cache_dir=self.directory)
            list(cache.synth(text, sid=sid))
            self.assertEqual(self.engine.synth.call_args.args[0], text)

    def test_abort_miss_or_close_never_caches_prefix(self):
        source = self.cache.synth(self.text)
        next(source)
        source.close()
        self.assertFalse(self.path.exists())
        source = self.cache.synth(self.text)
        next(source)
        self.cache.cancel()
        self.engine.cancel.assert_called_once_with()
        self.assertEqual(list(source), [])
        self.assertFalse(self.path.exists())
        np.testing.assert_array_equal(self.speak(), self.samples)

    def test_cancel_during_blocking_generation_and_after_cache_hit(self):
        started, release = Event(), Event()
        normal = self.engine.synth.side_effect

        def blocked(text):
            started.set()
            release.wait(3)
            yield self.samples

        self.engine.synth.side_effect = blocked
        results = []
        worker = Thread(target=lambda: results.extend(self.cache.synth(self.text)))
        worker.start()
        try:
            self.assertTrue(started.wait(2))
            self.cache.cancel()
        finally:
            release.set()
            worker.join(3)
        self.assertFalse(worker.is_alive())
        self.assertEqual(results, [])
        self.assertFalse(self.path.exists())
        self.engine.synth.side_effect = normal
        self.speak()
        hit = self.cache.synth(self.text)
        next(hit)
        self.cache.cancel()
        np.testing.assert_array_equal(self.speak(), self.samples)
        self.assertEqual(list(hit), [])
        self.assertEqual(self.engine.synth.call_count, 2)

    def test_truncated_or_incompatible_wav_is_replaced(self):
        self.speak()
        self.path.write_bytes(self.path.read_bytes()[:-100])
        np.testing.assert_array_equal(self.speak(), self.samples)
        sf.write(self.path, self.samples, 16000)
        np.testing.assert_array_equal(self.speak(), self.samples)
        self.path.write_bytes(b"corrupt")
        np.testing.assert_array_equal(self.speak(), self.samples)
        np.testing.assert_array_equal(self.speak(), self.samples)
        self.assertEqual(self.engine.synth.call_count, 4)

    def test_failed_atomic_publish_keeps_playback_and_removes_temp(self):
        with patch("tts.wav_cache.os.replace", side_effect=PermissionError("read only")), \
                self.assertLogs("tts.wav_cache", level="WARNING"):
            np.testing.assert_array_equal(self.speak(), self.samples)
        self.assertEqual(list(self.directory.iterdir()), [])
        self.samples = np.array([0, -32768, 32767], dtype=np.int16)
        self.speak()
        self.assertEqual(self.speak().dtype, np.int16)
        np.testing.assert_array_equal(self.speak(), self.samples)
        self.assertEqual(self.engine.synth.call_count, 2)

    def test_cancel_during_write_preserves_normal_playback_without_publishing(self):
        save_audio = sf.write

        def cancel_after_write(*args, **kwargs):
            save_audio(*args, **kwargs)
            self.cache.cancel()

        with patch("tts.wav_cache.sf.write", side_effect=cancel_after_write):
            np.testing.assert_array_equal(self.speak(), self.samples)
        self.assertEqual(list(self.directory.iterdir()), [])
        np.testing.assert_array_equal(self.speak(), self.samples)
        self.assertTrue(self.path.is_file())
