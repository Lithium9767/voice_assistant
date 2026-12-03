import unittest

import numpy as np

from asr.bench_d6_gate import choose_limit, replay, select_clips, summarize
from core.config import load_config
from tests.test_duplex_modes import _StubASR, _ThresholdVAD


class TestReplayProtocol(unittest.TestCase):
    def test_scan_excludes_holdout_and_fixed_run_keeps_split(self):
        manifest = [
            {"成员": f"成员（{speaker}）", "标签": label, "标准提示词": text,
             "整理后文件": f"clips/{speaker}_{label}.wav"}
            for speaker in ("m3", "m5")
            for label, text in (("backchannel", "嗯"), ("barge_in", "停一下"))
        ]
        dev = select_clips(manifest, ["m3"], ["m5"], fixed=False)
        self.assertEqual([r["member"] for r in dev], ["m3", "m3"])
        final = select_clips(manifest, ["m3"], ["m5"], fixed=True)
        self.assertEqual([r["split"] for r in final], ["development"] * 2 + ["holdout"] * 2)
        with self.assertRaises(ValueError):
            select_clips(manifest, ["m3"], ["m3"], fixed=False)
        with self.assertRaises(ValueError):
            select_clips(manifest[:-1], ["m3"], ["m5"], fixed=True)
        with self.assertRaises(ValueError):
            select_clips(manifest + manifest[:1], ["m3"], ["m5"], fixed=False)
        for invalid in ("C:/escape.wav", "C:escape.wav", "//host/share/clip.wav", "../outside.wav"):
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                select_clips([{**manifest[0], "整理后文件": invalid}, *manifest[1:]], ["m3"], ["m5"], fixed=True)

    def test_selection_is_strict_requires_all_hits_and_ignores_holdout(self):
        summary = dict(max_ms=850, split="development", backchannels=16,
                       false_stops=1, interruptions=12, hits=12, unresolved=0)
        rows = [summary, {**summary, "max_ms": 1000}, {**summary, "split": "holdout", "max_ms": 600},
                {**summary, "max_ms": 700, "backchannels": 10},  # exactly 10% does not qualify
                {**summary, "max_ms": 750, "hits": 11}, {**summary, "max_ms": 800, "unresolved": 1}]
        self.assertEqual(choose_limit(rows), 850)
        self.assertIsNone(choose_limit([]))
        self.assertIsNone(choose_limit([{**summary, "interruptions": 0, "hits": 0}]))
        self.assertEqual(summarize([dict(label="backchannel", action="unresolved")])["unresolved"], 1)

    def test_digital_replay_uses_semantic_gate_and_file_clock(self):
        config = load_config()
        for value, action in ((3000, "continue"), (4000, "interrupt")):
            with self.subTest(action=action):
                pcm = np.full(5 * 320, value, dtype=np.int16)
                result = replay(pcm, config, _ThresholdVAD(), _StubASR())
                self.assertEqual(result["action"], action)
                self.assertEqual(result["duck_at_ms"], 100)
                self.assertGreater(result["decision_at_ms"], result["duck_at_ms"])
