from pathlib import Path
import tempfile
import unittest

from core.config import load_config


class RuntimeConfigTests(unittest.TestCase):
    def read(self, content):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "demo.yaml"
            path.write_text(content, encoding="utf-8")
            return load_config(path)

    def test_config_drives_engine_options(self):
        config = self.read(
            "audio: {preroll_sec: 1.1}\n"
            "barge_in: {enabled: false, trigger_frames: 3, vad_threshold: 0.4}\n"
            "streaming: {enabled: false, first_chunk_split_comma: false, min_first_chunk_chars: 8}\n"
            "qa: {score_threshold: 0.75, margin_threshold: 0.12}\n"
            "logging: {dir: demo_logs, format: jsonl}\n"
        )
        self.assertEqual(config.log_dir, Path("demo_logs"))
        self.assertEqual(config.engine_options, {
            "streaming": False,
            "barge_in": False,
            "vad_threshold": 0.4,
            "trigger_frames": 3,
            "preroll_sec": 1.1,
            "qa_score_threshold": 0.75,
            "qa_margin_threshold": 0.12,
            "first_chunk_split_comma": False,
            "min_first_chunk_chars": 8,
        })

    def test_default_qa_threshold(self):
        self.assertEqual(load_config().engine_options["qa_score_threshold"], 0.65)

    def test_audio_contract_cannot_be_overridden(self):
        with self.assertRaisesRegex(ValueError, "audio.frame_ms"):
            self.read("audio: {frame_ms: 10}\n")

    def test_other_log_formats_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "logging.format"):
            self.read("logging: {format: text}\n")


if __name__ == "__main__":
    unittest.main()
