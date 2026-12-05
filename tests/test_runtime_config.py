from contextlib import ExitStack
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

from core.config import load_config
import run_pi_offline as launcher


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

    def test_duplex_timeout_default_and_explicit_override(self):
        self.assertEqual(self.read("{}").duplex_options["backchannel_max_ms"], 850)
        self.assertEqual(self.read("duplex: {backchannel_max_ms: 700}").duplex_options["backchannel_max_ms"], 700)

    def test_audio_contract_cannot_be_overridden(self):
        with self.assertRaisesRegex(ValueError, "audio.frame_ms"):
            self.read("audio: {frame_ms: 10}\n")

    def test_other_log_formats_are_rejected(self):
        with self.assertRaisesRegex(ValueError, "logging.format"):
            self.read("logging: {format: text}\n")

    def test_dialogue_defaults_and_invalid_backend(self):
        default = self.read("{}")
        self.assertEqual(default.dialogue_options["backend"], "llama_cpp")
        with patch.dict(sys.modules, {"dialogue.local_llm": MagicMock()}) as modules:
            model = launcher.build_dialogue(default)
            factory = modules["dialogue.local_llm"].LocalLlamaDialogue
            self.assertIs(model, factory.return_value)
            self.assertEqual(factory.call_args.kwargs["model_path"], default.dialogue_options["model_path"])
        with self.assertRaisesRegex(ValueError, "dialogue.backend"):
            self.read("dialogue: {backend: unknown}\n")
        for invalid in ("threads: 0", "max_tokens: -1", "n_ctx: 100"):
            with self.subTest(invalid=invalid), self.assertRaisesRegex(ValueError, "dialogue[.]"):
                self.read("dialogue: {" + invalid + "}\n")

    def test_native_process_lifetime_through_both_entry_points(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            model, binary = root / "model.gguf", root / "llama-server"
            model.touch()
            binary.touch()
            path = root / "runtime.yaml"
            path.write_text("dialogue: {backend: llama_server, model_path: model.gguf, server_bin: llama-server}\n",
                            encoding="utf-8")
            config = load_config(path)
            self.assertEqual(config.dialogue_options, {
                "backend": "llama_server", "model_path": str(model), "server_bin": str(binary),
                "threads": 3, "n_ctx": 512, "max_tokens": 48,
            })
            for run, runner, failure in (
                (launcher.run_demo_bargein, "_run_demo", None),
                (launcher.run_live, "_run_live", KeyboardInterrupt()),
                (launcher.run_live, "build_tts", RuntimeError("TTS initialization failed")),
                (launcher.run_live, "warm_prefix", TimeoutError("prefix timed out")),
            ):
                with self.subTest(runner=runner), ExitStack() as patches:
                    patches.enter_context(patch.dict(sys.modules, {
                        "asr.sherpa_asr": MagicMock(), "qa.local_qa": MagicMock(),
                    }))
                    popen = patches.enter_context(patch("dialogue.native_dialogue.subprocess.Popen"))
                    patches.enter_context(patch("dialogue.native_dialogue._wait_for_model"))
                    warm = patches.enter_context(patch("dialogue.native_dialogue.NativeDialogue.warm_prefix"))
                    if runner != "build_tts":
                        patches.enter_context(patch.object(launcher, "build_tts"))
                    action = warm if runner == "warm_prefix" else patches.enter_context(patch.object(launcher, runner))
                    child = popen.return_value
                    child.poll.return_value = None

                    def inside_session(*args, **kwargs):
                        child.terminate.assert_not_called()
                        if failure is not None:
                            raise failure

                    action.side_effect = inside_session
                    if failure is None:
                        run(config)
                    else:
                        with self.assertRaises(type(failure)):
                            run(config)
                    argv = popen.call_args.args[0]
                    self.assertEqual(argv[:3], [str(binary), "-m", str(model)])
                    for flag, expected in (("--ctx-size", "512"), ("--threads", "3"),
                                           ("--threads-batch", "3"), ("--parallel", "1")):
                        self.assertEqual(argv[argv.index(flag) + 1], expected)
                    self.assertIn("--cache-prompt", argv)
                    warm.assert_called_once()
                    child.terminate.assert_called_once()
                    child.wait.assert_called_once_with(timeout=5)


if __name__ == "__main__":
    unittest.main()
