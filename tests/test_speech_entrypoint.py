"""Exercise the normal live entry point without opening an audio device or loading weights."""

import io
import importlib
import json
import queue
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from dataclasses import replace
from pathlib import Path
from threading import Event
from unittest.mock import Mock, call, patch

import numpy as np

import run_pi_offline as app
from core.config import load_config
from core.interfaces import FRAME_SAMPLES
from tests.test_duplex_modes import (
    _DuckingPlayer, _StubASR, _StubDialogue, _StubQA, _StubRouter, _StubTTS, _ThresholdVAD,
)


class SpeechEntryPointTests(unittest.TestCase):
    def test_reset_discards_unconsumed_audio_without_reloading_weights(self):
        # Ducking may abandon a stream before the recognizer sees an endpoint.
        with patch.dict(sys.modules, {"sherpa_onnx": Mock(), "soundfile": Mock()}):
            adapter = importlib.import_module("asr.sherpa_asr").SherpaStreamingASR
            asr = adapter.__new__(adapter)
            recognizer = Mock()
            old_stream = object()
            asr._rec, asr._stream = recognizer, old_stream
            asr.reset()
            self.assertIs(asr._rec, recognizer)
            self.assertIs(asr._stream, recognizer.create_stream.return_value)
            self.assertIsNot(asr._stream, old_stream)

    def test_hotwords_follow_yaml_into_asr(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            config_path = folder / "custom.yaml"
            (folder / "words.txt").write_text("加 油 站", encoding="utf-8")
            speech = Mock()
            with (patch.dict(sys.modules, {"asr.sherpa_asr": speech}),
                  patch("qa.local_qa.LocalQA"), patch("qa.local_qa.IntentRouter"),
                  patch.object(app, "build_dialogue"), patch.object(app, "build_tts"),
                  redirect_stdout(io.StringIO())):
                for value, expected in (("words.txt", str(folder / "words.txt")), ("null", ""), ("''", "")):
                    config_path.write_text(f"asr: {{hotwords_file: {value}}}", encoding="utf-8")
                    app.build_models(load_config(config_path))
                    self.assertEqual(speech.SherpaStreamingASR.call_args.kwargs["hotwords_file"], expected)
                config_path.write_text("asr: {hotwords_file: absent.txt}", encoding="utf-8")
                with self.assertWarnsRegex(UserWarning, "absent.txt"):
                    app.build_models(load_config(config_path))
                self.assertEqual(speech.SherpaStreamingASR.call_args.kwargs["hotwords_file"], "")

        self.assertTrue(load_config().hotwords_file.is_file())

    def test_multi_keeps_wake_word_gate(self):
        config = load_config(Path(app.__file__).with_name("config.multi.yaml"))
        with patch("qa.kws.WakeWordSpotter") as spotter:
            options = app.live_options(config, _StubQA(), _StubDialogue())
        self.assertIs(options["kws"], spotter.return_value)
        self.assertNotIn("backchannel_filter", options)
        self.assertNotIn("qa_reply_stream", options)

    def test_live_matcha_uses_three_threads_and_vits_keeps_four(self):
        speech = Mock()
        speech.SherpaMatchaTTS.MODEL_FILES = ("model.onnx",)
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {"tts.sherpa_tts": speech}):
            root = Path(tmp)
            app.build_tts(root, live=True)
            self.assertEqual(speech.SherpaVitsTTS.call_args.kwargs["num_threads"], 4)
            matcha_dir = root / "matcha-icefall-zh-baker"
            matcha_dir.mkdir()
            (matcha_dir / "model.onnx").touch()
            app.build_tts(root, live=True)
            self.assertEqual(speech.SherpaMatchaTTS.call_args.kwargs["num_threads"], 3)
            speech.SherpaMatchaTTS.return_value.warmup.assert_called_once_with()

    def test_warmup_drains_real_mic_queue_after_playback_and_resets_detectors(self):
        recorder = Mock()
        with patch.dict(sys.modules, {"sherpa_onnx": Mock(), "soundfile": Mock()}):
            mic_class = importlib.import_module("asr.sherpa_asr").SoundDeviceMic
        mic = mic_class.__new__(mic_class)
        mic._q = queue.Queue()
        mic._closed = False
        mic._q.put_nowait("old audio")
        greeting = "你好，我是小派，可以和我对话了"
        recorder.tts.synth.return_value = ([1], [2])

        def finish_playback(timeout):
            self.assertEqual(timeout, 10.0)
            recorder.player.on_sentence_done.call_args.args[0](0, greeting)

        def capture_tail(duration):
            self.assertEqual(duration, 0.25)
            mic._q.put_nowait("greeting echo")

        recorder.player.wait_idle.side_effect = finish_playback
        with patch.object(app.time, "sleep", side_effect=capture_tail):
            app._warmup_live_aec(mic, recorder.player, recorder.tts, recorder.vad,
                                 recorder.asr, recorder.kws, recorder.logger)
        recorder.assert_has_calls([
            call.tts.synth(greeting),
            call.player.play([1], sentence_id=0, sentence_text=greeting),
            call.player.play([2], sentence_id=0, sentence_text=greeting),
            call.player.mark_sentence_end(0, greeting),
            call.player.wait_idle(timeout=10.0),
            call.vad.reset(), call.asr.reset(), call.kws.reset(),
            call.logger.event("aec_warmup_done", text=greeting),
        ])
        mic._q.put_nowait("first user frame")
        self.assertEqual(mic.read(), "first user frame")

    def test_stalled_greeting_closes_devices_without_starting_engine(self):
        with tempfile.TemporaryDirectory() as tmp:
            config = replace(load_config(), log_dir=Path(tmp))
            mic, player = Mock(), Mock()
            audio = Mock(SoundDeviceMic=lambda: mic)
            output = Mock(SoundDevicePlayer=lambda **_: player)
            models = (_ThresholdVAD(), _StubASR(), _StubRouter(), _StubQA(), _StubDialogue(), _StubTTS())
            with (patch.dict(sys.modules, {"asr.sherpa_asr": audio, "tts.sherpa_tts": output}),
                  patch.object(app, "VoiceAssistantEngine") as engine,
                  patch.object(app.time, "monotonic", side_effect=[0.0, 10.0]),
                  redirect_stdout(io.StringIO()), self.assertRaises(TimeoutError)):
                app._run_live(config, models)
            player.close.assert_called_once()
            mic.close.assert_called_once()
            engine.assert_not_called()
            log = next(Path(tmp).glob("*.jsonl")).read_text(encoding="utf-8")
            self.assertNotIn("aec_warmup_done", log)

    def run_single(self, utterance, *, interrupt_frames=6):
        # Wait for the first real engine playback event before injecting the interruption.
        playback_started = Event()
        silence = np.zeros(FRAME_SAMPLES, dtype=np.int16)
        first = np.full_like(silence, 2000)
        interrupt = np.full_like(silence, utterance)

        def frames():
            yield from [first] * 4 + [silence] * 3
            self.assertTrue(playback_started.wait(3), "First reply did not start")
            yield from [silence] * 45 + [interrupt] * interrupt_frames + [silence] * 40

        source = Mock()
        stream = frames()
        source.read.side_effect = lambda: next(stream, None)
        player = _DuckingPlayer()
        original_play = player.play

        def play(*args, **kwargs):
            original_play(*args, **kwargs)
            if kwargs.get("sentence_id") != 0:
                playback_started.set()

        player.play = play
        original_end = player.mark_sentence_end

        def mark_end(sentence_id, text):
            original_end(sentence_id, text)
            if sentence_id == 0:  # Complete the greeting before simulating live turns.
                player._cb(sentence_id, text)
                player._idle_ev.set()

        player.mark_sentence_end = mark_end
        models = (_ThresholdVAD(), _StubASR(), _StubRouter(), _StubQA(), _StubDialogue(), _StubTTS())
        with tempfile.TemporaryDirectory() as tmp:
            config = replace(load_config(), log_dir=Path(tmp))
            with (patch.object(app, "build_models", return_value=models),
                  patch.dict(sys.modules, {"asr.sherpa_asr": Mock(SoundDeviceMic=lambda: source),
                                           "tts.sherpa_tts": Mock(SoundDevicePlayer=lambda **_: player)}),
                  redirect_stdout(io.StringIO())):
                app.run_live(config)
            log = next(Path(tmp).glob("*.jsonl")).read_text(encoding="utf-8")
        return player, [json.loads(line) for line in log.splitlines()]

    def test_live_acknowledgement_restores_volume(self):
        player, events = self.run_single(3000)  # fixture ASR produces 嗯嗯
        self.assertEqual([e["text"] for e in events if e["event"] == "backchannel_ignored"], ["嗯嗯"])
        self.assertFalse(any(e["event"] == "barge_in_triggered" for e in events))
        self.assertEqual(player.gains, [0.3, 1.0])

    def test_live_substantive_interruption_stops_playback_and_starts_second_turn(self):
        player, events = self.run_single(4000)  # fixture ASR produces 先去加油站
        self.assertIn("semantic_barge_in", [e["reason"] for e in events if e["event"] == "barge_in_triggered"])
        self.assertTrue(any(e["event"] == "asr_final" and e["text"] == "先去加油站" for e in events))
        self.assertGreaterEqual(player.flushed, 1)

    def test_live_short_untranscribed_sound_releases_ducking(self):
        player, events = self.run_single(1500)  # VAD fires, ASR produces no words
        self.assertIn("ducking_no_transcript", [e["event"] for e in events])
        self.assertFalse(any(e["event"] == "barge_in_triggered" for e in events))
        self.assertEqual(player.gains, [0.3, 1.0])

    def test_semantic_trigger_logs_the_text_and_speech_duration_at_decision(self):
        cases = (
            # 5 帧触发压低，在下一帧判定识别结果。
            (4000, 6, "non_backchannel", "先去加油站", 120),
            (1500, 43, "max_ms_timeout", "", 860),
        )
        for amplitude, frames, sub_reason, text, duration in cases:
            with self.subTest(sub_reason=sub_reason):
                _, events = self.run_single(amplitude, interrupt_frames=frames)
                triggers = [event for event in events if event["event"] == "barge_in_triggered"]
                self.assertEqual(len(triggers), 1)
                trigger = triggers[0]
                self.assertEqual(trigger["reason"], "semantic_barge_in")
                self.assertEqual(trigger["sub_reason"], sub_reason)
                self.assertEqual(trigger["partial_text"], text)
                self.assertEqual(trigger["speech_ms"], duration)
