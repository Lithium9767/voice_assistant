"""Regression checks for the live microphone, backchannels, FAQ and demo shortcuts."""

import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np

from asr.backchannel import RuleBackchannelFilter
from core.demo_dashboard import _DASHBOARD_HTML
from core.interfaces import FRAME_SAMPLES
from qa.local_qa import IntentRouter, LocalQA, load_faq_csv


class LiveInputRegressions(unittest.TestCase):
    def test_mic_overflow_keeps_newest_frames_in_order(self):
        sounddevice = Mock()
        with patch.dict(sys.modules, sounddevice=sounddevice, sherpa_onnx=Mock(), soundfile=Mock()):
            from asr.sherpa_asr import SoundDeviceMic
            mic = SoundDeviceMic()
        self.addCleanup(mic.close)
        callback = sounddevice.InputStream.call_args.kwargs["callback"]
        frame = np.zeros((FRAME_SAMPLES, 1), dtype=np.int16)
        capacity = mic._q.maxsize
        for value in range(capacity + 3):
            frame.fill(value)
            callback(frame, FRAME_SAMPLES, None, None)
        frame.fill(-1)  # The callback must not retain the shared PortAudio buffer.
        self.assertEqual(mic._q.qsize(), capacity)
        self.assertEqual([mic.read()[0] for _ in range(capacity)], list(range(3, capacity + 3)))

    def test_streaming_acknowledgement_does_not_stop_mid_word(self):
        filt = RuleBackchannelFilter(max_ms=850)
        for partial in ("我", "我明", "我明白", "嗯，我明", "哦我明白"):
            self.assertEqual(filt.classify(partial, 360), "undecided", partial)
        self.assertEqual(filt.classify("我明白了。", 600), "backchannel")
        self.assertEqual(filt.classify("嗯，我明白了", 720), "backchannel")
        self.assertEqual(filt.classify("我明天", 360), "barge_in")
        self.assertEqual(filt.classify("帮我", 360), "barge_in")
        self.assertEqual(filt.classify("我明白了，停", 600), "barge_in")
        self.assertEqual(filt.classify("我明", 850), "barge_in")

    def test_exact_faq_avoids_ambiguous_retrieval_only_for_verbatim_question(self):
        with tempfile.TemporaryDirectory() as name:
            faq = Path(name) / "small.csv"
            faq.write_text("介绍一下北洋园校区,校区简介\n介绍一下北洋园校区食堂,食堂简介\n", encoding="utf-8")
            qa = LocalQA(csv_path=faq, include_builtin=False, tokenize_mode="char", calibrate=False)
            router = IntentRouter(qa=qa)
            with patch.object(qa.retriever, "score_all", return_value=np.array([0.98, 0.97])) as scores:
                self.assertEqual(router.route("介绍一下北洋园校区"), "qa")
                self.assertEqual(qa.answer(" 介绍一下北洋园校区 "), ("校区简介", 1.0, 1.0))
                scores.assert_not_called()
                _, _, margin = qa.answer("介绍一下北洋园")
                scores.assert_called_once()
                self.assertLess(margin, 0.1)

    def test_spoken_campus_questions_use_the_matched_faq_only(self):
        from core.engine import _correct_asr_names

        qa = LocalQA(tokenize_mode="char", calibrate=False)
        router = IntentRouter(qa=qa)
        questions = {
            "请介绍一下未经路校区的求室去餐厅": "介绍一下卫津路校区求是餐厅",
            "请你简单介绍一下卫津路校区的求是餐厅。": "介绍一下卫津路校区求是餐厅",
            "请介绍一下天津大学": "天津大学在哪里",
            "介绍一下六一五路公交": "介绍一下615路公交",
            "简单介绍一下书没派": "树莓派是什么",
        }
        for spoken, canonical in questions.items():
            corrected = _correct_asr_names(spoken)
            self.assertEqual(router.route(corrected), "qa")
            self.assertIsNotNone(qa.exact_answer(corrected))
            self.assertEqual(qa.exact_answer(corrected), qa.exact_answer(canonical))
        self.assertIsNone(qa.exact_answer("请介绍一下天津大学今年的招生计划"))
        self.assertIsNone(qa.exact_answer("不想了解卫津路校区的求是餐厅"))
        self.assertEqual(_correct_asr_names("未经许可不得进入"), "未经许可不得进入")

    def test_partial_metadata_preserves_faq_order_and_categories(self):
        with tempfile.TemporaryDirectory() as name:
            data = Path(name)
            faq = data / "faq.csv"
            faq.write_text("问题甲,答甲\n问题乙,答乙\n介绍615路,答丙\n校区,答丁\n", encoding="utf-8")
            (data / "faq_meta.csv").write_text(
                "id,question,category\n1,问题乙,图书馆\n0,问题甲,教务选课\n", encoding="utf-8"
            )
            (data / "peiyang_wiki_faq_meta.csv").write_text(
                "id,category,question,answer,url\n0,公共交通,介绍 615 路,答丙,\n", encoding="utf-8"
            )
            self.assertEqual(load_faq_csv(faq), [
                ("问题甲", "答甲", "教务选课"), ("问题乙", "答乙", "图书馆"),
                ("介绍615路", "答丙", "公共交通"), ("校区", "答丁", "天大校园"),
            ])

    @unittest.skipUnless(shutil.which("node"), "Node.js required to exercise dashboard shortcuts")
    def test_dashboard_ignores_held_keys_and_modifier_shortcuts(self):
        start = _DASHBOARD_HTML.index('document.addEventListener("keydown"')
        end = _DASHBOARD_HTML.index("\n});", start) + 4
        script = """
            const events = [];
            const toggleShortcut = () => events.push("mode");
            const clearHistory = () => events.push("clear");
            const document = {addEventListener(_, handler) {
              for (const key of ["M", "c"]) {
                handler({key});
                for (const flag of ["repeat", "ctrlKey", "metaKey", "altKey"])
                  handler({key, [flag]: true});
              }
            }};
        """ + _DASHBOARD_HTML[start:end] + '\nconsole.log(events.join(","));'
        result = subprocess.run(["node", "-e", script], check=True, capture_output=True, text=True)
        self.assertEqual(result.stdout.strip(), "mode,clear")
