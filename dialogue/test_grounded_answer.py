"""A reference answer can only reach TTS after its facts have been checked."""

import unittest
from unittest.mock import patch
from .grounded_answer import grounded_messages, ready_to_speak, verified_stream
from .native_dialogue import NativeDialogue


class GroundedAnswerTests(unittest.TestCase):
    def test_accepts_only_supported_wording_changes(self):
        ref = "请于周三下午三点前提交至西区 2 号楼。"
        draft = "请在周三下午三点前提交到西区 2 号楼。"
        self.assertEqual(list(verified_stream([draft[:9], draft[9:]], ref, lambda: False)), [draft])
        for wrong in [draft.replace("周三", "周六"), draft.replace("前", "后"), draft.replace("2", "3"),
                      draft.replace("西区 ", ""), draft + "另收五元。"]:
            self.assertEqual(list(verified_stream([wrong], ref, lambda: False)), [draft])

    def test_preserves_negation_identifiers_and_all_source_lines(self):
        reference = "周一不开放。\n上午 09:30 开门。\n票号 A-12/3，费用 3.50 元。"
        expected = reference.replace("\n", "")
        for wrong in [expected.replace("不", ""), expected.replace("-", ""), expected.replace("3.50", "350"),
                      expected.replace("09:30", "0930"), expected.split("。")[0]]:
            self.assertEqual("".join(verified_stream([wrong], reference, lambda: False)), expected)

    def test_cancel_during_validation_releases_nothing(self):
        done = False
        def deltas():
            nonlocal done
            yield "请周三来"
            done = True
            yield "。"
        self.assertEqual(list(verified_stream(deltas(), "请周三来。", lambda: done)), [])

    def test_grounded_model_receives_question_and_reference(self):
        msgs = grounded_messages("在哪里集合？", "请在东区北门集合。")
        self.assertIn("在哪里集合？", msgs[-1]["content"])
        self.assertIn("请在东区北门集合。", msgs[-1]["content"])

    def test_do_not_change_quoted_names(self):
        ref = "请前往“前往远方”展区。"
        invented = "请去“去远方”展区。"
        self.assertEqual(list(verified_stream([invented], ref, lambda: False)), ["请去“前往远方”展区。"])

    def test_soft_wrapped_negation_stays_in_one_clause(self):
        source = "整理时请勿\n拆封。"
        self.assertEqual(list(verified_stream(["整理时请拆封。"], source, lambda: False)), ["整理时请勿拆封。"])

    def test_shortcut_preserves_the_reference_and_defers_complex_sources(self):
        self.assertEqual(ready_to_speak("  南侧周五也不开放  "), "南侧周五也不开放。")
        self.assertEqual(ready_to_speak("要从河边走吗？"), "要从河边走吗？")
        self.assertEqual(ready_to_speak("今天去前往村集合。"), "今天去前往村集合。")
        for text in ('请前往“前往村”。', "周日休息。周一开门。", "请勿\n拆封。",
                     "请于周六提交至北门。", "", "东门，西门，南门。"):
            self.assertIsNone(ready_to_speak(text))

    def test_short_references_keep_literal_values_and_skip_markup(self):
        for text in ("开放时间 10:20。", "仅限 A-7/3，不含 B_2。", "温度为−3.50℃。", "湿度 45%～60%。"):
            with self.subTest(text=text):
                self.assertEqual(ready_to_speak(text), text)
        for text in ("编号见 https://example.org/4。", "答复是 **3.4**。", "请于 9:30 集合。",
                     "先到 3 号门。再到 5 号窗。", "1. 在东门集合。", "- 在 3 号门集合。", "A-12"):
            self.assertIsNone(ready_to_speak(text))

    def test_cancel_before_reading_a_direct_reference_drops_the_old_value(self):
        model = NativeDialogue(0, "unused", 96)
        with patch.object(model, "_deltas", side_effect=AssertionError("unexpected generation")):
            old = model.stream_grounded([], "几号门？", "请到 12 号门。")
            model.cancel()
            self.assertEqual(list(old), [])
            self.assertEqual(list(model.stream_grounded([], "新地点呢？", "请到 3 号门。")), ["请到 3 号门。"])


if __name__ == "__main__":
    unittest.main()
