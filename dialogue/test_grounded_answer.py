"""A reference answer can only reach TTS after its facts have been checked."""

import unittest
from .grounded_answer import grounded_messages, ready_to_speak, verified_stream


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
        for text in ('请前往“前往村”。', "周日休息。周一开门。", "开放时间 10:20。", "请勿\n拆封。",
                     "请于周六提交至北门。", "", "东门，西门，南门。"):
            self.assertIsNone(ready_to_speak(text))


if __name__ == "__main__":
    unittest.main()
