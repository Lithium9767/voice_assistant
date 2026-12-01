"""Check exact revisions of spoken text and cancellation of a non-generative reply."""

import unittest

from core.interfaces import TurnMessage
from dialogue.exact_edit import exact_edit_reply
from dialogue import test_local_llm
from dialogue.local_llm import _spoken_chunks, _unchanged_details


class RevisionTests(unittest.TestCase):
    def test_no_thinking_content_reaches_audio_across_any_chunk_boundary(self):
        source = "先听我说。<think>中间的推理。还有一句！</think>完成了。第三句。"
        for width in range(1, len(source) + 1):
            pieces = (source[i:i + width] for i in range(0, len(source), width))
            self.assertEqual("".join(_spoken_chunks(pieces)), "先听我说。完成了。")
        self.assertEqual("".join(_spoken_chunks(iter(["<think>未闭合。"]))), "")
        self.assertEqual("".join(_spoken_chunks(iter(["加油😊！温度是 31℃。"]))), "加油！温度是 31℃。")

    def test_copy_hints_come_from_user_constraints_for_a_time_only_change(self):
        history = [
            TurnMessage("user", "每桌放十二份资料，用 CSV。"),
            TurnMessage("assistant", "我建议再做三册 DOCX。"),
            TurnMessage("user", "原定周一上午送到，不用 PDF。"),
        ]
        self.assertEqual(_unchanged_details(history, "时间改成周二九点，其余不变。"),
                         ["每桌放十二份", "CSV"])
        self.assertEqual(_unchanged_details(history, "时间改成周二九点，换成四份，其余不变。"), [])
        self.assertEqual(_unchanged_details(history, "先换个话题。"), [])

    def test_unique_literal_edit_preserves_the_rest_and_hides_playback_metadata(self):
        history = [TurnMessage("assistant", "样品“青瓷”装三箱，发往甲区。【被用户打断】", True)]
        self.assertEqual(
            exact_edit_reply(history, "请把“青瓷”替换为“靛青”，其余不变。"),
            "样品“靛青”装三箱，发往甲区。",
        )
        self.assertIn("青瓷", history[0].content)

    def test_ambiguous_matches_and_extra_instructions_use_the_model(self):
        history = [TurnMessage("assistant", "A送到一楼，A也送到二楼。")]
        self.assertIsNone(exact_edit_reply(history, '把"A"换成"B"'))
        self.assertIsNone(exact_edit_reply(history, '把"三楼"换成"四楼"'))
        self.assertIsNone(exact_edit_reply(history, '把"一楼"换成"五楼"，再翻译成英语'))

    def test_exact_reply_obeys_stale_turn_ownership(self):
        dialogue, fake = test_local_llm.LocalDialogueTests().make_dialogue([["上一轮，", "未播出。"]])
        history = [TurnMessage("assistant", "材料送到甲区。")]
        raw = dialogue.stream([], "介绍一下材料")
        self.assertEqual(next(raw), "上一轮，")
        abandoned = dialogue.stream(history, "把“甲区”改成“乙区”")
        current = dialogue.stream(history, "把“甲区”改成“丙区”")
        self.assertEqual(list(abandoned), [])
        self.assertEqual(list(current), ["材料送到丙区。"])
        self.assertEqual(list(raw), [])
        self.assertEqual(len(fake.calls), 1)
        self.assertEqual(fake.closed, ["介绍一下材料"])


if __name__ == "__main__":
    unittest.main()
