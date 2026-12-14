"""Offline regression tests for live dialogue; no weights or network needed."""
import unittest
from unittest.mock import patch

from core.interfaces import TurnMessage
from .confirmed_edits import updated_reply
from .native_dialogue import NativeDialogue
from .turn_guidance import independent_question


def users(*texts):
    return [TurnMessage("user", text) for text in texts]


class LiveEdits(unittest.TestCase):
    def setUp(self):
        self.live = NativeDialogue(0, "test", 96, live_profile=True)
        self.addCleanup(self.live.close)
        self.event = "烘焙课周一下午两点，在厨房集合，每组四个纸杯。"

    def test_multi_edit_keeps_other_fields(self):
        reply = updated_reply(users(self.event), "日期改成周四，数量加到六个，其余照旧，把安排说一遍。")
        self.assertEqual(reply, "烘焙课周四下午两点，在厨房集合，每组六个纸杯。")

    def test_mixed_request_and_confirmation(self):
        history = users("日期是周五，格式为WAV，每人交五句。", "日期改到周二，格式能换成MP3吗？")
        self.assertEqual(updated_reply(history, "重新念一遍。"), "日期是周二，格式为WAV，每人交五句。")
        self.assertEqual(updated_reply(history, "那就换吧。"), "日期是周二，格式为MP3，每人交五句。")
        self.assertEqual(updated_reply(history, "不改了。"), "日期是周二，格式为WAV，每人交五句。")

    def test_proposal_does_not_commit(self):
        self.assertEqual(updated_reply(users(self.event), "日期改成周日吗？"), "确认要把日期改成周日吗？")
        self.assertEqual(updated_reply(users(self.event, "日期改成周日吗？"), "哪天？"), "周一。")

    def test_conflicting_proposals_require_clarification(self):
        history = users(self.event, "日期能否改到周三？数量可以改到七个吗？")
        self.assertIn("确认", updated_reply(history, "就按那个改吧。"))

    def test_assistant_is_not_a_source(self):
        history = users(self.event) + [TurnMessage("assistant", "建议日期改到周四。")]
        self.assertIsNone(updated_reply(history, "那就换吧。"))

    def test_ambiguous_or_partial_edits_fall_through(self):
        for q in ("日期改成周日，人数不够怎么办，念一遍。", "日期改到周一，日期改到周四。",
                  "日期改成周三，数量改成两斤，念一遍。", "删除日期，念一遍。",
                  "日期改成周六，不要念一遍。"):
            self.assertIsNone(updated_reply(users(self.event), q))
        self.assertIsNone(updated_reply(users("周二到店，周五离店。"), "日期改到周三，说一遍。"))

    def test_explicit_removal(self):
        self.assertEqual(updated_reply(users("负责人是小林，地点是会场。"),
                                       "删除负责人，再说一遍。"), "地点是会场。")

    def test_only_requested_field(self):
        self.assertEqual(updated_reply(users(self.event, "地点换到餐厅。"), "现在在哪儿集合？"), "餐厅。")

    def test_cancel_before_first_chunk(self):
        stream = self.live.stream(users(self.event), "日期改到周三，数量换成两个，念一遍。")
        self.live.cancel()
        self.assertEqual(list(stream), [])

    def test_recipe_request_does_not_resend_old_ingredient(self):
        with patch.object(self.live, "_generate", return_value=iter(["好"])) as generate:
            self.live.stream(users("厨房里有芹菜、黄瓜和香菜。"), "去掉香菜，用剩下的两样怎么做？")
            messages = generate.call_args.args[0]
            self.assertNotIn("香菜", str(messages))
            self.assertIn("芹菜、黄瓜", str(messages))

    def test_no_invented_forecast(self):
        self.assertIn("离线", "".join(self.live.stream([], "成都明天气温多少度？")))
        with patch.object(self.live, "_generate", return_value=iter(["好"])) as generate:
            self.live.stream([], "为什么会下雨？")
            generate.assert_called_once()

    def test_new_subject_or_continuation(self):
        h = users("聊聊钢琴。")
        self.assertEqual(independent_question(h, "怎么煮粥？"), "怎么煮粥？")
        for prev, query in [("我不吃海鲜。", "怎么做虾仁？"), ("接下来都用英文回答。", "怎么煮粥？"),
                            ("今天谈木工。", "怎么做这个？"), ("我想学煮粥。", "怎么煮粥？"),
                            ("家里只有小米。", "怎么做早餐？")]:
            self.assertIsNone(independent_question(users(prev), query))
