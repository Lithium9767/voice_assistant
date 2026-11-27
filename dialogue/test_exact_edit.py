import unittest
from core.interfaces import TurnMessage
from .exact_edit import exact_edit_reply


class SuppliedDraftTests(unittest.TestCase):
    def test_explicit_inline_original(self):
        prompt = '原句是“磁卡 003 由林杉保管。”，请将“林杉”改为“钱帆”，其他内容不变。'
        self.assertEqual(exact_edit_reply([], prompt), "磁卡 003 由钱帆保管。")

    def test_use_complete_original_after_interruption(self):
        history = [TurnMessage("user", "通知原文：“在东厅集合，携带相机。”"),
                   TurnMessage("assistant", "在东厅集合，【被用户打断】", True)]
        self.assertEqual(exact_edit_reply(history, '把“东厅”改成“北厅”'), "在北厅集合，携带相机。")

    def test_ignore_unrelated_older_original_and_incomplete_fragment(self):
        h = [TurnMessage("user", '草稿是“上午在青台集合。”'), TurnMessage("assistant", "好。"),
             TurnMessage("user", "换一个话题吧。"), TurnMessage("assistant", "正在青台【被用户打断】", True)]
        self.assertIsNone(exact_edit_reply(h, '请把“青台”换成“古城”'))

    def test_newer_complete_assistant_draft_wins(self):
        h = [TurnMessage("user", "原句是“昨天要去东湖。”"), TurnMessage("assistant", "三人周一去东湖。")]
        self.assertEqual(exact_edit_reply(h, "将‘东湖’改成‘南湖’，重说整句。"), "三人周一去南湖。")

    def test_retime_using_only_confirmed_user_location(self):
        cases = [("我们在正厅碰头。", "把集合时间挪到下周四上午九点半，地点不变。", "我们下周四上午九点半在正厅见。"),
                 ("地点是西区一号楼。", "请改到明天15:30，地点照旧。", "我们明天15:30在西区一号楼见。")]
        for premise, prompt, expected in cases:
            h = [TurnMessage("user", premise), TurnMessage("assistant", "也许可以去另一栋楼。【被用户打断】", True)]
            self.assertEqual(exact_edit_reply(h, prompt), expected)
        h = [TurnMessage("user", "我跟大家约了博物馆。"), TurnMessage("user", "在南门见。")]
        self.assertEqual(exact_edit_reply(h, "改为周一早上八点，地点还是原来的。"), "我们周一早上八点在博物馆南门见。")

    def test_multiple_unknown_or_conditional_venues_do_not_trigger(self):
        p = "改为周三下午四点，地点照旧。"
        for line in ["在西门或者东门集合。", "我们在南楼集合，也在北楼集合。", "可能在东苑集合。", "在什么地方集合？"]:
            self.assertIsNone(exact_edit_reply([TurnMessage("user", line)], p), line)
        self.assertIsNone(exact_edit_reply([TurnMessage("assistant", "在南厅碰头。")], p))
        self.assertIsNone(exact_edit_reply([TurnMessage("user", "在西门集合。")], "改为周三下午四点，带上借用卡。"))


if __name__ == "__main__":
    unittest.main()
