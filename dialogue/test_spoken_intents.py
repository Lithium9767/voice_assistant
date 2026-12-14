"""Check intent, scope and preservation of the original utterance."""
import unittest

from core.interfaces import TurnMessage
from .confirmed_edits import updated_reply
from .literal_tasks import verbatim_reply
from .spoken_math import exact_math_reply


class SpokenIntentTests(unittest.TestCase):
    def setUp(self):
        self.history = [TurnMessage("user", "读书会周二上午九点，在西楼集合，每人带三本书。", False)]

    def test_infer_edit_fields_from_values(self):
        for request in ("移到星期五，数量按七本准备，其余都保持原样，再念一遍。",
                        "日子调整至星期五，数量调整为七本，完整说一遍。"):
            self.assertEqual(updated_reply(self.history, request),
                             "读书会星期五上午九点，在西楼集合，每人带七本书。")

    def test_do_not_commit_proposals_or_guess(self):
        self.assertEqual(updated_reply(self.history, "挪到周四？"), "确认要把日期改成周四吗？")
        for request in ("别挪到周五。", "挪到周五，数量按五支准备。", "改在周六办，地点另说。"):
            self.assertIsNone(updated_reply(self.history, request))
        history = [TurnMessage("user", "周二报名，周三开会，在西楼集合。", False)]
        self.assertIsNone(updated_reply(history, "移到周五，再念一遍。"))

    def test_question_is_not_an_extra_group(self):
        for query, answer in (
            ("二十八支笔，四组平分，一组能领多少支？", "每组分到七支。"),
            ("九十张卡均分成十份，一份几张？", "每份分到九张。"),
            ("有十五本书，三个人平分，一人能拿几本？", "每人分到五本。"),
        ):
            self.assertEqual(exact_math_reply([], query), answer)

    def test_mismatched_or_negated_shares(self):
        for query in ("二十八支笔，四组平分，一人能领多少支？",
                      "十五本书，三个人平分，一人几张？",
                      "十五本书，三个人不要平分，一人几本？",
                      "十五本书，先留三本，三个人平分，一人几本？"):
            self.assertIsNone(exact_math_reply([], query))

    def test_literal_payload(self):
        body = "移到周五，编号 007，八除以二是多少？"
        for prefix in ("请一字不漏地念：", "原原本本地复述：", "逐字逐句地读给我听："):
            self.assertEqual(verbatim_reply(prefix + body), body)
        self.assertIsNone(verbatim_reply("不要一字不改地读给我听：" + body))
