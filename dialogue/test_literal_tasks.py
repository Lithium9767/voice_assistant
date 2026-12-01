import unittest
from unittest.mock import patch

from core.interfaces import TurnMessage
from dialogue import local_llm
from dialogue.literal_tasks import literal_reply
from dialogue.profiles import open_profile


class LiteralTaskTests(unittest.TestCase):
    def test_dictation_preserves_body(self):
        for prompt, wanted in [
            ("这是要转达的话，帮我说：我选常温，不要奶也不要糖。", "我选常温，不要奶也不要糖。"),
            ("请逐字念：“RX 0048，门牌 009。”", "RX 0048，门牌 009。"),
            ("原文是「六点、十点」。请原样念一遍。", "六点、十点"),
            ("标牌是字母 B、零、四。就这样逐个读，不要把零省掉。", "B、零、四。"),
            ("请读这里的原文：把“通过”改回“待定”。", "把“通过”改回“待定”。"),
            ("逐字念，不用补充：柜门编号 0006。", "柜门编号 0006。"),
        ]:
            with self.subTest(prompt=prompt):
                self.assertEqual(literal_reply([], prompt), wanted)

    def test_declines_when_the_body_is_missing_or_needs_edits(self):
        for prompt in ["帮我说一句开幕词。", "不要照读：“菜还热着”。", "如果朋友请我帮忙，例如，帮我说：再见。",
                       "请逐字读：“晚上九点”，然后改成八点。", "请翻译：明天见。", "他说，帮我说：你好。"]:
            with self.subTest(prompt=prompt):
                self.assertIsNone(literal_reply([], prompt))

    def test_quantity_units_and_multiple_turns(self):
        cases = [
            ([], "礼品有六箱，每箱有七盒，取走十一盒，还剩多少盒？", "还剩三十一盒。"),
            ([TurnMessage("user", "仓库一共五箱梨，每箱有九个。"), TurnMessage("assistant", "我记下了。")],
             "卖出三个，现在还剩多少个？", "还剩四十二个。"),
            ([], "四十七支笔每盒装六支，能装满多少盒，还剩几支？", "能装满七盒，还剩五支。"),
            ([], "原有50.75元，支付了8.5元和2.25元，还剩多少钱？", "还剩四十元。"),
            ([], "九十秒走了二百四十米，平均每分钟走多少米？", "平均每分钟一百六十米。"),
            ([], "三分钟处理了十五个订单，平均每分钟处理几个订单？", "平均每分钟五个订单。"),
            ([], "一小时用掉十二升水，平均每分钟用多少升？", "平均每分钟零点二升。"),
        ]
        for history, prompt, wanted in cases:
            with self.subTest(prompt=prompt):
                self.assertEqual(literal_reply(history, prompt), wanted)

    def test_ambiguous_or_unrelated_quantities_defer(self):
        for prompt in ["大约五袋，每袋三颗，卖掉两颗，还剩多少颗？", "八包，每包三张，卖出两斤，还剩多少张？",
                       "原有十五元，妈妈又给了五元，还剩多少元？", "我们走了四千米，平均每分钟走多少米？",
                       "七袋每袋三颗，卖了两颗又买来十颗，还剩多少颗？", "八分钟走了两千米，中间休息过，平均每分钟走多少米？",
                       "三分钟处理了九个文件，平均每分钟处理几个订单？", "两小时用了八斤米，平均每分钟几升？"]:
            with self.subTest(prompt=prompt):
                self.assertIsNone(literal_reply([], prompt))
        self.assertIsNone(literal_reply([TurnMessage("assistant", "原来有七袋，每袋四颗。")], "卖了五颗，还剩多少颗？"))
        self.assertIsNone(literal_reply([TurnMessage("user", "有七袋，每袋四颗。"),
                                         TurnMessage("user", "换个话题，先说彩票。")], "卖了五颗，还剩多少颗？"))

    def test_normal_engine_and_profile_share_cancellable_output(self):
        with patch.object(local_llm, "Llama"):
            for model in (local_llm.LocalLlamaDialogue("unused", warmup=False),
                          open_profile("unused", "light", warmup=False)):
                old = model.stream([], "帮我说：旧内容。")
                current = model.stream([], "帮我说：A-004，保留零。")
                self.assertEqual(list(old), [])
                self.assertEqual(list(current), ["A-004，保留零。"])
                pending = model.stream([], "帮我说：再见。")
                model.cancel()
                self.assertEqual(list(pending), [])


if __name__ == "__main__":
    unittest.main()
