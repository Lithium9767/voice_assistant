import unittest
from core.interfaces import TurnMessage
from .turn_guidance import evidence_request, turn_guidance


class TurnGuidanceTests(unittest.TestCase):
    def test_source_check_does_not_upgrade_a_model_guess_to_data(self):
        h = [TurnMessage("user", "我还没拿到单据。"), TurnMessage("assistant", "也许一共十八元。")]
        request = evidence_request(h, "要知道交了多少钱，现在还缺什么？")
        self.assertIn("单据", request)
        self.assertNotIn("十八", request)
        self.assertIsNone(evidence_request(h + [TurnMessage("user", "对。")], "还缺什么？"))
        self.assertIsNone(evidence_request(h, "假设就按十八元估算，还缺什么？"))

    def test_draft_is_an_actionable_message(self):
        self.assertIn("完整消息", turn_guidance([], "钥匙留在蓝包里，帮我请哥哥拿过来。"))
        self.assertEqual(turn_guidance([], "我想聊聊上个月的旅行。"), "")

    def test_verify_knowledge_only_if_fact_is_missing(self):
        self.assertIn("核实", turn_guidance([], "包裹究竟送到了吗？我还没收到通知。"))
        self.assertEqual(turn_guidance([], "你能告诉我什麽时候春天最暖和吗？"), "")
        self.assertNotIn("核实", turn_guidance([], "日期还没定，写一条活动延期通知。"))

    def test_keep_negations_and_drop_the_superseded_quantity(self):
        history = [TurnMessage("user", "每项试三遍，必须戴手套，不用护目镜。")]
        hint = turn_guidance(history, "次数改成两遍，其他要求还按之前说的。")
        for fragment in ("必须戴手套", "不用护目镜"):
            self.assertIn(fragment, hint)
        self.assertNotIn("三遍", hint)


if __name__ == "__main__":
    unittest.main()
