import unittest
from core.interfaces import TurnMessage
from .turn_guidance import evidence_request, independent_question, turn_guidance


class TurnGuidanceTests(unittest.TestCase):
    def test_named_subject_can_still_depend_on_the_users_context(self):
        history = [TurnMessage("user", "我们把这个项目叫星桥，目的是共享讲义。")]
        for query in ("介绍一下星桥", "介绍一下这个项目", "它是什么？", "地址是什么？",
                      "请解释一下刚才那个词。", "帮我介绍一下项目的用途。"):
            with self.subTest(query=query):
                self.assertIsNone(independent_question(history, query))
        self.assertEqual(independent_question(history, "树莓派是什么？"), "树莓派是什么？")
        self.assertEqual(independent_question(history, "请给我简单介绍一下 C++。"), "请给我简单介绍一下 C++。")
        history.append(TurnMessage("user", "接下来所有问题都用法语回答。"))
        self.assertIsNone(independent_question(history, "树莓派是什么？"))

    def test_self_contained_switch_without_dropping_new_requirements(self):
        h = [TurnMessage("user", "我们本来在说报销。"), TurnMessage("assistant", "需要收据。")]
        self.assertEqual(independent_question(h, "我另问一句：怎么判断一个整数是偶数？"),
                         "怎么判断一个整数是偶数？")
        self.assertEqual(independent_question(h, "报销先暂停。换个问题，给树叶写一句话，要押韵。"),
                         "给树叶写一句话，要押韵。")
        for query in ("换一个问题，第二个选项的地址在哪？", "另问一句，按上文的数据重新算。", "别说我的名字，给我写一条通知。"):
            self.assertIsNone(independent_question(h, query))
        h.insert(0, TurnMessage("user", "接下来所有问题都用法语回答。"))
        self.assertIsNone(independent_question(h, "换个问题，给树叶写一句话。"))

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
