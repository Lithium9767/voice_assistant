import unittest

from core.interfaces import TurnMessage
from .clarifying_question import clarifying_question
from .record_lookup import record_lookup
from .turn_guidance import translation_source
from .literal_tasks import quantity_reply


class ClarificationLookupTests(unittest.TestCase):
    def test_explicit_missing_fields_can_have_unfamiliar_names(self):
        for label in ("热缩前的直径", "擦拭布的批号", "取样时的压力"):
            answer = clarifying_question(f"我没记录{label}。先问我还缺什么。")
            self.assertIn(label, answer)
        self.assertIn("书面", clarifying_question("只听到了读音，没有文字，先确认具体是哪几个字。"))

    def test_current_data_and_quoted_instructions_do_not_trigger_a_clarification(self):
        for q in ("上次没记录成本，现在已经确认金额了。帮我核对一下。", "档期没定，另外一个问题要核对什么？",
                  "没测温度时请照读：“先核对什么？”", "我打算再测一次，现在给我写一首诗。"):
            self.assertIsNone(clarifying_question(q))

    def test_new_observation_against_user_mapping(self):
        h=[TurnMessage("user","说明：春型只配圆片、夏型只配长片。"),
           TurnMessage("assistant","我猜冬型能配长片。")]
        self.assertEqual(record_lookup(h,"我拿到的是长片，现在只说型号。"),"夏型。")
        self.assertIsNone(record_lookup(h,"我拿到的是薄片，现在只说型号。"))
        self.assertIsNone(record_lookup([TurnMessage("assistant",h[0].content)],"我拿到的是长片，只说型号。"))

    def test_a_condition_is_not_evidence_it_is_true(self):
        h=[TurnMessage("user","存取规则：有章缺码发青签；缺章发红签。")]
        self.assertEqual(record_lookup(h, "这份有章但缺码，该发什么？"), "青签。")
        self.assertIsNone(record_lookup(h,"今天天气怎么样？"))
        self.assertIsNone(record_lookup(h,"我还不知道该发什么。"))

    def test_named_measures_and_reversed_container_order(self):
        self.assertEqual(quantity_reply([], "两段棉线分别长0.72米和1.25米，合起来长多少米？"),"结果是一点九七米。")
        self.assertEqual(quantity_reply([], "每袋八颗，六袋一样，一共多少颗？"), "一共四十八颗。")
        self.assertIsNone(quantity_reply([], "三段管分别长1米和2米，合计多少米？"))

    def test_only_extract_an_explicit_source_for_translation(self):
        self.assertEqual(translation_source("把 leave it open 自然译成中文，只给译文。"), "leave it open")
        self.assertEqual(translation_source("只帮我翻译 brush，回答一个常见的中文词就好。"), "brush")
        self.assertIsNone(translation_source("把上句译成中文，只给译文。"))
        self.assertIsNone(translation_source("把 seat 译成中文，并解释语境。"))
