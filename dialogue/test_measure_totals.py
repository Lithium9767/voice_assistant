import unittest
from fractions import Fraction

from .literal_tasks import literal_reply, quantity_reply
from .spoken_math import _quantity


class MeasuredQuantitiesTests(unittest.TestCase):
    def test_compatible_units_with_named_operations(self):
        for text, answer in (
            ("先算长度：1.65米和30厘米相接，随后剪去15厘米，还剩多少厘米？", "结果是一百八十厘米。"),
            ("750毫升与0.5升混合，倒掉100毫升，还剩多少毫升？", "结果是一千一百五十毫升。"),
            ("1千克加上50克，再减去75克，还剩多少克？", "结果是九百七十五克。"),
        ):
            with self.subTest(text=text):
                self.assertEqual(quantity_reply([], text), answer)

    def test_aggregate_generalizes_across_sizes(self):
        for left in range(2, 9):
            for right in (1, 3, 6):
                question = f"{left}个大筐各装4个橙子，{right}个小筐各有7个橙子，一共多少个橙子？"
                self.assertEqual(quantity_reply([], question), "一共" + _quantity(Fraction(left*4+right*7), "个橙子") + "。")

    def test_do_not_choose_an_operation_or_object_without_evidence(self):
        for text in ("1米和1升，还剩多少米？", "两米或三米接在一起，共多少米？",
                     "2米、4米、一共多少米？", "3米和2米，价钱翻倍后还剩多少米？",
                     "两个大筐各有三份面条，三个小筐各有四份米饭，合计多少份面条？",
                     "两个大袋各有四个苹果，两个小袋各有六个苹果，只算大袋一共多少个苹果？",
                     "请照念：2米和3米相接，一共多少米？"):
            with self.subTest(text=text):
                self.assertIsNone(quantity_reply([], text))

    def test_literal_utterance_keeps_inner_punctuation_and_qualifiers(self):
        self.assertEqual(literal_reply([], "只把它的原话念出来：「信收到啦，稍后联系……」"),
                         "信收到啦，稍后联系……")
        self.assertEqual(literal_reply([], "按原话朗读：不要加热（冷藏保存）。"), "不要加热（冷藏保存）。")
