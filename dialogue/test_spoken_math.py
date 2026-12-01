"""Verify arithmetic routing, including plausible speech that must go to dialogue."""

import unittest
from fractions import Fraction

from core.interfaces import TurnMessage
from .spoken_math import _integer, _speak, exact_math_reply


class SpokenMathTests(unittest.TestCase):
    def test_explicit_expressions(self):
        for prompt, expected in [
            ("直接告诉我六乘以七等于多少？", "等于四十二。"),
            ("先不聊旅游了，帮我算一下十八减去二十七。", "等于负九。"),
            ("4 + 3 * 2", "等于十。"), ("-5--2", "等于负三。"),
            ("5×负二加1", "等于负九。"), ("三除以八", "等于零点三七五。"),
            ("九除以二十七", "等于三分之一。"), ("１．５＋０．２５？", "等于一点七五。"),
            ("八除以零", "除数不能为零。"),
        ]:
            with self.subTest(prompt=prompt):
                self.assertEqual(exact_math_reply([], prompt), expected)

    def test_named_quantities(self):
        cases = [
            ("换个话题。六位同学平分四十二本书，每人分几本？", "每人分到七本。"),
            ("二十张券平均分给五个人。每个人能领多少张？", "每人分到四张。"),
            ("有三十支笔，五个小组平分，每组几支？", "每组分到六支。"),
            ("一共十一张票，三个人均分，每人分几张？", "每人分到三张，还剩两张。"),
            ("十块面包平均分给三个人，每人分几块，还剩几块？", "每人分到三块，还剩一块。"),
        ]
        for prompt, expected in cases:
            with self.subTest(prompt=prompt):
                self.assertEqual(exact_math_reply([], prompt), expected)

    def test_contextual_duration_and_units(self):
        history = [TurnMessage("user", "我每周练三次，每次半小时。")]
        self.assertEqual(exact_math_reply(history, "每周一共多久？"), "一共一点五小时。")
        history[0] = TurnMessage("user", "我每周练三次，每次四十五分钟。")
        self.assertEqual(exact_math_reply(history, "那么一共多少小时？"), "一共二点二五小时。")
        self.assertEqual(exact_math_reply([], "每周三次，每次二十秒，一共多少分钟？"), "一共一分钟。")
        history[0] = TurnMessage("user", "周一练二十分钟，周四练三十分钟。")
        self.assertEqual(exact_math_reply(history, "每周总共练多少分钟？"), "一共五十分钟。")
        history[0] = TurnMessage("user", "我在星期二和星期五各练十五分钟。")
        history += [TurnMessage("assistant", "先热身。"), TurnMessage("user", "给我写个每周计划。")]
        self.assertEqual(exact_math_reply(history, "只告诉我每周一共练多少分钟。"), "一共三十分钟。")
        self.assertIsNone(exact_math_reply(history, "上个月游泳一共多少分钟？"))
        history.append(TurnMessage("user", "时间改成每天吧。"))
        self.assertIsNone(exact_math_reply(history, "这样每周一共练多少分钟？"))

    def test_grouped_days_each_have_their_own_duration(self):
        h = [TurnMessage("user", "星期二和星期六各读四十分钟，星期四读十二分钟。"),
             TurnMessage("user", "请给我列个计划。")]
        self.assertEqual(exact_math_reply(h, "只算这三天一共读多少分钟。"), "一共九十二分钟。")
        self.assertIsNone(exact_math_reply(h, "只算这两天一共读多少分钟。"))
        self.assertIsNone(exact_math_reply([], "周二到周四每天十五分钟，一共多少分钟？"))

    def test_ambiguous_or_unrelated_requests(self):
        prompts = ["别计算十加四。", "把‘三乘五’翻译成英语。", "请解释为什么一加一等于二。",
                   "第3组和第4组集合。", "周二或周三各练十五分钟，一共多少分钟？",
                   "两个人平分十块糕点，先留两块，每人能分多少块？", "第3场比分2-1",
                   "2**3+1", "半斤糖平均分成三份，怎么包装？", "你觉得3+4这个名字如何？",
                   "四个人平分食物，每人几块？", "1.2.3+2", "100-200元的礼物哪个好？",
                   "版本号：2-5-1。", "请念一下：六乘以九。", "单号：200-050-120。", "2026-11-26"]
        for prompt in prompts:
            with self.subTest(prompt=prompt):
                self.assertIsNone(exact_math_reply([], prompt))

    def test_output_numerals_round_trip(self):
        for value in [*range(1001), 1010, 1011, 10010, 10101, 100000, 200000003, 100010010]:
            self.assertEqual(_integer(_speak(Fraction(value))), value)


if __name__ == "__main__":
    unittest.main()
