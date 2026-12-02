import unittest

from core.interfaces import TurnMessage
from .ordered_choice import exact_choice_reply


def user(text):
    return TurnMessage("user", text)


def assistant(text, interrupted=False):
    return TurnMessage("assistant", text, interrupted=interrupted)


class OrderedChoiceTests(unittest.TestCase):
    def test_reselects_spoken_name_and_preserves_entire_sentence(self):
        for menu, old, new in (
            ("可以叫墨松，也可以叫柳青。", "墨松", "柳青"),
            ("你可以叫我“青竹”，还可以叫我“麦芽”。", "青竹", "麦芽"),
            ('可以叫它"Oak"，也可以叫它"Pine"。', "Oak", "Pine"),
        ):
            with self.subTest(menu=menu):
                history = [user("给个昵称吧。"), assistant(menu), user("先用第一个起草开场。"),
                           assistant(f"各位早上好，欢迎来到{old}的节目。【被用户打断】", True)]
                reply = exact_choice_reply(history, "等一下，换成你刚才提的第二个，帮我重新说一整句。")
                self.assertEqual(reply, f"各位早上好，欢迎来到{new}的节目。")

    def test_speaker_reference_and_open_lists(self):
        request = "选你之前说过的第二个名字。"
        self.assertIsNone(exact_choice_reply([user("候选昵称是麦苗、青山。")], request))
        for menu in ("比如可以叫麦苗，也可以叫青山。", "可以叫麦苗，也可以叫芦苇等等。",
                     "可以叫麦苗，也可以叫芦苇。还有别的备选。", "可以叫我麦苗，也可以叫她竹叶。",
                     "可以叫麦苗，也可以叫芦苇或青山。", "可以叫麦苗，也可以叫青山……"):
            with self.subTest(menu=menu):
                self.assertIsNone(exact_choice_reply([user("给个昵称吧。"), assistant(menu)], request))
        history = [user("给个昵称吧。"), assistant("可以叫麦苗，也可以叫青山。"),
                   user("先用第一个。"), assistant("你好，我叫麦苗。")]
        self.assertIsNone(exact_choice_reply(history, "换成你刚才提的第二个名字，重说整句，加个新结尾。"))

    def test_explicit_ordinal_from_closed_two_item_and_list(self):
        self.assertEqual(exact_choice_reply([user("候选名字是青禾和石桥。")], "请用第二个名字。"), "石桥。")
        self.assertEqual(exact_choice_reply([user("三个选项依次是青禾、石桥、南山。")], "请选第３项。"), "南山。")

    def test_exact_replacement_preserves_addressee_and_spoken_words(self):
        history = [user("候选昵称按顺序是阿竹、山茶、薄荷。"),
                   assistant("收到，依次是阿竹、山茶和薄荷。"),
                   user("先用第一个自我介绍，叫我小乔。"),
                   assistant("小乔晚上好，我是阿竹。【被用户打断】", interrupted=True)]
        self.assertEqual(exact_choice_reply(history, "还是用候选里第二个昵称，称呼保持一样，完整说一遍。"),
                         "小乔晚上好，我是山茶。")

    def test_next_and_previous_use_unique_ordered_selection(self):
        history = [user("三趟班车从早到晚是七点零五分、八点半、九点十五分。"),
                   user("先选八点半那班。"), assistant("你可以坐八点半那班。")]
        self.assertEqual(exact_choice_reply(history, "那一班赶不上了，改坐比它晚一班的，告诉我发车时间。"),
                         "九点十五分。")
        self.assertEqual(exact_choice_reply(history, "换坐上一班，告诉我时间。"), "七点零五分。")

    def test_chronological_direction_for_descending_list(self):
        history = [user("班车从晚到早是17:20、16:30、14:00。"), user("先选16:30。"),
                   assistant("现在先选16:30那班。")]
        self.assertEqual(exact_choice_reply(history, "改坐比原来早一班，告诉我发车时间。"), "14:00。")
        self.assertEqual(exact_choice_reply(history, "改坐比原来晚一班，告诉我发车时间。"), "17:20。")

    def test_no_chronological_guess_if_missing_order_outside_range_or_conflict(self):
        cases = [
            [user("班车有八点十分、八点半、九点整。"), user("选八点半。")],
            [user("班车从早到晚是八点十分、八点半、九点整。")],
            [user("班车从早到晚是八点十分、八点半、九点整。"), user("选九点整。")],
            [user("班车从早到晚是八点半、八点十分、九点整。"), user("选八点半。")],
            [user("班车从早到晚是八点十分、八点半、九点整。"), user("选八点半。"),
             assistant("选的是八点十分。")],
        ]
        for history in cases:
            with self.subTest(history=history):
                self.assertIsNone(exact_choice_reply(history, "改坐比它晚一班，告诉我时间。"))

    def test_not_a_closed_list_or_more_than_one_list_is_ambiguous(self):
        self.assertIsNone(exact_choice_reply([user("候选昵称是比如风铃、陶陶之类。")], "用第二个昵称。"))
        self.assertIsNone(exact_choice_reply([user("候选昵称是风铃、陶陶。"),
                                              user("备选昵称是青禾、石桥。")],
                                             "用候选里第二个昵称。"))
        self.assertIsNone(exact_choice_reply([user("三个选项依次是青禾、石桥。")], "用第二项。"))

    def test_partial_or_ambiguous_draft_is_not_spliced(self):
        base = [user("候选昵称是风铃、陶陶。"), user("先用第一个做介绍。")]
        candidates = [assistant("你好我叫风铃【被用户打断】", interrupted=True),
                      assistant("【尚未出声即被用户打断】", interrupted=True),
                      assistant("风铃早，我是风铃。"), assistant("你好，我叫另外一个名字。")]
        for draft in candidates:
            with self.subTest(draft=draft):
                self.assertIsNone(exact_choice_reply([*base, draft], "换成第二个昵称，完整说一遍。"))

    def test_unrelated_topics_new_requirements_and_unsupported_inference_declined(self):
        base = [user("候选昵称是风铃、陶陶。"), user("先用第一个做介绍。"), assistant("我是风铃。")]
        for text in ("换个话题，用第二个名字。", "用第二个名字，加一句祝福。", "用我会喜欢的名字。",
                     "用第二个名字，同时语气活泼一点。", "用第三个名字。"):
            self.assertIsNone(exact_choice_reply(base, text))
        stale = [user("候选昵称是风铃、陶陶。"), user("说下今天的天气。"), assistant("今天很暖和。")]
        self.assertIsNone(exact_choice_reply(stale, "用第二个。"))

    def test_assistant_list_must_have_actually_been_spoken(self):
        history = [assistant("候选选项依次是青禾、石桥【被用户打断】", interrupted=True)]
        self.assertIsNone(exact_choice_reply(history, "用候选里第二项。"))
        history = [assistant("候选选项依次是青禾、石桥。", interrupted=True)]
        self.assertEqual(exact_choice_reply(history, "用候选里第二项。"), "石桥。")


if __name__ == "__main__":
    unittest.main()
