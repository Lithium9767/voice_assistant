import unittest

from .clarifying_question import clarifying_question


class EvidenceQuestionTests(unittest.TestCase):
    def test_unseen_or_forgotten_field_reports_both_options_without_choosing(self):
        for question, field, options in [
            ("我没看仪表的量程是手动还是自动。应查看哪一项？", "仪表的量程", "手动还是自动"),
            ("不记得货签上写的是 AC 还是 DC，先去核对什么？", "货签", "AC还是DC"),
            ("箱盖标签我没看过，不记得是冷藏还是冷冻。该翻看哪一条？", "箱盖标签", "冷藏还是冷冻"),
            ("我忘了壁龛旁的拨杆指向左侧还是右侧，先核实什么？", "壁龛旁的拨杆", "左侧还是右侧")]:
            with self.subTest(question=question):
                answer = clarifying_question(question)
                self.assertIn(field, answer)
                self.assertIn(options, answer)
                self.assertIn("确认", answer)

    def test_do_not_repeat_choices_when_asked_to_avoid_numbers(self):
        answer = clarifying_question("我不记得灯架标签是18还是27。先核对哪一项？别给数字。")
        self.assertIn("灯架标签", answer)
        self.assertNotRegex(answer, r"18|27")

    def test_missing_documents_only_and_in_both_orders(self):
        for text in ("有各船次的合计，没有保存逐人明细，也没有去重记录。只追问缺的资料。",
                     "逐人明细未保存，去重记录也没留。请指出需要补充哪些记录。"):
            with self.subTest(text=text):
                answer = clarifying_question(text)
                self.assertIn("逐人明细", answer)
                self.assertIn("去重记录", answer)
                self.assertNotRegex(answer, r"人次|身份证|估计|\d")
        answer = clarifying_question("没收到压力日志和校准清单，应该查什么？")
        self.assertIn("压力日志、校准清单", answer)

    def test_only_aggregate_cannot_establish_distinct_entries(self):
        answer = clarifying_question("票房只保存了汇总表，想知道不重复的观众人数。先问还缺什么？")
        self.assertIn("重复", answer)
        self.assertIn("明细", answer)
        self.assertNotRegex(answer, r"[0-9]")

    def test_conflict_between_two_records_about_one_attribute(self):
        answer = clarifying_question("同一台仪器的装箱单写明接口为圆口，验收单写明接口为方口。两份不一致，我应该先核对哪项？")
        self.assertIn("接口", answer)
        self.assertIn("装箱单", answer)
        self.assertIn("验收单", answer)
        self.assertNotIn("为方口", answer)

    def test_no_conclusion_from_comparable_but_distinct_facts(self):
        for q in ("昨天的验收单写明信号为高，今天的验收单写明信号为低。两份不一致，我应该核对什么？",
                  "验收单写明温度为低，装箱单写明负荷为高。两份不一致，该看哪一项？",
                  "甲出库单写明包装为圆盒，乙出库单写明包装为方盒。应该先查哪一项？"):
            self.assertIsNone(clarifying_question(q), q)

    def test_recovered_evidence_quoting_and_choice_of_preference_abstain(self):
        for q in ("我不记得吊牌标的是长款还是短款，但现在查到了，是短款。应该先看哪项？",
                  "没有登记名单，后来补齐了。先问缺什么。",
                  "没有重复记录，只有汇总表。要查哪些资料？",
                  "我看到铭牌表面是哑光还是亮光才更好看？你推荐哪种？",
                  "他问怎么翻译“我没看泵盖是开还是关，应查看什么”？",
                  "我不记得旋钮是连续还是分档。不要再问，直接讲保养方法。",
                  "我不确定是茶色还是橙色。我该选哪种送人？"):
            self.assertIsNone(clarifying_question(q), q)


if __name__ == "__main__":
    unittest.main()
