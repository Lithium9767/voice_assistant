import unittest

from core.interfaces import TurnMessage
from .missing_facts import missing_fact_reply


def user(text):
    return TurnMessage("user", text)


def assistant(text, interrupted=False):
    return TurnMessage("assistant", text, interrupted=interrupted)


class MissingMeasurementTests(unittest.TestCase):
    def test_unknown_source_unit_and_known_source_are_different(self):
        self.assertIn("物理量", missing_fact_reply([], "读到两个档位的数，不知道是分贝还是毫伏。要换算成伏特，先说还缺哪类信息。"))
        history = [user("温度表的原单位看不清。"), assistant("一般用摄氏度。")]
        self.assertIn("计量单位", missing_fact_reply(history, "如果要换算成华氏度，还缺什么？"))
        self.assertIsNone(missing_fact_reply(history, "现在已确认是摄氏度，要把22摄氏度换算成华氏度是多少？"))
        self.assertIsNone(missing_fact_reply([], "原单位不清楚，刚复测得到22摄氏度，换算成华氏度是多少？"))

    def test_unit_does_not_depend_on_a_specific_dimension(self):
        self.assertIn("计量单位", missing_fact_reply([], "压力表的读数单位不明，能不能把138换算成千帕？"))
        self.assertIn("计量单位", missing_fact_reply([], "发票上的原单位未知。要换算成美元，还缺什么？"))
        self.assertIsNone(missing_fact_reply([], "教一下怎么把130厘米换算成米。"))

    def test_exclusive_counts_do_not_replace_measurement_denominator(self):
        history = [user("复印室只登记了印制本数和开工天数。"), assistant("每天的纸量可能变化。")]
        self.assertIn("总耗电量", missing_fact_reply(history, "印了七十二本，做了三天，想知道每本平均耗电多少。只告诉我缺什么。"))
        history.append(user("这批电表累计用电是11千瓦时。"))
        self.assertIsNone(missing_fact_reply(history, "想知道每本平均耗电多少，还缺什么？"))

    def test_average_in_another_dimension_requires_its_own_measurement(self):
        self.assertIn("总用水量", missing_fact_reply([], "这批清洗了24个杯子，水表读数没记录。平均每个杯子用水多少？"))
        self.assertIn("总费用", missing_fact_reply([], "一共做了四件衣服，实际费用没登记。每件平均费用多少？"))
        self.assertIn("总重量", missing_fact_reply([], "三批共称了五十份，实际总重量不详。每份平均重量是多少？"))
        self.assertIsNone(missing_fact_reply([], "做了4件，费用没登记，实际支付总费用60元。每件多少钱？"))

    def test_assistant_hypothesis_is_never_promoted_to_a_measurement(self):
        history = [user("一共有五卷麻绳。"), assistant("假设每卷七米，就能算出总体。", interrupted=True)]
        result = missing_fact_reply(history, "真实每卷的长度还没测。剪掉三米后还剩多少米？只说还缺什么，不要猜。")
        self.assertIn("实际总长度", result)
        self.assertNotIn("七米", result)
        self.assertIsNone(missing_fact_reply(history, "剪掉三米以后还剩多少米？"))  # no human assertion of missing data

    def test_initial_volume_before_removal_not_a_removal_measurement(self):
        self.assertIn("取用前", missing_fact_reply([], "桶里的总体积没测。已经舀走3升，还剩多少升？"))
        self.assertIsNone(missing_fact_reply([user("桶的原体积未知。")], "这次实测原体积12升，舀走3升，还剩多少升？"))

    def test_latest_actual_value_supersedes_older_missing_evidence(self):
        history = [user("绳子原长度没量。"), assistant("没量还不能算。")]
        self.assertIsNone(missing_fact_reply(history, "这个已量得六米，剪掉一米后还剩多少米？"))
        self.assertIsNone(missing_fact_reply(history, "原长度没量，现在实测总长18米，取走6米还剩多少米？"))

    def test_not_for_hypothetical_estimation_or_verbatim_requests(self):
        history = [user("现在还没有量长度。")]
        for text in ("假设一共有7米，剪掉2米，请算一下还剩多少米？", "请先按每卷4米试算，还剩多少米？",
                     "逐字读出：真实长度没量，扣掉一米还剩多少米？", "解释一下“没测长度，剪掉一米还剩多少米？”的意思。"):
            with self.subTest(text=text):
                self.assertIsNone(missing_fact_reply(history, text))

    def test_pending_schedule_uses_user_evidence_instead_of_assistant_guess(self):
        history = [user("主办方还没公布培训日期和教室。"), assistant("也许星期三在南楼。")]
        self.assertEqual(missing_fact_reply(history, "哪天开始？"), "目前还没有已确认的时间信息。")
        self.assertEqual(missing_fact_reply(history, "培训地点是否确定？"), "目前还没有已确认的地点信息。")
        self.assertEqual(missing_fact_reply(history, "什么时候开始，在哪里上课？"), "目前还没有已确认的时间和地点信息。")

    def test_pending_person_and_fee_only_identify_requested_field(self):
        history = [user("负责人尚未通知，费用也没有公布。"), assistant("我猜可能某老师负责，收费或许是80元。")]
        self.assertEqual(missing_fact_reply(history, "谁来负责？"), "目前还没有已确认的负责人信息。")
        self.assertEqual(missing_fact_reply(history, "这次多少钱？"), "目前还没有已确认的费用信息。")
        self.assertIsNone(missing_fact_reply(history, "负责人尚未通知。请问铜的化学符号是什么？"))

    def test_confirmed_facts_and_drafts_are_not_blocked(self):
        history = [user("会议地址和费用待定。")]
        self.assertIsNone(missing_fact_reply(history, "地址已经定在青禾馆，请确认会议地址？"))
        self.assertIsNone(missing_fact_reply(history, "刚看通知，会议地址青禾馆。现在地址确定了吗？"))
        self.assertIsNone(missing_fact_reply(history, "刚通知费用是六十元，汇报下多少钱？"))
        self.assertIsNone(missing_fact_reply(history, "假设门票是二十元，写一份票价草稿。示例多少钱？"))
        self.assertIsNone(missing_fact_reply(history, "只朗读“地点还没通知，能确认在哪里吗？”"))

    def test_average_speed_asks_for_missing_input_not_a_plausible_speed(self):
        self.assertIn("实际总用时", missing_fact_reply([], "路程是八公里，行驶时间未记录。平均行驶速度是多少？"))
        self.assertIn("实际行程距离", missing_fact_reply([], "用时二十分钟，行驶距离不明。平均时速是多少？"))

    def test_can_report_a_missing_denominator_or_both_inputs(self):
        self.assertEqual(missing_fact_reply([], "总耗电量实测10千瓦时，但本数没登记。每本平均耗电多少？"),
                         "还需要这批实际有多少本。")
        answer = missing_fact_reply([], "总用水量未知，实际数量没登记。平均每件用水多少？")
        self.assertIn("总用水量", answer)
        self.assertIn("多少件", answer)

    def test_other_people_or_old_topics_do_not_supply_missing_premises(self):
        self.assertIsNone(missing_fact_reply([assistant("电表还没量，费用也没记录。")], "每箱平均耗电多少？还缺什么？"))
        self.assertIsNone(missing_fact_reply([user("这个房间的总长度没测。")], "换个问题。木条剪掉三米，还剩多少米？"))
        self.assertIsNone(missing_fact_reply([user("上一批只记录工时和件数。")], "新一批每件耗电多少？还缺什么？"))

    def test_general_questions_not_covered_never_get_a_guessed_answer(self):
        for text in ("水量不明，雨水桶该放在哪？", "这大概要花多久？", "我不知道用料，今天能开工吗？",
                     "关掉十盏灯后还有几盏？", "原单位是什么？", "今早总数多少，没记录你就估一个。"):
            self.assertIsNone(missing_fact_reply([], text))


if __name__ == "__main__":
    unittest.main()
