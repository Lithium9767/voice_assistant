import unittest
from core.interfaces import TurnMessage
from .exact_edit import exact_edit_reply


class NoticeDeadlineTests(unittest.TestCase):
    def test_spoken_draft_introductions_and_scope_can_change_order(self):
        original = "请交原件，收件截止是周三晚七点；每户不超过两张"
        for intro, edit in [
            ("通知上写着：“", "就动截止，顺延到周四晚八点。"),
            ("原话是“", "别的照旧，把收件截止改成周四晚八点。"),
            ("之前定的是，“", "截止调到周四晚八点，其他不要动。"),
            ("给大家的通知是：“", "改到周四晚八点，就动截止。")
        ]:
            with self.subTest(intro=intro):
                h = [TurnMessage("user", intro + original + "”。")]
                self.assertEqual(exact_edit_reply(h, edit), original.replace("周三晚七点", "周四晚八点"))

    def test_replace_only_labelled_deadline_among_event_times(self):
        edit = "把报名截止改成16:45，别的照旧。"
        for original in [
            "活动14:00开场，报名截止时间为12:30，17:00集合。",
            "开始时间是12:30；报名截止是12:30；地点在桥东。",
            "请在前排入场，开始时间为14:00，报名截止12:30前提交表格。"
        ]:
            with self.subTest(original=original):
                h = [TurnMessage("user", "给大家的通知是：" + original)]
                before, label, tail = original.partition("报名截止")
                self.assertEqual(exact_edit_reply(h, edit), before + label + tail.replace("12:30", "16:45"))

    def test_abstain_when_deadline_or_scope_is_ambiguous(self):
        edit = "就动截止，改为16:45。"
        for line in ["原话是：缴费截止13:10，报名截止14:00。",
                     "原话是：13:10或14:00开场，报名截止12:30。",
                     "通知上写着：13:10集合，14:00前寄出。",
                     "通知上写着：13:10和14:00任选，报名截止12:30。",
                     "原话是：“13:10截止。”但那条作废了。",
                     "我猜通知上写着：报名截止12:30。"]:
            self.assertIsNone(exact_edit_reply([TurnMessage("user", line)], edit), line)
        h = [TurnMessage("user", "之前定的是：截止时间为12:30。")]
        for text in ["只改到16:45。", "就动截止，改成16:45，再加上线上入口。",
                     "其他别动，把截止改成16:45或17:30。", "就动截止，改成16:45，又改到17:30。",
                     "别动截止，改成16:45。", "其他别动，把集合时间改成16:45。"]:
            self.assertIsNone(exact_edit_reply(h, text), text)
        payment = [TurnMessage("user", "原话是：缴费截止为12:30。")]
        for text in ["只把报名截止改为16:45。", "只动缴费截止，把报名截止改为16:45。"]:
            self.assertIsNone(exact_edit_reply(payment, text), text)

    def test_preserve_requirements_across_interrupted_draft(self):
        history = [TurnMessage("user", "帮我写一条通知，让各队各交两份报名表。"),
                   TurnMessage("assistant", "定在什么时候？"),
                   TurnMessage("user", "先写周二下午三点前交，纸质版送至前台。"),
                   TurnMessage("assistant", "请大家在周二下午三点前提交。【被用户打断】", True)]
        edit = "把提交截止时间推迟到下周五上午十点半，其他要求保持不变。"
        self.assertEqual(exact_edit_reply(history, edit), "请各队各交两份报名表。下周五上午十点半前交，纸质版送至前台。")

    def test_date_only_and_time_only_in_a_supplied_notice(self):
        cases = [("通知内容：名单截止日期为三月二十日，扫描件用 PDF。", "仅将截止日期调整为四月五日。",
                  "名单截止日期为四月五日，扫描件用 PDF。"),
                 ("原通知：让后门保持关闭，18:40前上传两张照片。", "只把截止时间改成19:15。",
                  "让后门保持关闭，19:15前上传两张照片。")]
        for draft, edit, expected in cases:
            with self.subTest(draft=draft):
                self.assertEqual(exact_edit_reply([TurnMessage("user", draft)], edit), expected)

    def test_delegate_uncertain_deadline_or_draft(self):
        change = "把截止时间改成周六上午九点，其他不变。"
        for draft in ["周五下午两点前提交名单。", "通知原文：周五下午两点在前台。",
                      "原通知：周二上午开会，周五下午两点前交表。",
                      "原通知：如果邮寄，请在周五下午两点前寄出。",
                      "原通知：周五下午两点前交表，别写负责人的名字。",
                      "原通知：逐字照抄通告，周五下午两点前上传。",
                      "原通知：周五前上交两张图片。", "原通知：上周五下午两点前交齐。",
                      "原通知：截止时间是周五下午两点左右。", "原通知：周五下午两点前交通拥堵。",
                      "原通知：截止时间是周五下午两点才确定。", "原通知：名单周五下午两点前交表，上一条撤回。"]:
            with self.subTest(draft=draft):
                self.assertIsNone(exact_edit_reply([TurnMessage("user", draft)], change))
        history = [TurnMessage("user", "原通知：周五下午两点前提交清单。")]
        for edit in ["把截止时间改成周六上午九点，其他不变，再加上签名要求。",
                     "不要把截止时间改成周六上午九点，其余不变。", "照读：只把截止时间改成周六上午九点。"]:
            self.assertIsNone(exact_edit_reply(history, edit), edit)
        self.assertIsNone(exact_edit_reply(history + [TurnMessage("user", "聊聊上次聚餐。")], change))
        for addition in ["先写研发部周二上午八点前交表。", "补充一句：说明如何打印。",
                         "换个话题，先写周二上午八点前交表。"]:
            self.assertIsNone(exact_edit_reply(history + [TurnMessage("user", addition)], change), addition)
        h = [TurnMessage("user", "帮我写一条通知，提醒大家携带证件。"),
             TurnMessage("assistant", "另写一份返场通知。"), TurnMessage("user", "先写周二上午八点前交表。")]
        self.assertIsNone(exact_edit_reply(h, change))


class SuppliedDraftTests(unittest.TestCase):
    def test_explicit_inline_original(self):
        prompt = '原句是“磁卡 003 由林杉保管。”，请将“林杉”改为“钱帆”，其他内容不变。'
        self.assertEqual(exact_edit_reply([], prompt), "磁卡 003 由钱帆保管。")

    def test_use_complete_original_after_interruption(self):
        history = [TurnMessage("user", "通知原文：“在东厅集合，携带相机。”"),
                   TurnMessage("assistant", "在东厅集合，【被用户打断】", True)]
        self.assertEqual(exact_edit_reply(history, '把“东厅”改成“北厅”'), "在北厅集合，携带相机。")

    def test_ignore_unrelated_older_original_and_incomplete_fragment(self):
        h = [TurnMessage("user", '草稿是“上午在青台集合。”'), TurnMessage("assistant", "好。"),
             TurnMessage("user", "换一个话题吧。"), TurnMessage("assistant", "正在青台【被用户打断】", True)]
        self.assertIsNone(exact_edit_reply(h, '请把“青台”换成“古城”'))

    def test_newer_complete_assistant_draft_wins(self):
        h = [TurnMessage("user", "原句是“昨天要去东湖。”"), TurnMessage("assistant", "三人周一去东湖。")]
        self.assertEqual(exact_edit_reply(h, "将‘东湖’改成‘南湖’，重说整句。"), "三人周一去南湖。")

    def test_retime_using_only_confirmed_user_location(self):
        cases = [("我们在正厅碰头。", "把集合时间挪到下周四上午九点半，地点不变。", "我们下周四上午九点半在正厅见。"),
                 ("地点是西区一号楼。", "请改到明天15:30，地点照旧。", "我们明天15:30在西区一号楼见。")]
        for premise, prompt, expected in cases:
            h = [TurnMessage("user", premise), TurnMessage("assistant", "也许可以去另一栋楼。【被用户打断】", True)]
            self.assertEqual(exact_edit_reply(h, prompt), expected)
        h = [TurnMessage("user", "我跟大家约了博物馆。"), TurnMessage("user", "在南门见。")]
        self.assertEqual(exact_edit_reply(h, "改为周一早上八点，地点还是原来的。"), "我们周一早上八点在博物馆南门见。")

    def test_multiple_unknown_or_conditional_venues_do_not_trigger(self):
        p = "改为周三下午四点，地点照旧。"
        for line in ["在西门或者东门集合。", "我们在南楼集合，也在北楼集合。", "可能在东苑集合。", "在什么地方集合？"]:
            self.assertIsNone(exact_edit_reply([TurnMessage("user", line)], p), line)
        self.assertIsNone(exact_edit_reply([TurnMessage("assistant", "在南厅碰头。")], p))
        self.assertIsNone(exact_edit_reply([TurnMessage("user", "在西门集合。")], "改为周三下午四点，带上借用卡。"))


if __name__ == "__main__":
    unittest.main()
