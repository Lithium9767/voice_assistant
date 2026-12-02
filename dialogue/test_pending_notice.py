import unittest

from core.interfaces import TurnMessage
from .explicit_reply import explicit_reply
from .pending_notice import pending_notice_reply


class PendingNoticeTests(unittest.TestCase):
    def test_draws_announced_status_from_user_turns(self):
        cases = (
            (["陶艺工作坊延期，新时间还没敲定。"], "请给群里发个公告。", "陶艺工作坊延期举行，具体时间另行通知。"),
            (["晨光论坛改期。", "新的日期暂未确定。"], "帮我起草一条简短通知。", "晨光论坛改期举行，具体时间另行通知。"),
            (["纸雕展览已经推迟了。"], "写一则通知，等新日期确定后再通知大家。", "纸雕展览延期举行，具体时间另行通知。"),
            (["青年路演已延期。"], "拟个群公告，先不要写日期。", "青年路演延期举行。"),
            (["青年路演已延期。"], "拟个群公告，不要写具体日期，确定后再通知。", "青年路演延期举行，后续会再通知大家。"),
            (["我们准备组织一场绘画比赛。", "活动延期，时间另行公布。"], "现在发个公告。", "绘画比赛延期举行，具体时间另行通知。"),
        )
        for statements, request, expected in cases:
            history = []
            for statement in statements:
                history.extend((TurnMessage("user", statement), TurnMessage("assistant", "收到了。")))
            with self.subTest(request=request):
                self.assertEqual(explicit_reply(history, request), expected)

    def test_withholds_when_earlier_facts_changed_or_other_details_matter(self):
        cases = (
            (["绘画比赛延期，时间待定。", "延期通知撤销了，照常开赛。"], "写个通知。"),
            (["绘画比赛延期，时间待定。", "新日期已经敲定在星期三。"], "写个通知。"),
            (["绘画比赛延期，新时间待定，入场资格保留。"], "请发公告。"),
            (["公告里要写票根仍然有效。", "绘画比赛延期，新时间未定。"], "请发公告。"),
            (["绘画比赛延期，时间待定。"], "起草通知，还要重申保管好票根。"),
            (["绘画比赛延期，时间待定。", "我们说另一个项目吧。"], "写个通知。"),
            (["我们在讨论另一个项目。", "新时间还没敲定。"], "陶艺讲座延期，拟个公告。"),
            (["新时间还没确定。"], "发个通知，不要写日期。"),
            (["如果陶艺讲座延期，新时间就待定。"], "发个公告。"),
            (["陶艺讲座延期，地点暂未确定。"], "请发个公告。"),
            (["我们准备组织一次社区演出。"], "请发个公告，时间再通知。"),
        )
        for statements, request in cases:
            history = [TurnMessage("user", s) for s in statements]
            history.append(TurnMessage("assistant", "读书会延期，日期还没确定。"))
            with self.subTest(statements=statements, request=request):
                self.assertIsNone(pending_notice_reply(history, request))

    def test_drafts_from_complete_request(self):
        for event, request in (
            ("摄影展览", "摄影展览已经推迟了，新的日期还没定下来，请起草一则通知。"),
            ("社区演练", "拟条公告，社区演练延期，时间另行通知。"),
            ("读书会", "读书会确定延期举行，帮我用一句话在群里通知，日期待定。"),
        ):
            with self.subTest(request=request):
                self.assertEqual(explicit_reply([], request), f"{event}延期举行，具体时间另行通知。")

    def test_user_named_event_survives_interruption(self):
        history = [TurnMessage("user", "我们准备组织一场摄影讲座。"),
                   TurnMessage("assistant", "我还想到一个书法展览。"),
                   TurnMessage("user", "说说这场讲座怎么开场。"),
                   TurnMessage("assistant", "欢迎各位【被用户打断】", True)]
        request = "等一下，活动延期了，日期没定，帮我写个通知。"
        self.assertEqual(explicit_reply(history, request), "摄影讲座延期举行，具体时间另行通知。")
        history.append(TurnMessage("user", "换个话题吧。"))
        self.assertEqual(pending_notice_reply(history, request), "本次活动延期举行，具体时间另行通知。")
        history[2] = TurnMessage("user", "说说这场演出怎么开场。")
        self.assertEqual(pending_notice_reply(history[:4], request), "本次活动延期举行，具体时间另行通知。")

    def test_does_not_guess_or_override_other_instructions(self):
        requests = (
            "如果摄影展览延期，日期待定，起草一份通知。",
            "不是说摄影展览延期了，时间未定，写一句通知。",
            "研讨会延期，日期待定，先别写通知。",
            "研讨会延期，日期待定，不过刚定到周五了，写句通知。",
            "研讨会和读书会延期，时间另行通知，写一句通知。",
            "讲座延期了，时间还没定，写一句通知，还要带上退票办法。",
            "讲座延期了，地点待定，写一句通知。",
            "讲座延期了吗？时间待定，写一句通知。",
            "写个通知，日期未知。",
            "讲座延期了，时间未定。",
        )
        for request in requests:
            with self.subTest(request=request):
                self.assertIsNone(pending_notice_reply([], request))
