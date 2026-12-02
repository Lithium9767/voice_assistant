import unittest

from core.interfaces import TurnMessage
from .native_dialogue import _messages
from .phase2_half_interrupt import audit_observation, engine_index, examples, interrupted_turn, simulate


class HalfInterruptTest(unittest.TestCase):
    def setUp(self):
        self.row = {
            "case_id": "board1", "turn_id": 4, "source": "board", "prefix_source": "recording_review",
            "planned_text": "集合时先到石桥，然后从东门进。", "played_prefix": "集合时先",
            "next_prompt": "先改到南门，告诉我去哪里。", "required": [["南门", "南侧入口"]], "forbidden": ["东门"],
        }
        self.events = [
            {"event": "turn_committed", "turn_id": 4, "interrupted": True, "committed_text": "集合时先【被用户打断】"},
            {"event": "route_done", "turn_id": 5, "text": self.row["next_prompt"]},
            {"event": "turn_committed", "turn_id": 5, "interrupted": False, "committed_text": "到南侧入口。"},
        ]

    def test_exact_marker_and_original_unicode_at_zero_middle_and_end(self):
        text = " 你到🚪再等。"
        self.assertEqual(interrupted_turn(text, cutoff_chars=4), TurnMessage("assistant", " 你到🚪【被用户打断】", True))
        self.assertEqual(interrupted_turn(text, played_prefix="").content, "【尚未出声即被用户打断】")
        self.assertEqual(interrupted_turn(text, played_prefix=text).content, text + "【被用户打断】")
        for args in ({}, {"played_prefix": "到🚪"}, {"cutoff_chars": True}, {"cutoff_chars": -1},
                     {"cutoff_chars": len(text) + 1}, {"cutoff_chars": 2, "played_prefix": " 你"}):
            with self.subTest(args=args), self.assertRaises(ValueError):
                interrupted_turn(text, **args)

    def test_board_audit_uses_log_for_history_and_reply(self):
        row = dict(self.row, history_turn={"role": "assistant", "content": "operator guess"}, next_reply="东门")
        report = audit_observation(row, engine_index(self.events))
        self.assertEqual((report["source"], report["result"], report["naturalness"]), ("board_engine", "pass", None))
        self.assertEqual((report["history_exact"], report["missing"], report["extras"]), (True, [], []))

    def test_sentence_only_commit_fails_when_audio_confirms_a_partial_sentence(self):
        self.events[0]["committed_text"] = "【尚未出声即被用户打断】"
        report = audit_observation(self.row, engine_index(self.events))
        self.assertTrue(report["reply_exact"])
        self.assertEqual((report["result"], report["history_exact"]), ("fail", False))
        self.events[0]["committed_text"] = self.row["planned_text"] + "【被用户打断】"
        self.assertFalse(audit_observation(self.row, engine_index(self.events))["history_exact"])

    def test_missing_prefix_or_unfinished_next_turn_is_unverified(self):
        self.row.pop("played_prefix")
        self.events.append({"event": "player_sentence_done", "turn_id": 4, "text": "集合"})
        report = audit_observation(self.row, engine_index(self.events))
        self.assertIsNone(report["history_exact"])
        self.assertEqual(report["result"], "unverified")
        self.row["cutoff_chars"] = 4
        self.events[2]["interrupted"] = True
        report = audit_observation(self.row, engine_index(self.events))
        self.assertIsNone(report["reply_exact"])
        self.assertEqual(report["result"], "unverified")

    def test_engine_only_uses_adjacent_turns_and_rejects_duplicate_sessions(self):
        self.events[1]["text"] = "其他问题"
        self.assertFalse(audit_observation(self.row, engine_index(self.events))["prompt_exact"])
        self.events[2]["turn_id"] = 6
        self.assertIsNone(audit_observation(self.row, engine_index(self.events))["next_reply"])
        with self.assertRaises(ValueError):
            engine_index(self.events + [self.events[0]])

    def test_board_operator_transcript_and_naturalness_are_separate(self):
        report = audit_observation(dict(self.row, history_turn={"role": "assistant", "interrupted": True,
                                                  "content": "集合时先【被用户打断】"},
                                        actual_prompt=self.row["next_prompt"], next_reply="东门", naturalness=True))
        self.assertEqual((report["source"], report["result"], report["naturalness"]), ("board_operator", "fail", True))
        self.assertEqual((report["missing"], report["extras"]), ([["南门", "南侧入口"]], ["东门"]))
        with self.assertRaises(ValueError):
            audit_observation(dict(self.row, prefix_source="simulated"))

    def test_sentence_boundary_is_not_counted_as_half_a_sentence(self):
        for prefix in ("", "集合时先到石桥", "集合时先到石桥，", self.row["planned_text"]):
            with self.subTest(prefix=prefix):
                report = audit_observation(dict(self.row, played_prefix=prefix), engine_index(self.events))
                self.assertFalse(report["half_sentence"])

    def test_simulation_supplies_only_heard_text_to_native_interface(self):
        case = list(examples())[-1]
        seen = []

        class DialogueSpy:
            def stream(self, history, question):
                seen.extend(_messages(history, question, prompt_budget=1024))
                return iter(("你还没", "选定。"))

        report, = simulate(DialogueSpy(), [case])
        self.assertIn(case["played_prefix"], [msg["content"] for msg in seen])
        self.assertIn("我打断刚才的回答", seen[-1]["content"])
        self.assertNotIn("星禾", str(seen))
        self.assertEqual((report["source"], report["result"]), ("text_replay", "pass"))


if __name__ == "__main__":
    unittest.main()
