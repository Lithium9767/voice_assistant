from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

from .eval_seq2seq_refined import FROZEN_PROMPTS, audit, frozen_prompts, paired_review
from .seq2seq_refine import CLARIFICATION, GuardedSeq2SeqDialogue, QINGYUN_PATH, canonical, issues, split_name


class StubDialogue:
    def __init__(self, chunks):
        self.chunks = chunks

    def stream(self, history, text):
        return iter(self.chunks)

    def cancel(self):
        pass


class Seq2SeqRefinementTests(unittest.TestCase):
    def test_duplicate_questions_share_split_across_punctuation_and_width(self):
        first = canonical("你好 Ａ？")
        second = canonical(" 你，好 a ！")
        self.assertEqual(first, second)
        self.assertEqual(split_name(first), split_name(second))

    def test_guard_holds_tokens_until_the_entire_reply_is_known(self):
        model = GuardedSeq2SeqDialogue(StubDialogue(["你好", "{face:", "71}"]))
        self.assertEqual(list(model.stream([], "你好")), [CLARIFICATION])
        self.assertIn("legacy_markup", issues("你好{face:71}"))
        clean = GuardedSeq2SeqDialogue(StubDialogue(["你", "好。"]))
        self.assertEqual(list(clean.stream([], "你好")), ["你好。"])
        self.assertEqual(list(clean.stream([], "   ")), [])

    def test_cancel_before_first_next_invalidates_buffered_response(self):
        model = GuardedSeq2SeqDialogue(StubDialogue(["你好。"]))
        pending = model.stream([], "你好")
        model.cancel()
        self.assertEqual(list(pending), [])
        self.assertEqual(list(model.stream([], "你好")), ["你好。"])

    def test_audit_excludes_question_answer_and_fuzzy_source_matches(self):
        prompts = [{"prompt": text} for text in ("你好呀", "新年快乐", "我今天心情真不错呀", "公园里的花开啦")]
        pairs = "你好呀？|见到你真好\n要不要散步|新年快乐！\n我今天心情真不错啊|听起来很好\n"
        with TemporaryDirectory() as tmp:
            zip_path = Path(tmp) / "fixture.zip"
            with ZipFile(zip_path, "w") as archive:
                archive.writestr(QINGYUN_PATH, pairs)
            self.assertEqual(audit(prompts, zip_path), 6)
        self.assertEqual([prompt["eligible_unseen"] for prompt in prompts], [False, False, False, True])
        self.assertEqual([prompt["excluded_because"] for prompt in prompts[:3]],
                         ["exact_question", "exact_answer", "near_source_text"])

    def test_blinding_removes_backend_name_and_leaves_real_ratings_blank(self):
        test, _ = frozen_prompts(FROZEN_PROMPTS)
        self.assertEqual(len(test), 60)
        for row in test[:4]:
            row.update(d3_reply="旧", clean_guarded_reply="新")
        blind, key = paired_review(test[:4])
        self.assertEqual(sum(row["reply_a_model"] == "d3" for row in key), 2)
        self.assertTrue(all(not row["preference_A_B_tie"] and "d3_reply" not in row for row in blind))


if __name__ == "__main__":
    unittest.main()
