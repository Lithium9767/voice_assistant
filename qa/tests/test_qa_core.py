"""成员 4 单元测试（`qa/tests`）。

运行方式（仓库根目录）：

    python -m unittest discover -s qa/tests -v
    # 或只跑本文件
    python -m unittest qa.tests.test_qa_core -v

设计原则：只测**不依赖大模型和树莓派**的部分（数据集一致性、标定、检索契约、路由、KWS 词表生成），
这样队友在任何机器上 `git clone` 后都能一条命令自检。
"""

from __future__ import annotations

import contextlib
import csv
import shutil
import sys
import tempfile
import unittest
from unittest.mock import Mock
from pathlib import Path


class TestWakeWordFilter(unittest.TestCase):
    def test_competing_pronunciation_is_consumed_without_waking_engine(self):
        import numpy as np
        from qa.kws import WakeWordSpotter

        detector = WakeWordSpotter.__new__(WakeWordSpotter)
        detector._pending = np.empty(0, dtype=np.float32)
        detector.stream = Mock()
        detector.spotter = Mock()
        detector.accepted_words = {"你好小派"}
        detector.spotter.is_ready.side_effect = [True, False, True, False]
        detector.spotter.get_result.side_effect = ["你好小白", "你好小派"]
        block = np.zeros(1600, dtype=np.int16)
        self.assertIsNone(detector.feed(block))
        self.assertEqual(detector.feed(block), "你好小派")
        self.assertEqual(detector.spotter.reset_stream.call_count, 2)


@contextlib.contextmanager
def temp_dir():
    """在仓库内建一次性目录（不用系统临时目录：部分沙箱/杀软会拦截那里的写入）。"""
    import uuid

    d = Path(__file__).resolve().parent / "_tmp" / uuid.uuid4().hex[:8]
    d.mkdir(parents=True, exist_ok=True)
    try:
        yield d
    finally:
        shutil.rmtree(d, ignore_errors=True)

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from qa.local_qa import DATA_DIR, IntentRouter, LocalQA, load_faq_csv, load_qa_pairs
from qa.make_keywords import build_keyword_line, load_tokens
from qa.retrievers import ScoreCalibrator, make_retriever
from qa.tokenizers import BertWordPieceTokenizer

try:
    import jieba  # noqa: F401

    HAVE_JIEBA = True
except ImportError:
    HAVE_JIEBA = False


class TestDataset(unittest.TestCase):
    def test_faq_loaded(self):
        rows = load_faq_csv(DATA_DIR / "faq.csv")
        self.assertGreaterEqual(len(rows), 200, "FAQ 规模不应低于 200 条")
        self.assertTrue(all(q and a for q, a, _ in rows))

    def test_eval_gold_ids_valid(self):
        faq = load_faq_csv(DATA_DIR / "faq.csv")
        for name in ("qa_eval.csv", "qa_dev.csv"):
            rows = load_qa_pairs(DATA_DIR / name)
            self.assertGreater(len(rows), 0, name)
            for query, gold in rows:
                self.assertTrue(query)
                if gold >= 0:
                    self.assertLess(gold, len(faq), f"{name} 的 gold_id {gold} 越界")

    def test_dev_test_disjoint(self):
        eval_rows = load_qa_pairs(DATA_DIR / "qa_eval.csv")
        dev_rows = load_qa_pairs(DATA_DIR / "qa_dev.csv")
        self.assertEqual({q for q, _ in eval_rows} & {q for q, _ in dev_rows}, set(),
                         "dev 与 test 的 query 必须互斥，否则阈值标定会泄漏")


class TestCalibrator(unittest.TestCase):
    def test_monotone_and_separation(self):
        cal = ScoreCalibrator.fit(pos=[0.9, 0.85, 0.8, 0.75], neg=[0.3, 0.25, 0.35, 0.2])
        self.assertGreater(cal.transform(0.9), cal.transform(0.5))
        self.assertGreater(cal.transform(0.5), cal.transform(0.2))
        self.assertGreater(cal.transform(0.85), 0.5)
        self.assertLess(cal.transform(0.25), 0.5)
        for x in (0.0, 0.5, 1.0):
            self.assertTrue(0.0 <= cal.transform(x) <= 1.0)

    def test_degenerate_input(self):
        cal = ScoreCalibrator.fit(pos=[], neg=[])
        self.assertIsNotNone(cal)
        self.assertTrue(0.0 <= cal.transform(0.7) <= 1.0)


@unittest.skipUnless(HAVE_JIEBA, "需要 jieba")
class TestRetrievers(unittest.TestCase):
    docs = ["图书馆开放到几点", "宿舍可以用大功率电器吗", "怎么加入社团"]

    def test_tfidf_and_bm25_shape(self):
        for name in ("tfidf", "bm25"):
            r = make_retriever(name).fit(self.docs)
            scores = r.score_all("图书馆几点开门")
            self.assertEqual(scores.shape, (len(self.docs),))
            self.assertEqual(int(scores.argmax()), 0, f"{name} 应把最相关的一条排第一")

    def test_lsa_runs(self):
        r = make_retriever("lsa").fit(self.docs)
        self.assertEqual(r.score_all("宿舍能用电器吗").shape, (len(self.docs),))


@unittest.skipUnless(HAVE_JIEBA, "需要 jieba")
class TestLocalQA(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qa = LocalQA(backend="bm25")

    def test_answer_contract(self):
        ans, score, margin = self.qa.answer("图书馆开放到几点")
        self.assertIsInstance(ans, str)
        self.assertTrue(ans)
        self.assertGreaterEqual(score, 0.0)
        self.assertLessEqual(score, 1.0)
        self.assertGreaterEqual(margin, 0.0)
        self.assertLessEqual(margin, 1.0)

    def test_exact_question_hits(self):
        ans, score, _ = self.qa.answer("图书馆开放到几点")
        self.assertIn("十点", ans)
        self.assertGreater(score, 0.8)

    def test_empty_query(self):
        self.assertEqual(self.qa.answer(""), ("", 0.0, 0.0))

    def test_retrieve_topk(self):
        hits = self.qa.retrieve("宿舍电费怎么交", topk=3)
        self.assertEqual(len(hits), 3)
        self.assertGreaterEqual(hits[0]["score"], hits[-1]["score"])


@unittest.skipUnless(HAVE_JIEBA, "需要 jieba")
class TestRouter(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.qa = LocalQA(backend="bm25")
        params = DATA_DIR / "router_params.json"
        cls.router = IntentRouter(qa=cls.qa, params_path=params)

    def test_command(self):
        for text in ("停下", "声音小一点", "退出", "再说一遍"):
            self.assertEqual(self.router.route(text), "cmd", text)

    def test_chat(self):
        for text in ("你好", "我今天心情不错", "陪我聊聊天"):
            self.assertEqual(self.router.route(text), "chat", text)

    def test_qa(self):
        for text in ("图书馆开放到几点", "宿舍可以用大功率电器吗"):
            self.assertEqual(self.router.route(text), "qa", text)

    def test_empty(self):
        self.assertEqual(self.router.route(""), "chat")


class TestKwsKeywords(unittest.TestCase):
    def test_build_line(self):
        tokens = {ch: i for i, ch in enumerate("你好小派")}
        line = build_keyword_line("你好小派", tokens, boost=2.0, threshold=0.35)
        self.assertEqual(line, "你 好 小 派 :2 #0.35")

    def test_missing_char_raises(self):
        tokens = {ch: i for i, ch in enumerate("你好")}
        with self.assertRaises(ValueError):
            build_keyword_line("你好小派", tokens)

    def test_sniff_ppinyin(self):
        from qa.make_keywords import sniff_tokens_type

        ppinyin_vocab = {"n": 0, "ǐ": 1, "h": 2, "ǎo": 3, "<blk>": 4}
        self.assertEqual(sniff_tokens_type(ppinyin_vocab), "ppinyin")
        self.assertEqual(sniff_tokens_type({ch: i for i, ch in enumerate("你好小派")}), "cjkchar")

    def test_ppinyin_line_matches_official_example(self):
        """真实模型 sherpa-onnx-kws-zipformer-wenetspeech-3.3M 的词表是 ppinyin，
        官方示例格式为 `n ǐ h ǎo x iǎo p ài @你好小派`。"""
        try:
            import pypinyin  # noqa: F401
        except ImportError:
            self.skipTest("需要 pypinyin")
        from qa.make_keywords import build_keyword_line

        tokens = {t: i for i, t in enumerate(["n", "ǐ", "h", "ǎo", "x", "iǎo", "p", "ài"])}
        line = build_keyword_line("你好小派", tokens, tokens_type="ppinyin",
                                  boost=2.0, threshold=0.35)
        self.assertEqual(line, "n ǐ h ǎo x iǎo p ài :2 #0.35 @你好小派")

    def test_load_synthetic_tokens(self):
        with temp_dir() as td:
            p = Path(td) / "tokens.txt"
            p.write_text("你 1\n好 2\n小 3\n派 4\n", encoding="utf-8")
            tokens = load_tokens(p)
            self.assertEqual(tokens["派"], 4)
            self.assertEqual(build_keyword_line("你好", tokens), "你 好 :2 #0.35")


class TestWordPiece(unittest.TestCase):
    def test_encode_with_synthetic_vocab(self):
        vocab = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "你", "好", "a", "##b"]
        with temp_dir() as td:
            p = Path(td) / "vocab.txt"
            p.write_text("\n".join(vocab) + "\n", encoding="utf-8")
            tok = BertWordPieceTokenizer(p, max_len=8)
            enc = tok.encode("你好ab")
            ids = enc["input_ids"][0]
            self.assertEqual(ids[0], 2)   # [CLS]
            self.assertEqual(ids[-1], 3)  # [SEP]
            self.assertEqual(len(enc["attention_mask"][0]), len(ids))
            self.assertIn(4, ids)         # 你
            self.assertIn(7, ids)         # ##b


class TestSanitize(unittest.TestCase):
    def test_strips_markdown_link_emoji_bracket(self):
        from qa.fusion import sanitize_for_tts

        raw = "**答案**：你好 [链接](http://x.com) （详见通知）🎉  多  空格"
        out = sanitize_for_tts(raw)
        for bad in ("**", "http", "（详见通知）", "🎉"):
            self.assertNotIn(bad, out)
        self.assertNotIn("  ", out)
        self.assertTrue(out.endswith(("。", "！", "？")))

    def test_truncates_at_punctuation(self):
        from qa.fusion import sanitize_for_tts

        raw = "第一句比较长，第二句也比较长，第三句还是长，第四句依旧很长，第五句结束。"
        out = sanitize_for_tts(raw, max_chars=16)
        self.assertLessEqual(len(out), 17)
        self.assertTrue(out.endswith(("，", "。", "；", "、", "！", "？")))


@unittest.skipUnless(HAVE_JIEBA, "需要 jieba")
class TestFusion(unittest.TestCase):
    class EchoPromptDialogue:
        """假对话模型：从提示词里抽【标准答案】原样吐回，用来验证“事实只来自检索”这条链路。"""

        def __init__(self):
            self.cancelled = False
            self.prompts = []

        def stream(self, history, text):
            import re

            self.prompts.append(text)
            yield "好的，"
            m = re.search(r"【标准答案】(.*?)\n", text, re.S)
            if m:
                yield m.group(1)

        def cancel(self):
            self.cancelled = True

    @classmethod
    def setUpClass(cls):
        cls.qa = LocalQA(backend="bm25")

    def test_retrieve_hit_and_miss(self):
        from qa.fusion import RetrieveThenGenerate

        fusion = RetrieveThenGenerate(self.qa)
        hit = fusion.retrieve("图书馆开放到几点")
        self.assertEqual(hit.source, "retrieval")
        self.assertGreaterEqual(hit.score, 0.65)
        self.assertIn("十点", hit.answer)
        miss = fusion.retrieve("今天天气怎么样")
        self.assertEqual(miss.source, "none")
        self.assertEqual(miss.answer, "")

    def test_polish_keeps_facts_from_retrieval(self):
        from qa.fusion import GroundedDialogue

        fake = self.EchoPromptDialogue()
        dlg = GroundedDialogue(self.qa, fake)
        text = "".join(dlg.stream([], "图书馆开放到几点"))
        self.assertIn("十点", text, "润色后事实必须来自检索答案")
        self.assertNotIn("**", text)
        self.assertTrue(fake.prompts and "【标准答案】" in fake.prompts[0])

    def test_polish_false_returns_raw_answer(self):
        from qa.fusion import GroundedDialogue

        dlg = GroundedDialogue(self.qa, None, polish=False)
        text = "".join(dlg.stream([], "图书馆开放到几点"))
        self.assertIn("十点", text)

    def test_fallback_delegates_to_base(self):
        from mocks.mock_modules import MockDialogue

        from qa.fusion import GroundedDialogue

        base = MockDialogue(first_token_delay=0.0, chunk_delay=0.0)
        dlg = GroundedDialogue(self.qa, base)
        text = "".join(dlg.stream([], "今天天气怎么样"))
        # MockDialogue 的“天气”分支脚本，能证明请求确实被转交给了对话模型
        self.assertIn("天津天气晴朗", text, "未命中知识库时应原样交给对话模型")

    def test_cancel_stops_stream(self):
        from qa.fusion import GroundedDialogue

        dlg = GroundedDialogue(self.qa, self.EchoPromptDialogue())
        gen = dlg.stream([], "图书馆开放到几点")
        next(gen)
        dlg.cancel()
        rest = list(gen)
        self.assertEqual(rest, [])


@unittest.skipUnless(HAVE_JIEBA, "需要 jieba")
class TestD1RealCases(unittest.TestCase):
    """真实口语回归集：成员 1 的 D1 录音集转写（音频在 assets/d1/，不入 Git）。

    为什么要有这一组：合成的考卷再像口语，也漏掉了真实插话的形态——
    “先别说了，换个话题聊聊今天天气”这类 15 字以上的句子，早期规则按整句长度判定会漏判成 chat，
    用户喊了“别说了”机器人还在讲。把真实句子固化成回归用例，规则改动就不会悄悄退化。
    """

    @classmethod
    def setUpClass(cls):
        cls.qa = LocalQA(backend="bm25")
        cls.router = IntentRouter(qa=cls.qa, params_path=DATA_DIR / "router_params.json")
        rows = []
        with (DATA_DIR / "route_d1_cases.csv").open("r", encoding="utf-8-sig", newline="") as f:
            for row in csv.reader(f):
                if len(row) < 2 or row[0].strip().lower() == "query":
                    continue
                rows.append((row[0].strip(), row[1].strip(), row[2].strip() if len(row) > 2 else ""))
        cls.rows = rows

    def test_barge_in_phrases_are_commands(self):
        n = 0
        for text, _gold, scene in self.rows:
            if scene != "barge_in":
                continue
            n += 1
            self.assertEqual(self.router.route(text), "cmd", f"D1 真实打断句被漏判：{text}")
        self.assertGreaterEqual(n, 3, "D1 回归集应至少含 3 条 barge_in")

    def test_overall_accuracy_on_real_speech(self):
        hits = sum(1 for t, g, _ in self.rows if self.router.route(t) == g)
        self.assertGreaterEqual(
            hits / len(self.rows), 0.88, f"D1 真实集准确率只有 {hits}/{len(self.rows)}"
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
