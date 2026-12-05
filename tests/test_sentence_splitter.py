import unittest

from core.sentence_splitter import StreamingSentenceSplitter


class StreamingSentenceSplitterTests(unittest.TestCase):
    def test_later_clauses_count_content_after_each_split(self):
        first = "先说重点，"
        long_clause = "甲" * 15 + "，"
        # The short semicolon and spaces do not count towards the next 15 letters.
        combined = "乙" * 7 + "；  " + "丙" * 8 + ";"
        expected = [first, long_clause, combined, "结束。"]
        text = "".join(expected)
        for width in range(1, len(text) + 1):
            with self.subTest(width=width):
                splitter = StreamingSentenceSplitter()
                chunks = []
                for start in range(0, len(text), width):
                    chunks.extend(splitter.feed(text[start:start+width]))
                self.assertEqual(chunks + splitter.flush(), expected)

    def test_numeric_punctuation_can_span_deltas(self):
        splitter = StreamingSentenceSplitter()
        self.assertEqual(splitter.feed("出发时间是12:"), [])
        self.assertEqual(splitter.feed("30，"), ["出发时间是12:30，"])
        self.assertEqual(splitter.feed("甲" * 15 + "费用为1,"), [])
        self.assertEqual(splitter.feed("250."), [])
        self.assertEqual(splitter.feed("50元,"), ["甲" * 15 + "费用为1,250.50元,"])
        self.assertEqual(splitter.feed("只有3."), [])
        self.assertEqual(splitter.feed("还有一句。"), ["只有3.", "还有一句。"])
        self.assertEqual(splitter.flush(), [])

    def test_first_chunk_comma_setting_and_reset(self):
        splitter = StreamingSentenceSplitter(first_chunk_split_comma=False)
        self.assertEqual(splitter.feed("第一段有，逗号。"), ["第一段有，逗号。"])
        long_clause = "甲" * 15 + "，"
        self.assertEqual(splitter.feed(long_clause), [long_clause])
        splitter.reset()
        self.assertEqual(splitter.feed(long_clause), [])
        self.assertEqual(splitter.flush(), [long_clause])
