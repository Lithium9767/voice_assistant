"""Check literal values at the model-to-speech boundary, independent of token splitting."""

import unittest
from unittest.mock import patch

from dialogue.native_dialogue import NativeDialogue
from dialogue.spoken_output import _spoken_chunks


class SpokenOutputTests(unittest.TestCase):
    def test_symbols_and_markup_survive_arbitrary_chunk_boundaries(self):
        samples = [
            ("货架 A__7，标签 MX_08。", "货架 A__7，标签 MX_08。"),
            ("重量 2~5 千克，含量 5 ~ 8 克。", "重量 2~5 千克，含量 5 ~ 8 克。"),
            ("操作 `__init__` 和 `_tag`，然后算 3*4。", "操作 __init__ 和 _tag，然后算 3*4。"),
            ("**读** _原话_：~~旧值~~ 改为 **MX_08**。", "读 原话：旧值 改为 MX_08。"),
            ("> 引用\n> 7\n>=8\n>12\n>-3", "引用 > 7 >=8 >12 >-3"),
            ("先说 A_B。<think>不应播报 ~</think>再说 3~8。忽略。", "先说 A_B。再说 3~8。"),
        ]
        for source, expected in samples:
            for cut in range(len(source) + 1):
                with self.subTest(source=source, cut=cut):
                    self.assertEqual("".join(_spoken_chunks(iter([source[:cut], source[cut:]]))), expected)
            self.assertEqual("".join(_spoken_chunks(iter(source))), expected)

    def test_native_stream_releases_prefix_immediately_and_drops_pending_mark_on_cancel(self):
        model = NativeDialogue(0, "unused", 96)
        with patch.object(model, "_deltas", side_effect=[
            (part for part in ("编号 A_", "08，不得续出。")),
            (part for part in ("编号 `_tag`", "，范围 5~8。")),
        ]):
            old = model.stream([], "读当前内容")
            self.assertEqual(next(old), "编号 A")
            model.cancel()
            new = model.stream([], "读新的内容")
            self.assertEqual("".join(old), "")
            self.assertEqual("".join(new), "编号 _tag，范围 5~8。")


if __name__ == "__main__":
    unittest.main()
