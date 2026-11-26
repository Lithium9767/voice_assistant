"""Regression checks for the speech-facing Qwen stream, without model weights."""

import unittest
from threading import Thread
from unittest.mock import patch

from core.interfaces import TurnMessage
from dialogue import local_llm


class FakeLlama:
    def __init__(self, replies):
        self.replies = iter(replies)
        self.calls = []
        self.closed = []

    def n_ctx(self):
        return 1024

    def create_chat_completion(self, **options):
        self.calls.append(options)
        text = options["messages"][-1]["content"]
        chunks = next(self.replies)

        def stream():
            try:
                for delta in chunks:
                    yield {"choices": [{"delta": {"content": delta}}]}
            finally:
                self.closed.append(text)

        return stream()


class LocalDialogueTests(unittest.TestCase):
    def make_dialogue(self, replies):
        fake = FakeLlama(replies)
        with patch.object(local_llm, "Llama", return_value=fake):
            dialogue = local_llm.LocalLlamaDialogue("unused.gguf", warmup=False)
        return dialogue, fake

    def test_superseded_turn_cannot_start_later(self):
        dialogue, fake = self.make_dialogue([["先说新内容，", "接着说完。"]])
        old = dialogue.stream([], "旧问题")
        new = dialogue.stream([], "新问题")

        self.assertEqual(list(old), [])
        self.assertEqual(list(new), ["先说新内容，", "接着说完。"])
        self.assertEqual(len(fake.calls), 1)

    def test_resuming_cancelled_turn_leaves_new_stream_open(self):
        errors = []

        def interleave():
            try:
                dialogue, fake = self.make_dialogue([
                    ["旧回复，", "不该再读。"],
                    ["新回复，", "继续播放。"],
                ])
                old = dialogue.stream([], "旧问题")
                self.assertEqual(next(old), "旧回复，")
                dialogue.cancel()

                new = dialogue.stream([], "新问题")
                self.assertEqual(next(new), "新回复，")
                self.assertEqual(fake.closed, ["旧问题"])
                self.assertEqual(list(old), [])
                self.assertEqual(fake.closed, ["旧问题"])
                self.assertEqual(list(new), ["继续播放。"])
                self.assertEqual(fake.closed, ["旧问题", "新问题"])
            except Exception as exc:
                errors.append(exc)

        # The original bug could hold the model lock across a suspended yield.
        worker = Thread(target=interleave, daemon=True)
        worker.start()
        worker.join(timeout=3)
        self.assertFalse(worker.is_alive(), "suspended old reply blocked the next turn")
        if errors:
            raise errors[0]

    def test_chunked_markdown_and_decimal_do_not_end_reply_early(self):
        dialogue, _ = self.make_dialogue([[
            "**温", "度**是 3.", "14°。", " \n2", ". [小", "派](https://ex",
            "ample.test/a(b", "))说你好", "!第三句不该播。",
        ]])

        reply = " ".join("".join(dialogue.stream([], "请朗读")).split())
        self.assertEqual(reply, "温度是 3.14°。 小派说你好!")

    def test_interruption_markers_are_not_examples_of_assistant_speech(self):
        for spoken, marker in (
            ("已经播出的句子。", "【被用户打断】"),
            ("", "【尚未出声即被用户打断】"),
        ):
            with self.subTest(marker=marker):
                user_text = "换个话题"
                dialogue, fake = self.make_dialogue([["好，换个话题。"]])
                history = [
                    TurnMessage("user", "旧话题"),
                    TurnMessage("assistant", spoken + marker, interrupted=True),
                ]

                self.assertEqual("".join(dialogue.stream(history, user_text)), "好，换个话题。")
                request = fake.calls[0]
                assistant_texts = [
                    item["content"] for item in request["messages"] if item["role"] == "assistant"
                ]
                self.assertEqual(assistant_texts, [spoken] if spoken else [])
                latest_text = request["messages"][-1]["content"]
                self.assertIn(user_text, latest_text)
                self.assertIn("打断", latest_text)
                self.assertNotIn(marker, "".join(item["content"] for item in request["messages"]))
                self.assertIn(marker, request["stop"])


if __name__ == "__main__":
    unittest.main()
