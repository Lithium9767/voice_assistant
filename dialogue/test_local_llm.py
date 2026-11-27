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

    def test_topic_change_detaches_history_only_for_a_new_standalone_request(self):
        h = [TurnMessage("user", "我要办一场画展。"),
             TurnMessage("assistant", "我来介绍展馆。", interrupted=True)]
        model, fake = self.make_dialogue([["当然可以。"], ["咱们接着聊。"]])
        list(model.stream(h, "画展先放一放，给第一次参加马拉松的朋友一句鼓励。"))
        first = fake.calls[0]["messages"]
        self.assertEqual([m["role"] for m in first], ["system", "user"])
        self.assertNotIn("画展", first[-1]["content"])
        list(model.stream(h, "换个话题，不过刚才那条建议也记得保留。"))
        self.assertIn(h[0].content, [m["content"] for m in fake.calls[1]["messages"]])

    def test_requested_term_can_be_cancelled_and_never_loses_uncertainty(self):
        model, _ = self.make_dialogue([["这种线段称为直径。"], ["我不确定，可能叫直径。"]])
        prompt = "只说术语：过圆心并连接圆周的线段叫什么？"
        old = model.stream([], prompt)
        model.cancel()
        self.assertEqual(list(old), [])
        self.assertEqual("".join(model.stream([], prompt)), "直径。")
        self.assertIn("不确定", "".join(model.stream([], prompt)))

    def test_context_view_preserves_custom_instructions_and_multiline_requests(self):
        history = [TurnMessage("user", "我们在聊书法。"), TurnMessage("assistant", "要从篆书说起吗？")]
        model, fake = self.make_dialogue([["好。"], ["好。"]])
        model.system_prompt = "请用粤语。"
        list(model.stream(history, "只说一个术语，接下来讲什么？"))
        self.assertEqual(fake.calls[-1]["messages"][0]["content"], "请用粤语。")
        self.assertIn(history[1].content, [m["content"] for m in fake.calls[-1]["messages"]])
        model.system_prompt = local_llm.DEFAULT_SYSTEM_PROMPT
        list(model.stream(history, "只说一个术语。\n我指的是书法里的收笔。"))
        self.assertIn("我指的是书法里的收笔", fake.calls[-1]["messages"][-1]["content"])

    def test_grounded_short_source_needs_no_generated_tokens_and_can_be_superseded(self):
        model, fake = self.make_dialogue([["不应发布这个猜测。"]])
        pending = model.stream_grounded([], "傍晚见？", "傍晚不开门，请前往北侧。")
        model.cancel()
        self.assertEqual(list(pending), [])
        self.assertEqual(list(model.stream_grounded([], "傍晚见？", "傍晚不开门，请前往北侧。")),
                         ["傍晚不开门，请去北侧。"])
        self.assertEqual(fake.calls, [])
        source = "到达时间为 13:05，座位是 C-7。"
        self.assertEqual(list(model.stream_grounded([], "什么时候到？", source)), [source])
        self.assertEqual(fake.calls, [])
        source += "请从南门入场。"
        self.assertEqual(list(model.stream_grounded([], "几点到，怎么进？", source)), [source])
        self.assertEqual(len(fake.calls), 1)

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
