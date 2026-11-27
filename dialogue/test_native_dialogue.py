"""Transport and interruption regressions for the offline llama.cpp backend."""

import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Event, Thread
import unittest

from core.interfaces import TurnMessage
from .native_dialogue import NativeDialogue, _messages


class NativeDialogueTests(unittest.TestCase):
    def setUp(self):
        self.inputs = []
        self.entered = Event()
        self.release = Event()
        owner = self

        class StreamHandler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_POST(self):
                data = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                owner.inputs.append(data)
                prompt = data["messages"][-1]["content"]
                if prompt == "等待旧请求":
                    owner.entered.set()
                    owner.release.wait(3)
                if any("长历史" in m["content"] for m in data["messages"]):
                    self.send_response(400)
                    self.end_headers()
                    self.wfile.write(b'{"error":{"type":"exceed_context_size_error"}}')
                    return
                try:
                    self.send_response(200)
                    self.send_header("Content-Type", "text/event-stream")
                    self.end_headers()
                    for delta in [{"reasoning_content": "推理专用"}, {"content": "<thi"},
                                  {"content": "nk>不可见</think>可"}, {"content": "以。"}]:
                        body = json.dumps({"choices": [{"delta": delta}]}).encode()
                        self.wfile.write(b"data: " + body + b"\n\n")
                    self.wfile.write(b"data: [DONE]\n\n")
                except OSError:
                    pass  # The old client cancelled while this request was blocked.

        server = ThreadingHTTPServer(("127.0.0.1", 0), StreamHandler)
        worker = Thread(target=server.serve_forever, kwargs={"poll_interval": .02}, daemon=True)
        worker.start()
        self.model = NativeDialogue(server.server_port, "unit-test", 96)
        self.addCleanup(server.server_close)
        self.addCleanup(worker.join, 2)
        self.addCleanup(server.shutdown)
        self.addCleanup(self.release.set)
        self.addCleanup(self.model.close)

    def test_roles_and_interruption_belong_to_the_correct_turn(self):
        turns = [TurnMessage("user", "原话"), TurnMessage("assistant", "先说【被用户打断】"),
                 TurnMessage("user", "改口"), TurnMessage("assistant", "那就这样")]
        messages = _messages(turns, "最后一句", prompt_budget=1952)
        self.assertIn("打断", messages[3]["content"])
        self.assertEqual(messages[2]["content"], "先说")
        self.assertEqual(messages[-1]["content"], "最后一句")
        self.assertEqual(messages[-2]["role"], "assistant")

    def test_short_exchanges_keep_the_first_user_record_when_it_fits(self):
        turns = [TurnMessage("user", "登记的联系人是小陈。"), TurnMessage("assistant", "明白。")]
        for subject in ("车次", "住宿", "午饭", "回程"):
            turns.extend([TurnMessage("user", subject + "晚些再订。"), TurnMessage("assistant", "好。")])
        list(self.model.stream(turns, "还记得联系人的姓名吗？"))
        messages = self.inputs[-1]["messages"]
        self.assertEqual(messages[1]["content"], turns[0].content)
        self.assertEqual(len(messages), len(turns) + 2)

    def test_budget_boundary_never_keeps_an_orphan_assistant_reply(self):
        turns = [TurnMessage("user", "旧资料" * 1000), TurnMessage("assistant", "旧答。")]
        for number in range(3):
            turns.extend([TurnMessage("user", f"资料{number}"), TurnMessage("assistant", "收到")])
        messages = _messages(turns, "继续", prompt_budget=400)
        self.assertEqual([m["content"] for m in messages[1:-1]], [t.content for t in turns[2:]])

    def test_native_stream_hides_private_fields_and_split_thinking_tags(self):
        self.assertEqual("".join(self.model.stream([], "聊聊我的安排")), "可以。")
        self.assertFalse(self.inputs[0]["chat_template_kwargs"]["enable_thinking"])

    def test_new_turn_supersedes_an_unread_turn(self):
        old = self.model.stream([], "旧请求")
        new = self.model.stream([], "新请求")
        self.assertEqual(list(old), [])
        self.assertEqual("".join(new), "可以。")
        self.assertEqual(len(self.inputs), 1)

    def test_cancel_while_waiting_for_headers_allows_immediate_next_request(self):
        old = self.model.stream([], "等待旧请求")
        chunks, errors = [], []

        def drain():
            try:
                chunks.extend(old)
            except Exception as error:
                errors.append(error)

        worker = Thread(target=drain, daemon=True)
        worker.start()
        self.assertTrue(self.entered.wait(2))
        new = self.model.stream([], "新请求")
        worker.join(2)
        self.assertFalse(worker.is_alive())
        self.assertEqual((chunks, errors), ([], []))
        self.assertEqual("".join(new), "可以。")

    def test_paused_old_stream_cannot_close_its_successor(self):
        old = self.model.stream([], "旧请求")
        self.assertEqual(next(old), "可")
        new = self.model.stream([], "新请求")
        self.assertEqual(next(new), "可")
        self.assertEqual(list(old), [])
        self.assertEqual("".join(new), "以。")

    def test_old_context_is_dropped_by_whole_turn_or_a_long_input_is_rejected(self):
        turns = [TurnMessage("user", "长历史"), TurnMessage("assistant", "回答"),
                 TurnMessage("user", "近处"), TurnMessage("assistant", "回应")]
        self.assertEqual("".join(self.model.stream(turns, "继续")), "可以。")
        self.assertEqual([x["content"] for x in self.inputs[-1]["messages"][1:]], ["近处", "回应", "继续"])
        self.assertIn("有点长", "".join(self.model.stream([], "长历史")))

    def test_grounded_verification_and_service_lifetime(self):
        self.assertEqual(list(self.model.stream_grounded([], "读一下", "东门关闭")), ["东门关闭。"])
        self.assertEqual(self.inputs, [])
        ref = "电量低于 35% 时，请勿拆封。"
        self.assertEqual("".join(self.model.stream_grounded([], "读一下", ref)), ref)
        self.model.close()
        self.model.cancel()
        with self.assertRaises(RuntimeError):
            self.model.stream([], "关闭后的问题")
