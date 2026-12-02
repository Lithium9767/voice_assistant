from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from .bench_dialogue import DEFAULT_CASES, load_cases
from .phase2_bench import measure, schedule, server_memory
from .native_dialogue import open_native_dialogue


class ScriptedServer:
    server_pid = None

    def __init__(self, cold_cache=0):
        self.requests = []
        self.cold_cache = cold_cache

    def raw_completion(self, messages, *, cache_prompt, seed, max_tokens=None, stats=None):
        self.requests.append((messages, cache_prompt, seed, max_tokens))
        if max_tokens == 1:
            yield "上一轮生成。"
            return
        yield " "
        yield "第一小段，"
        yield "第一句完。"
        yield "第二句。"
        yield "第三句。"
        stats.update(usage={"prompt_tokens_details": {"cached_tokens": 11 if cache_prompt else self.cold_cache}})


class Phase2BenchTests(unittest.TestCase):
    def setUp(self):
        self.cases = load_cases(DEFAULT_CASES)

    def test_same_current_inputs_prime_only_previous_turn(self):
        service = ScriptedServer()
        cold, warm = (measure(service, self.cases[7], mode, prompt_budget=1000, seed=42)
                      for mode in ("cold", "warm"))
        prime, actual, second_prime, second_actual = service.requests
        self.assertEqual(prime, second_prime)
        self.assertEqual(prime, (actual[0][:-2], False, 42, 1))
        self.assertNotIn(self.cases[7].prompt, str(prime[0]))
        self.assertEqual((actual[1:], second_actual[1:]), ((False, 42, None), (True, 42, None)))
        self.assertEqual(cold["messages_sha256"], warm["messages_sha256"])
        self.assertEqual([cold["cached_prompt_tokens"], warm["cached_prompt_tokens"]], [0, 11])
        self.assertEqual(warm["first_tts_text"], "第一小段，")
        self.assertLessEqual(warm["ttft_ms"], warm["first_tts_text_ms"])
        self.assertEqual(warm["reply"], "第一小段，第一句完。第二句。")
        self.assertIn("第三句。", warm["raw_model_text"])
        with self.assertRaisesRegex(RuntimeError, "cached tokens"):
            measure(ScriptedServer(cold_cache=5), self.cases[7], "cold", prompt_budget=1000, seed=42)

    def test_two_rounds_reverse_each_case_order_and_each_pair(self):
        rows = list(schedule(self.cases, 2, "both"))
        self.assertEqual([case.id for rep, case, _ in rows if rep == 1][::2], [c.id for c in self.cases])
        self.assertEqual([case.id for rep, case, _ in rows if rep == 2][::2], [c.id for c in reversed(self.cases)])
        for case in self.cases:
            arms = [cache for _, cur, cache in rows if cur.id == case.id]
            self.assertEqual(arms[:2], arms[2:][::-1])
            self.assertEqual(set(arms), {"cold", "warm"})
        self.assertTrue(all(cache == "warm" for _, _, cache in schedule(self.cases, 1, "warm")))

    def test_reads_server_rss_and_process_high_watermark_only(self):
        with TemporaryDirectory() as directory:
            proc = Path(directory)
            (proc / "111").mkdir()
            (proc / "111" / "status").write_text("VmHWM:\t700 kB\nVmRSS:\t652 kB\nVmSize:\t3000 kB")
            self.assertEqual(server_memory(111, proc=proc), {"vmrss_kib": 652, "vmhwm_kib": 700})
            self.assertEqual(server_memory(999, proc=proc), {"vmrss_kib": None, "vmhwm_kib": None})

    def test_batch_size_is_forwarded_and_optional_for_other_callers(self):
        with TemporaryDirectory() as directory:
            model = Path(directory) / "model.gguf"
            binary = Path(directory) / "server"
            model.touch()
            binary.touch()
            with patch("dialogue.native_dialogue.subprocess.Popen") as popen, patch("dialogue.native_dialogue._wait_for_model"):
                for batch in (None, 256):
                    with open_native_dialogue(model, executable=binary, batch_size=batch):
                        args = popen.call_args.args[0]
                        self.assertEqual("--batch-size" in args, batch is not None)
                        if batch is not None:
                            self.assertEqual(args[args.index("--batch-size") + 1], str(batch))
                with self.assertRaisesRegex(ValueError, "batch_size"):
                    with open_native_dialogue(model, executable=binary, batch_size=0):
                        self.fail("invalid batch size started a server")
