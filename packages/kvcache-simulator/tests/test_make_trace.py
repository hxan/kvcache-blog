"""make-trace: the properties that make a converted trace meaningful."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kvcache_sim.make_trace import (CharTokenizer, chain_ids, convert, order_by_time, read_openai_chat,
                                    read_sglang_log, read_text_lines, read_tokens, _looks_truncated)
from kvcache_sim.plan import build_execution_plan
from kvcache_sim.trace import parse_trace_lines


class ChainIds(unittest.TestCase):
    def test_same_prefix_same_ids_then_diverge(self):
        a = list(range(0, 10))            # blocks of 4: [0-3][4-7][8-9]
        b = list(range(0, 8)) + [99, 98]  # shares the first two blocks, differs in the third
        ia, ib = chain_ids(a, 4), chain_ids(b, 4)
        self.assertEqual(ia[:2], ib[:2])
        self.assertNotEqual(ia[2], ib[2])
        self.assertEqual(len(ia), 3)      # a partial last block still gets an id

    def test_id_depends_on_everything_before_it(self):
        # identical 2nd block content, different 1st block -> the 2nd block ids must differ (KV is context dependent)
        x = chain_ids([1, 2, 3, 4, 7, 7, 7, 7], 4)
        y = chain_ids([9, 9, 9, 9, 7, 7, 7, 7], 4)
        self.assertNotEqual(x[1], y[1])

    def test_namespace_separates_tenants(self):
        self.assertNotEqual(chain_ids([1, 2, 3, 4], 4, "a"), chain_ids([1, 2, 3, 4], 4, "b"))

    def test_deterministic(self):
        self.assertEqual(chain_ids(list(range(100)), 8), chain_ids(list(range(100)), 8))


class EndToEnd(unittest.TestCase):
    def _plan(self, rows):
        t = parse_trace_lines([json.dumps(r) for r in rows])
        return build_execution_plan(t, warmup_fraction=0.0)

    def test_shared_system_prompt_becomes_a_shared_trie_path(self):
        sysp = "You are a helpful assistant. " * 40                       # long shared prefix
        rows = [{"timestamp": i, "input_ids": None, "text": sysp + f"question number {i} " * 5, "truncated": False}
                for i in range(6)]
        out, st = convert(rows, block=16, tokenizer=CharTokenizer(), drop_truncated=True)
        self.assertEqual(st["kept"], 6)
        plan = self._plan(out)
        # 6 requests, each ~ (shared prefix blocks + own blocks); the shared part must collapse to one path
        shared_blocks = len(sysp.encode()) // 4 // 16
        total_blocks = sum(len(r["hash_ids"]) for r in out)
        self.assertLess(plan.unique_blocks, total_blocks - 4 * shared_blocks)

    def test_multi_turn_extension_hits_in_the_simulator(self):
        # turn 2 = turn 1 text + more.  With unlimited cache the whole of turn 1 must be reused.
        t1 = "hello world " * 60
        t2 = t1 + " and a follow up question " * 10
        rows = [{"timestamp": 0, "input_ids": None, "text": t1, "truncated": False},
                {"timestamp": 1, "input_ids": None, "text": t2, "truncated": False}]
        out, _ = convert(rows, block=16, tokenizer=CharTokenizer())
        from kvcache_sim.policies import simulate_ceiling
        r = simulate_ceiling(self._plan(out))
        full_blocks_t1 = len(CharTokenizer().encode(t1)) // 16
        self.assertGreaterEqual(r.hitTokens, full_blocks_t1 * 16 - 16)
        self.assertGreater(r.hitTokens, 0)

    def test_logged_input_ids_are_preferred_over_text(self):
        rows = [{"timestamp": 0, "input_ids": list(range(40)), "text": "ignored", "truncated": False}]
        out, st = convert(rows, block=8, tokenizer=CharTokenizer())
        self.assertEqual(out[0]["input_length"], 40)
        self.assertEqual(st["used_input_ids"], 1)
        self.assertEqual(len(out[0]["hash_ids"]), 5)


class Readers(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory(); self.d = Path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def test_sglang_json_log_with_asctime_prefix(self):
        # shape taken from log_utils.log_json + the stdout/file formatter "[%(asctime)s] %(message)s"
        recv = {"timestamp": "2026-11-27T10:00:00.500000", "event": "request.received", "rid": "r1",
                "obj": {"text": None, "input_ids": [5, 6, 7, 8], "sampling_params": {"max_new_tokens": 8}}}
        fin = {"timestamp": "2026-11-27T10:00:02.000000", "event": "request.finished", "rid": "r1",
               "obj": {"input_ids": [5, 6, 7, 8]}, "out": {"meta_info": {}}}
        p = self.d / "host_0.log"
        p.write_text("[2026-11-27 10:00:00] " + json.dumps(recv) + "\n[2026-11-27 10:00:02] " + json.dumps(fin) + "\nnot json\n",
                     encoding="utf-8")
        rows = list(read_sglang_log(str(p)))
        self.assertEqual(len(rows), 1)                               # finished event must not create a second row
        self.assertEqual(rows[0]["input_ids"], [5, 6, 7, 8])

    def test_sglang_log_without_received_events_explains_how_to_fix_it(self):
        p = self.d / "x.log"; p.write_text("[t] hello\n", encoding="utf-8")
        with self.assertRaises(ValueError) as cm:
            list(read_sglang_log(str(p)))
        self.assertIn("--log-requests-level 3", str(cm.exception))

    def test_truncation_markers_match_the_real_logger(self):
        # level 2: list > 2048 -> head 1024 + ["..."] + tail 1024 ; str > 2048 -> head + "..." + tail
        ids = list(range(1024)) + ["..."] + list(range(1024))
        self.assertTrue(_looks_truncated(ids, None))
        text = "a" * 1024 + "..." + "b" * 1024
        self.assertTrue(_looks_truncated(None, text))
        self.assertFalse(_looks_truncated(list(range(5000)), "a" * 5000))      # level 3: untouched

    def test_truncated_rows_are_dropped_and_counted(self):
        rows = [{"timestamp": 0, "input_ids": list(range(1024)) + ["..."] + list(range(1024)), "text": None, "truncated": True},
                {"timestamp": 1, "input_ids": list(range(30)), "text": None, "truncated": False}]
        out, st = convert(rows, block=8, tokenizer=CharTokenizer())
        self.assertEqual((st["kept"], st["truncated_dropped"]), (1, 1))

    def test_chat_messages_and_prompt_forms(self):
        p = self.d / "c.jsonl"
        lines = [{"timestamp": 2, "messages": [{"role": "system", "content": "S"}, {"role": "user", "content": "hi"}]},
                 {"timestamp": 1, "prompt": "plain prompt"},
                 {"body": {"messages": [{"role": "user", "content": [{"type": "text", "text": "parts"}]}]}}]
        p.write_text("\n".join(json.dumps(x) for x in lines), encoding="utf-8")
        rows = list(read_openai_chat(str(p)))
        self.assertEqual(len(rows), 3)
        self.assertIn("parts", rows[2]["text"])

    def test_text_and_token_files(self):
        t = self.d / "t.txt"; t.write_text("one\n\ntwo\n", encoding="utf-8")
        self.assertEqual(len(list(read_text_lines(str(t)))), 2)
        k = self.d / "k.jsonl"; k.write_text(json.dumps({"input_ids": [1, 2, 3]}) + "\n", encoding="utf-8")
        self.assertEqual(list(read_tokens(str(k)))[0]["input_ids"], [1, 2, 3])


class Ordering(unittest.TestCase):
    def test_sorted_by_time_and_rebased(self):
        rows = [{"timestamp": "2026-11-27T10:00:05", "input_length": 1, "hash_ids": ["a"]},
                {"timestamp": "2026-11-27T10:00:01", "input_length": 1, "hash_ids": ["b"]}]
        out = order_by_time(rows)
        self.assertEqual([r["hash_ids"][0] for r in out], ["b", "a"])
        self.assertEqual(out[0]["timestamp"], 0)
        self.assertEqual(out[1]["timestamp"], 4000)

    def test_unparseable_timestamps_keep_file_order(self):
        rows = [{"timestamp": "weird", "input_length": 1, "hash_ids": ["a"]},
                {"timestamp": "other", "input_length": 1, "hash_ids": ["b"]}]
        self.assertEqual([r["hash_ids"][0] for r in order_by_time(rows)], ["a", "b"])


if __name__ == "__main__":
    unittest.main()
