"""generate_trace: the properties that must hold for ANY parameters."""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kvcache_sim.generate_trace import GenParams, PRESETS, describe, generate
from kvcache_sim.plan import build_execution_plan
from kvcache_sim.policies import simulate_ceiling
from kvcache_sim.trace import parse_trace_lines


def gen(**kw):
    base = dict(requests=400, block_size=64, seed=3)
    base.update(kw)
    return generate(GenParams(**base))


class Generator(unittest.TestCase):
    def test_exact_request_count_and_schema(self):
        for n in (1, 7, 400):
            rows = gen(requests=n)
            self.assertEqual(len(rows), n)
            for r in rows:
                self.assertEqual(set(r), {"timestamp", "input_length", "output_length", "block_size", "hash_ids"})

    def test_deterministic_and_seed_sensitive(self):
        self.assertEqual(gen(), gen())
        self.assertNotEqual(gen(seed=1), gen(seed=2))

    def test_block_count_matches_input_length(self):
        for bs in (16, 64, 512):
            for r in gen(block_size=bs):
                self.assertEqual(len(r["hash_ids"]), -(-r["input_length"] // bs), (bs, r["input_length"]))

    def test_timestamps_sorted(self):
        ts = [r["timestamp"] for r in gen()]
        self.assertEqual(ts, sorted(ts))

    def test_output_is_accepted_by_the_simulator_parser(self):
        rows = gen()
        t = parse_trace_lines([json.dumps(r) for r in rows])
        self.assertEqual(t.request_count, len(rows))
        self.assertEqual(t.block_size, 64)

    def test_follow_up_turn_really_extends_the_previous_prompt(self):
        # one session, no noise, no retries: turn k+1 must start with ALL full blocks of turn k.
        rows = generate(GenParams(requests=6, block_size=64, seed=1, turns_mean=50, oneshot_fraction=0, retry_fraction=0,
                                  edit_fraction=0, concurrent_sessions=1, system_variants=1, max_context_tokens=10**6))
        full = lambda r: r["input_length"] // 64
        shared_ok = 0
        for a, b in zip(rows, rows[1:]):
            k = full(a)
            if k and b["hash_ids"][:k] == a["hash_ids"][:k]:
                shared_ok += 1
        self.assertGreaterEqual(shared_ok, 4)

    def test_distinct_unrelated_prompts_do_not_share_blocks(self):
        rows = generate(GenParams(requests=50, block_size=64, seed=2, oneshot_fraction=0.999, system_tokens=0,
                                  system_variants=1, max_context_tokens=10**6, oneshot_tokens=2000))
        d = describe(rows)
        self.assertLess(d["repeatRate"], 0.05)

    def test_more_follow_up_turns_means_more_reuse(self):
        # oneshot_fraction=0 and a tiny system prompt isolate session structure: single-turn sessions
        # share almost nothing, multi-turn sessions pile up reusable context.  (A long shared system
        # prompt would dominate repeat rate and mask the difference.)
        lo = describe(gen(requests=1500, turns_mean=1.0, oneshot_fraction=0.0, system_tokens=64))["repeatRate"]
        hi = describe(gen(requests=1500, turns_mean=12, oneshot_fraction=0.0, system_tokens=64))["repeatRate"]
        self.assertGreater(hi, lo + 0.2)

    def test_more_one_shot_traffic_means_less_reuse(self):
        a = describe(gen(requests=1500, oneshot_fraction=0.05))["repeatRate"]
        b = describe(gen(requests=1500, oneshot_fraction=0.6))["repeatRate"]
        self.assertGreater(a, b)

    def test_ceiling_hit_rate_is_consistent_with_repeat_rate(self):
        # With infinite cache the simulator's ceiling counts only the contiguous prefix, so it can't exceed
        # the share of repeated blocks.
        rows = gen(requests=800)
        t = parse_trace_lines([json.dumps(r) for r in rows])
        plan = build_execution_plan(t, warmup_fraction=0.0)
        c = simulate_ceiling(plan)
        self.assertLessEqual(c.hitRate, describe(rows)["repeatRate"] + 0.02)

    def test_input_length_respects_the_context_cap(self):
        rows = gen(requests=600, max_context_tokens=5000, oneshot_tokens=4000)
        self.assertLessEqual(max(r["input_length"] for r in rows), 5000)

    def test_reply_tokens_is_exact_not_a_median(self):
        # 输出多少就是多少: EVERY request outputs EXACTLY reply_tokens (= 平均输出), no lognormal
        # around a median, no cap, no one-shot discount.
        for oneshot in (0, 0.2, 0.6):
            rows = gen(reply_tokens=350, oneshot_fraction=oneshot)
            self.assertEqual({r["output_length"] for r in rows}, {350}, oneshot)
        rows = gen(reply_tokens=0)
        self.assertEqual({r["output_length"] for r in rows}, {0})

    def test_macro_mode_hits_the_average_input_exactly(self):
        # 宏观模式: 平均输入校准到线上拉的平均值, 一分不差, 且不破坏前缀共享.
        rows = gen(requests=500, avg_input_tokens=5000, oneshot_fraction=0.2)
        self.assertEqual(sum(r["input_length"] for r in rows), 500 * 5000)
        self.assertGreater(describe(rows)["repeatRate"], 0.1)
        # calibration is exact for awkward averages too (fractional target rounds deterministically)
        rows = gen(requests=100, avg_input_tokens=1234.5, oneshot_fraction=0.0)
        self.assertEqual(sum(r["input_length"] for r in rows), int(round(1234.5 * 100)))

    def test_macro_mode_rejects_an_impossible_average(self):
        with self.assertRaises(ValueError):
            gen(requests=100, avg_input_tokens=0.5, oneshot_fraction=0, system_tokens=0, turns_mean=1)

    def test_target_repeat_rate_is_calibrated_by_solving_turns_mean(self):
        # 前缀宏观重复率: 填线上统计的重复率，生成器自动反推平均轮数命中它。
        rows = gen(requests=1200, target_repeat_rate=0.45, oneshot_fraction=0.2, system_tokens=1000)
        self.assertAlmostEqual(describe(rows)["repeatRate"], 0.45, delta=0.01)
        # 深会话 -> 高重复率: 同一个目标在 0.6 也要能命中
        rows = gen(requests=1200, target_repeat_rate=0.6, oneshot_fraction=0.1, system_tokens=1000)
        self.assertAlmostEqual(describe(rows)["repeatRate"], 0.6, delta=0.01)

    def test_target_repeat_rate_combines_with_avg_input_calibration(self):
        rows = gen(requests=1200, target_repeat_rate=0.45, avg_input_tokens=6000,
                   oneshot_fraction=0.2, system_tokens=1000, reply_tokens=300)
        self.assertAlmostEqual(describe(rows)["repeatRate"], 0.45, delta=0.01)
        self.assertEqual(sum(r["input_length"] for r in rows), 1200 * 6000)
        self.assertEqual({r["output_length"] for r in rows}, {300})

    def test_unreachable_target_repeat_rate_is_rejected_with_a_reason(self):
        with self.assertRaises(ValueError):
            gen(requests=300, target_repeat_rate=0.999, oneshot_fraction=0.9)

    def test_bad_parameters_are_rejected_with_a_reason(self):
        for kw in (dict(requests=0), dict(block_size=0), dict(oneshot_fraction=1.0), dict(turns_mean=0.5),
                   dict(max_context_tokens=100, system_tokens=3000)):
            with self.assertRaises(ValueError, msg=str(kw)):
                gen(**kw)

    def test_every_preset_runs(self):
        for k, (_, kw) in PRESETS.items():
            rows = generate(GenParams(**{**kw, "requests": 300, "block_size": 64, "seed": 1}))
            self.assertEqual(len(rows), 300, k)

    def test_block_estimate_is_a_safe_guard(self):
        # The web guard uses estimate_blocks() BEFORE generating.  It must not be badly LOW (that would let a huge
        # job through) nor absurdly HIGH (that would refuse reasonable jobs).  Checked across very different shapes.
        from kvcache_sim.generate_trace import estimate_blocks
        shapes = (dict(requests=1500, block_size=64), dict(requests=1500, block_size=512, oneshot_fraction=0.5),
                  dict(requests=1000, block_size=16), dict(requests=1500, turns_mean=2),
                  dict(requests=1500, turns_mean=15), dict(requests=1500, new_input_tokens=100),
                  dict(requests=1500, system_tokens=20000, oneshot_fraction=0.05))
        for kw in shapes:
            p = GenParams(**{"seed": 1, **kw})
            real = sum(len(r["hash_ids"]) for r in generate(p))
            ratio = estimate_blocks(p) / real
            self.assertGreater(ratio, 0.95, f"estimate too LOW for {kw}: {ratio:.2f}")      # never let a big job through
            self.assertLess(ratio, 3.0, f"estimate too HIGH for {kw}: {ratio:.2f}")         # not uselessly strict

    def test_tiny_and_extreme_settings_do_not_crash(self):
        for kw in (dict(requests=1), dict(block_size=1, requests=20, system_tokens=30, new_input_tokens=5, reply_tokens=5,
                                         oneshot_tokens=10, max_context_tokens=500),
                   dict(reply_tokens=0), dict(system_tokens=0, system_variants=1)):
            self.assertTrue(gen(**kw))


if __name__ == "__main__":
    unittest.main()

class SteadyConcurrency(unittest.TestCase):
    def test_window_stays_filled(self):
        from collections import Counter
        p = GenParams(requests=4000, block_size=256, seed=3, duration_s=3600, concurrent_sessions=16,
                      steady_concurrency=True, system_tokens=2000, new_input_tokens=200, reply_tokens=50,
                      oneshot_fraction=0.0, max_context_tokens=60000, turns_mean=6.0)
        rows = generate(p)
        stamps = [r['timestamp'] for r in rows]
        inside = sum(1 for t in stamps if t <= 3600 * 1000) / len(stamps)
        self.assertGreaterEqual(inside, 0.95)      # only the finishing tail of late sessions spills over
        self.assertLessEqual(max(stamps), 3600 * 1000 + 900 * 1000)
        per10 = Counter(t // 600_000 for t in stamps)
        filled = [per10[b] for b in per10 if 1 <= b <= 4]
        self.assertGreaterEqual(len(filled), 2)
        self.assertLessEqual(max(filled), min(filled) * 2.5, per10)
    def test_off_by_default(self):
        self.assertFalse(GenParams().steady_concurrency)
