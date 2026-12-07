"""Property tests: invariants that must hold for ANY trace if the model is right.
These caught nothing by luck; each one encodes a physical fact about the system."""
from __future__ import annotations

import json
from pathlib import Path
import random
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kvcache_sim.plan import build_execution_plan
from kvcache_sim.policies import simulate_ceiling
from kvcache_sim.tiered import TierConfig, simulate_tiered
from kvcache_sim.trace import parse_trace_lines


def random_plan(seed, n_req=120, pool=60):
    rnd = random.Random(seed)
    nid = [1000]

    def new(k):
        out = list(range(nid[0], nid[0] + k)); nid[0] += k; return out

    sysp = [new(rnd.randint(2, 6)) for _ in range(3)]
    sessions = []
    reqs = []
    for _ in range(n_req):
        if sessions and rnd.random() < 0.7:
            i = rnd.randrange(len(sessions))
            ctx = sessions[i] + new(rnd.randint(1, 4))
            if rnd.random() < 0.15 and len(ctx) > 4:
                ctx = ctx[: rnd.randint(2, len(ctx) - 1)] + new(rnd.randint(1, 3))
            sessions[i] = ctx
        else:
            ctx = rnd.choice(sysp) + new(rnd.randint(1, 5))
            sessions.append(ctx)
        reqs.append(list(ctx))
    t = parse_trace_lines([json.dumps({"block_size": 64, "hash_ids": r, "input_length": len(r) * 64}) for r in reqs])
    return build_execution_plan(t)


def cfg(**kw):
    base = dict(l2_kv_pages=40, l3_kv_pages=200, l2_states=10, l3_states=40,
                require_pressure=False, prefetch_threshold_tokens=0)
    base.update(kw)
    return TierConfig(**base)


class Properties(unittest.TestCase):
    def test_plain_model_with_infinite_capacity_equals_base_ceiling(self):
        # With nothing ever evicted, a plain KV model must reproduce the base simulator's ceiling exactly.
        for seed in range(15):
            p = random_plan(seed)
            big = 10**7
            r = simulate_tiered(p, cfg(l2_kv_pages=big, l3_kv_pages=big, has_state=False, l2_states=0, l3_states=0))
            c = simulate_ceiling(p)
            self.assertEqual((r.hit_tokens, r.total_tokens), (c.hitTokens, c.totalTokens), f"seed {seed}")

    def test_hit_never_exceeds_kv_only_hit(self):
        for seed in range(25):
            p = random_plan(seed)
            r = simulate_tiered(p, cfg())
            self.assertLessEqual(r.hit_tokens, r.kv_hit_tokens)
            self.assertEqual(r.hit_tokens + r.wasted_kv_tokens, r.kv_hit_tokens)

    def test_hit_tokens_split_is_consistent(self):
        for seed in range(25):
            r = simulate_tiered(random_plan(seed), cfg())
            self.assertEqual(r.l2_tokens + r.l3_tokens, r.hit_tokens)
            self.assertLessEqual(r.hit_tokens, r.total_tokens)

    def test_more_state_capacity_never_hurts_much_with_large_kv(self):
        # Plain LRU is not strictly monotone (Belady-type anomalies are possible for non-stack
        # policies), so allow a small tolerance and require the TREND over several seeds.
        worse = 0
        for seed in range(25):
            p = random_plan(seed)
            small = simulate_tiered(p, cfg(l2_kv_pages=10**6, l3_kv_pages=10**6, l2_states=4, l3_states=4))
            large = simulate_tiered(p, cfg(l2_kv_pages=10**6, l3_kv_pages=10**6, l2_states=400, l3_states=400))
            if large.hit_rate + 0.02 < small.hit_rate:
                worse += 1
            self.assertGreaterEqual(large.hit_rate + 0.05, small.hit_rate)
        self.assertEqual(worse, 0)

    def test_state_model_never_beats_plain_model_on_same_capacities(self):
        for seed in range(25):
            p = random_plan(seed)
            kda = simulate_tiered(p, cfg())
            plain = simulate_tiered(p, cfg(has_state=False))
            self.assertLessEqual(kda.hit_tokens, plain.kv_hit_tokens)

    def test_deterministic(self):
        p = random_plan(3)
        a = simulate_tiered(p, cfg()).to_json()
        b = simulate_tiered(p, cfg()).to_json()
        self.assertEqual(a, b)

    def test_what_if_prefix_protection_does_not_lower_orphans(self):
        # leaf-first eviction must not produce MORE stranded pages than plain LRU.
        for seed in range(15):
            p = random_plan(seed)
            small = dict(l2_kv_pages=6, l3_kv_pages=25, l2_states=3, l3_states=12)
            plain = simulate_tiered(p, cfg(**small))
            prot = simulate_tiered(p, cfg(**small, l3_prefix_protection=True))
            self.assertLessEqual(prot.l3_orphan_kv_pages_end, plain.l3_orphan_kv_pages_end + 1)


if __name__ == "__main__":
    unittest.main()
