"""Hand-checkable scenarios for kvcache_sim.tiered.  Each expected number is derived on paper,
not copied from the code's output.

Page = 64 tokens.  A request of n pages has n*64 tokens.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from kvcache_sim.plan import build_execution_plan
from kvcache_sim.tiered import TierBytes, TierConfig, simulate_tiered
from kvcache_sim.trace import parse_trace_lines


def plan(reqs, warmup=0.0):
    t = parse_trace_lines([json.dumps({"block_size": 64, "hash_ids": r, "input_length": len(r) * 64}) for r in reqs])
    return build_execution_plan(t, warmup_fraction=warmup)


BIG = dict(l2_kv_pages=100, l3_kv_pages=100, l2_states=100, l3_states=100,
           require_pressure=False, prefetch_threshold_tokens=0,
           # These scenarios use a deliberately tiny host tier to force hits to come from 3FS; the host-staging
           # limit (tested separately below) would refuse exactly those fetches, so it is off by default here.
           host_prefetch_fraction=0.0)


def run(p, **over):
    return simulate_tiered(p, TierConfig(**{**BIG, **over}))


class TieredHandChecked(unittest.TestCase):
    def test_request_that_extends_previous_one_reuses_all_of_it(self):
        # req1 = 3 pages, req2 = same 3 pages + 1 new.  req1 ends -> state at page 3.
        # req2 can restore exactly 3 pages = 192 tokens.  total = 192 + 256 = 448.
        r = run(plan([[1, 2, 3], [1, 2, 3, 4]]))
        self.assertEqual((r.hit_tokens, r.total_tokens), (192, 448))

    def test_kv_without_state_is_useless_for_a_kda_model(self):
        # KV for 3 pages exists everywhere, but no KDA state can be stored (state pools are
        # 1 slot and get overwritten by the next checkpoint) -> only the most recent boundary survives.
        # Use a fork so the only surviving state is at the wrong depth.
        r = run(plan([[1, 2, 3, 4], [1, 2, 3, 9]]), l2_states=1, l3_states=1)
        self.assertEqual(r.kv_hit_tokens, 192)      # 3 pages of KV are present...
        self.assertEqual(r.hit_tokens, 0)           # ...but the single state sits at page 4
        self.assertEqual(r.wasted_kv_tokens, 192)

    def test_plain_kv_model_ignores_state_logic(self):
        r = run(plan([[1, 2, 3], [1, 2, 3, 4]]), has_state=False)
        self.assertEqual(r.hit_tokens, 192)

    def test_late_fork_has_no_state_at_the_shared_boundary(self):
        # req1 [1,2,3,4]: state only at page 4.  req2 [1,2,3,9] shares 3 pages -> no state at 3.
        r = run(plan([[1, 2, 3, 4], [1, 2, 3, 9]]))
        self.assertEqual(r.hit_tokens, 0)
        self.assertEqual(r.kv_hit_tokens, 192)

    def test_level3_interval_checkpoints_rescue_the_fork(self):
        r = run(plan([[1, 2, 3, 4], [1, 2, 3, 9]]),
                checkpoints_level=3, checkpoint_interval_tokens=64, max_states_per_path=-1)
        self.assertEqual(r.hit_tokens, 192)

    def test_second_fork_sibling_benefits_from_the_fork_checkpoint(self):
        # req2 shares 3 pages with req1 -> its fork checkpoint lands at page 3 when req2 finishes.
        # req3 [1,2,3,8] can then restore 3 pages (192).  req2 itself got 0.
        r = run(plan([[1, 2, 3, 4], [1, 2, 3, 9], [1, 2, 3, 8]]))
        self.assertEqual(r.hit_tokens, 192)

    def test_prefetch_threshold_blocks_small_l3_only_hits(self):
        # Host keeps only 1 page (the most recent), so the 3-page prefix has to come from 3FS.
        # 3 pages = 192 tokens < 256 -> SGLang does not prefetch -> nothing usable.
        p = plan([[1, 2, 3], [1, 2, 3, 4]])
        r = run(p, l2_kv_pages=1, l2_states=1, prefetch_threshold_tokens=256)
        self.assertEqual(r.hit_tokens, 0)
        self.assertGreater(r.prefetch_declined_tokens, 0)
        r = run(p, l2_kv_pages=1, l2_states=1, prefetch_threshold_tokens=64)
        self.assertEqual(r.hit_tokens, 192)
        # host keeps exactly one page (the most recent, page 3), so the split is per page:
        # pages 1,2 come from 3FS (128 tokens) and page 3 is a real host hit (64 tokens).
        self.assertEqual(r.l3_tokens, 128)
        self.assertEqual(r.l2_tokens, 64)

    def test_3fs_plain_lru_can_strand_a_chain(self):
        # 3FS holds 3 kv pages.  req1 writes A,B,C.  req2 [7] evicts A (oldest) -> B,C stranded:
        # the prefix walk stops at the first missing page, so req3 [A,B,C] finds nothing.
        p = plan([[1, 2, 3], [7], [1, 2, 3]])
        r = run(p, l2_kv_pages=1, l2_states=1, l3_kv_pages=3, l3_states=3)
        self.assertEqual(r.hit_tokens, 0)
        self.assertGreaterEqual(r.l3_kv_evictions, 1)

    def test_write_back_only_persists_what_leaves_the_host(self):
        # host holds 2 pages; req [1,2,3] pushes page 1 out -> only that page reaches 3FS.
        p = plan([[1, 2, 3]])
        r = run(p, l2_kv_pages=2, write_policy="write_back", has_state=False)
        self.assertEqual(r.l3_kv_writes, 1)
        r = run(p, l2_kv_pages=2, write_policy="write_through", has_state=False)
        self.assertEqual(r.l3_kv_writes, 3)

    def test_selective_needs_a_second_touch(self):
        r = run(plan([[1, 2], [3]]), write_policy="write_through_selective", has_state=False)
        self.assertEqual(r.l3_kv_writes, 0)         # every page touched once -> below threshold 2
        r = run(plan([[1, 2], [1, 2]]), write_policy="write_through_selective", has_state=False)
        self.assertEqual(r.l3_kv_writes, 2)

    def test_page_in_use_is_refreshed_so_it_survives_eviction(self):
        # The read-side recency refresh (Hf3fsMetadata.get_page_indices -> move_to_end) only changes
        # results under write_back: write_through / selective re-publish every page of a request, and
        # publishing an existing page already moves it to MRU.  A brute-force search over 4000 tiny
        # random traces found no difference for those two policies; this is a write_back counterexample.
        #
        # Host holds 1 page, 3FS holds 2.  Under write_back a page reaches 3FS only when host evicts it.
        # Hand trace (page, where it is found):
        #   r1 2 miss   r2 4 miss   r3 1 miss   r4 2 FOUND IN 3FS   r5 4 ?
        # After r3, 3FS = {2,4} in that order.  r4 reads 2 from 3FS:
        #   with refresh    -> 3FS order becomes 4,2.  host evicts 1 -> 3FS full -> LRU (4) is dropped.  r5 (4) misses.
        #   without refresh -> 3FS order stays 2,4.   host evicts 1 -> LRU (2) is dropped.            r5 (4) hits.
        # so refreshing gives 2 hits (128 tokens) here, not refreshing gives 3 (192).  Same hits as an
        # independent re-implementation; this is plain LRU behaviour, not a bug: LRU is not optimal.
        # The test pins the refresh semantics of the real metadata server (verified in diff_rankmetadata.py).
        p = plan([[2], [4], [1], [2], [4], [3], [2], [1], [4]])
        r = run(p, has_state=False, l2_kv_pages=1, l3_kv_pages=2, prefetch_threshold_tokens=0,
                write_policy="write_back")
        self.assertEqual(r.hit_tokens, 128)

    def test_selective_persists_a_state_on_the_second_touch_not_only_at_creation(self):
        # req1 and req2 are identical.  The state at page 2 is created when req1 ends (hit count 1 < 2),
        # so selective does NOT write it then.  req2 touches the node again (count 2) and the existing
        # host state must be backed up to 3FS at that point -> exactly one state write.
        p = plan([[1, 2], [1, 2]])
        r = run(p, write_policy="write_through_selective")
        self.assertEqual(r.l3_state_writes, 1)
        # write_through persists it at creation (count 1 >= 1) and nothing more
        r = run(p, write_policy="write_through")
        self.assertEqual(r.l3_state_writes, 1)

    def test_partial_last_page_never_carries_the_end_state(self):
        # Tokens: req1 has 3 pages where the LAST page is only 10 tokens (input 138 = 2*64 + 10).
        # The radix tree is page aligned, so that partial page can never be named by a later request.
        # The end-of-request state must therefore sit on page 2 (the last FULL page).
        # req2 extends req1 by whole pages: it must be able to restore 2 pages = 128 tokens.
        def plan_partial(reqs):
            rows = [{"block_size": 64, "hash_ids": r, "input_length": L} for r, L in reqs]
            t = parse_trace_lines([json.dumps(x) for x in rows])
            return build_execution_plan(t, warmup_fraction=0.0)
        p = plan_partial([([1, 2, 3], 2 * 64 + 10), ([1, 2, 4, 5], 4 * 64)])
        r = run(p)
        self.assertEqual(r.hit_tokens, 128)

    def test_request_shorter_than_one_page_stores_nothing(self):
        t = parse_trace_lines([json.dumps({"block_size": 64, "hash_ids": [1], "input_length": 20})] * 2)
        r = run(build_execution_plan(t, warmup_fraction=0.0))
        self.assertEqual((r.hit_tokens, r.states_created), (0, 0))

    def test_prefetch_larger_than_the_host_staging_limit_is_refused(self):
        # SGLang caps prefetch occupancy at 0.5 x host pool (cache_controller.py:789).
        # req1 has 6 pages; the host (2 pages) keeps only the LAST two it published, pages 5 and 6.
        # Those are not a prefix of req2, so the host serves nothing from the start and the whole
        # 6-page prefix is "3FS only".  (Hand trace; an earlier version of this comment said 4 pages: wrong.)
        p = plan([[1, 2, 3, 4, 5, 6], [1, 2, 3, 4, 5, 6, 7]])
        # Buffer mode: all-or-nothing, the whole 6-page bounce must fit.
        small = run(p, l2_kv_pages=2, l2_states=2, host_prefetch_fraction=0.5, host_prefetch_partial=False)
        self.assertEqual(small.hit_tokens, 0)
        self.assertEqual(small.prefetch_oversize_tokens, 6 * 64)
        # fraction 1.0 allows 2 pages: still far too small for 6
        self.assertEqual(run(p, l2_kv_pages=2, l2_states=2, host_prefetch_fraction=1.0,
                             host_prefetch_partial=False).hit_tokens, 0)
        # Non-buffer mode (default): stage what fits.  With a recurrent state the shorter prefix
        # also needs a state at that boundary; this trace only has one at the end, so use a plain
        # KV model to see the partial restore.
        partial = run(p, l2_kv_pages=2, l2_states=2, host_prefetch_fraction=0.5, has_state=False)
        self.assertEqual(partial.hit_tokens, 1 * 64)
        self.assertEqual(partial.prefetch_partial_tokens, 1 * 64)
        self.assertEqual(partial.prefetch_oversize_tokens, 5 * 64)
        # a host big enough to stage the span: fetched from 3FS, hit
        big = run(p, l2_kv_pages=10, l2_states=10, host_prefetch_fraction=0.5)
        self.assertEqual(big.hit_tokens, 6 * 64)
        self.assertEqual(big.prefetch_oversize_tokens, 0)
        # switching the rule off restores the old behaviour exactly
        off = run(p, l2_kv_pages=2, l2_states=2, host_prefetch_fraction=0.0)
        self.assertEqual(off.hit_tokens, 6 * 64)

    def test_host_staging_limit_never_refuses_what_host_already_holds(self):
        # Only the 3FS-only span counts.  A request fully inside the host is never refused, whatever the fraction.
        p = plan([[1, 2], [1, 2, 3]])
        r = run(p, l2_kv_pages=10, l2_states=10, host_prefetch_fraction=0.01)
        self.assertEqual(r.hit_tokens, 2 * 64)
        self.assertEqual(r.prefetch_oversize_tokens, 0)

    def test_no_pressure_window_is_reported(self):
        r = run(plan([[1, 2], [1, 2]], warmup=0.5), require_pressure=True)
        self.assertEqual(r.measured_mode, "underfilled_at_window")

    def test_l3_without_host_tier_is_rejected(self):
        with self.assertRaises(ValueError):
            run(plan([[1, 2]]), l2_kv_pages=0)


class TieredEvictionPolicies(unittest.TestCase):
    """Paper-traced expectations for the per-tier eviction policies.  All scenarios are
    plain-KV (has_state=False), no 3FS, host = 2 pages, warmup 0, so the hit count is a
    pure function of the host eviction policy.

    Trace (page = 64 tokens, requests share root page 1):
        r0 [1,2]  r1 [1,3]  r2 [1,2]  r3 [1,4]  r4 [1,2]      total = 640 tokens
    """

    def run_host2(self, policy: str):
        return run(
            plan([[1, 2], [1, 3], [1, 2], [1, 4], [1, 2]], warmup=0.0),
            l2_kv_pages=2, l3_kv_pages=0, l2_states=0, l3_states=0, has_state=False,
            require_pressure=False, prefetch_threshold_tokens=0, host_prefetch_fraction=0.0,
            l2_eviction=policy,
        )

    def test_lru_keeps_the_recently_used_sibling(self):
        # r1 evicts page 2 (LRU), r2 misses it, r3 evicts 3, r4 misses 2 again:
        # hits = r1..r4 root page only = 4 x 64.
        self.assertEqual(self.run_host2("lru").hit_tokens, 256)

    def test_fifo_evicts_the_root_because_reinsertion_does_not_refresh_position(self):
        # r1 inserts 3, FIFO evicts page 1 (inserted first).  r2 then misses at page 1
        # (prefix lookup stops) and re-publishes 1,3, evicting 2; r4 misses page 1 again:
        # hits = r1 + r3 root page = 2 x 64.
        self.assertEqual(self.run_host2("fifo").hit_tokens, 128)

    def test_optimal_matches_belady_on_this_trace(self):
        # Paper trace: at r1 both resident pages are next used at r2 (tie -> older version
        # evicted).  r2 evicts 3 (never reused), r3 evicts 2 (tie with the root, both next
        # used at r4).  r4 then misses page 2; every request still hits the root page:
        # hits = r1..r4 root page = 4 x 64.
        self.assertEqual(self.run_host2("optimal").hit_tokens, 256)

    def test_unknown_policy_is_rejected(self):
        with self.assertRaises(ValueError):
            run(plan([[1, 2]]), l2_kv_pages=2, l3_kv_pages=0, l2_eviction="arc")


class TieredGpuTier(unittest.TestCase):
    """L1 (GPU) tier, hand-traced.  Page = 64 tokens; requests below use a KDA model with
    level-2 checkpoints (request end + divergence point)."""

    def test_repeat_is_served_from_gpu_without_any_transfer(self):
        # req1 [1,2] leaves pages 1,2 and a state at page 2 on the GPU; req2 repeats it.
        r = run(plan([[1, 2], [1, 2]]), l1_kv_pages=8, l1_states=8,
                l2_kv_pages=0, l3_kv_pages=0, l2_states=0, l3_states=0)
        self.assertEqual(r.hit_tokens, 128)
        self.assertEqual(r.l1_hit_tokens, 128)
        self.assertEqual(r.l2_tokens, 0)

    def test_gpu_eviction_falls_back_to_host_and_counts_as_host(self):
        # GPU holds 2 pages: req2 [3,4] evicts req1's pages (LRU).  req3 [1,2] must be
        # served from host -> same hit rate, but l1_hit_tokens = 0 and l2_tokens = 128.
        r = run(plan([[1, 2], [3, 4], [1, 2]]), l1_kv_pages=2, l1_states=8)
        self.assertEqual(r.hit_tokens, 128)
        self.assertEqual(r.l1_hit_tokens, 0)
        self.assertEqual(r.l2_tokens, 128)

    def test_hit_rate_is_gpu_independent_but_l1_changes_the_split(self):
        # With unlimited GPU the same trace serves everything from L1.
        a = run(plan([[1, 2], [3, 4], [1, 2]]), l1_kv_pages=100, l1_states=100)
        b = run(plan([[1, 2], [3, 4], [1, 2]]))
        self.assertEqual(a.hit_tokens, b.hit_tokens)
        self.assertEqual(a.l1_hit_tokens, a.hit_tokens)

    def test_host_pages_after_a_3fs_only_page_are_still_counted_as_host(self):
        # Regression: the tier split used to stop counting host hits at the first 3FS-only page,
        # so one hole in host memory reported host = 0% and 3FS = the whole tail.
        # req1 [1,2,3,4] fills host with all four pages.  Shrink host to 2 pages so req2 [1,2,3,4]
        # keeps 1,2 in host and only finds 3,4 in 3FS.  With require_pressure off and a 3FS pool of
        # 100 pages, all four pages are on 3FS, pages 1,2 are on host, nothing on GPU.
        r = run(plan([[1, 2, 3, 4], [1, 2, 3, 4]]), l1_kv_pages=0,
                l2_kv_pages=2, l3_kv_pages=100)
        self.assertEqual(r.hit_tokens, 256)          # all 4 pages restore
        self.assertEqual(r.l1_hit_tokens, 0)
        self.assertEqual(r.l2_tokens, 128)           # pages 1,2 really were in host
        self.assertEqual(r.l3_tokens, 128)           # pages 3,4 were 3FS-only

    def test_kda_model_with_gpu_requires_a_gpu_state_pool(self):
        with self.assertRaises(ValueError):
            run(plan([[1, 2]]), l1_kv_pages=8, l1_states=0)

    def test_swa_window_replay_is_counted_on_top_of_hits(self):
        # SWA window KV is not cacheable: even a full hit recomputes the last <=W tokens
        # (SGLang encoder_swa_replay.py).  req2 repeats req1 (128 restorable tokens);
        # with W=64, 64 of those tokens are replayed -> saved = 128 - 64.
        r = run(plan([[1, 2], [1, 2]]), swa_window_tokens=64)
        self.assertEqual(r.hit_tokens, 128)
        self.assertEqual(r.swa_replay_tokens, 64)
        self.assertEqual(r.saved_tokens, 64)
        self.assertAlmostEqual(r.saved_rate, r.hit_rate / 2)
        # without a window nothing changes
        r0 = run(plan([[1, 2], [1, 2]]))
        self.assertEqual(r0.swa_replay_tokens, 0)
        self.assertEqual(r0.saved_tokens, r0.hit_tokens)

    def test_wave_members_cannot_see_each_others_fresh_writes(self):
        # Three identical requests.  C=1 (sequential): req1 and req2 each restore req0's
        # 2 pages -> 256 hit tokens.  C=3 (one wave): all three look up the EMPTY cache
        # -> zero hits, even though after the wave everything is cached.
        p = plan([[1, 2], [1, 2], [1, 2]], warmup=0.0)
        self.assertEqual(run(p, concurrent_requests=1).hit_tokens, 2 * 128)
        self.assertEqual(run(p, concurrent_requests=3).hit_tokens, 0)

    def test_the_next_wave_sees_the_previous_one(self):
        # 5 identical requests, C=2: waves (0,1) (2,3) (4).  Both members of wave 0 miss;
        # wave 1 and req 4 hit -> 3 requests x 128 tokens.
        p = plan([[1, 2]] * 5, warmup=0.0)
        self.assertEqual(run(p, concurrent_requests=2).hit_tokens, 3 * 128)
        self.assertEqual(run(p, concurrent_requests=1).hit_tokens, 4 * 128)

    def test_concurrency_of_zero_is_rejected(self):
        with self.assertRaises(ValueError):
            run(plan([[1, 2]]), concurrent_requests=0)

    def test_lpm_admission_beats_fcfs_under_eviction_pressure(self):
        # Paper trace: plain KV, host pool = 2 pages, LRU, C=2, lookahead=2 (window 4).
        # wave1 (all policies, cache empty, depths tie -> arrival order): r0=[1,2] puts 1,2;
        #   r1=[9,10] adds 9 (evicts 1), 10 (evicts 2)  -> cache [9,10].
        # wave2 FCFS admits (r2=[1,2,3], r3=[8,7]): both see [9,10] at wave start -> both miss;
        #   their publishes evict 9 and 10 -> wave3's child r4=[9,10,4] finds nothing.  Total 0.
        # wave2 LPM sorts the window (r2,r3,r4,r5) by cached-prefix depth: r4 has depth 2
        #   ([9,10] present) -> admitted with r2; r4 hits 2 pages = 128 tokens BEFORE the colds
        #   flush [9,10] away.  Cache-aware admission is never worse here.
        p = plan([[1, 2], [9, 10], [1, 2, 3], [8, 7], [9, 10, 4], [6, 5]], warmup=0.0)
        kw = dict(l2_kv_pages=2, l3_kv_pages=0, has_state=False, concurrent_requests=2,
                  prefetch_threshold_tokens=0, host_prefetch_fraction=0.0)
        self.assertEqual(run(p, **kw).hit_tokens, 0)
        self.assertEqual(run(p, schedule_policy="lpm", schedule_lookahead=2, **kw).hit_tokens, 128)

    def test_schedule_policy_is_validated(self):
        with self.assertRaises(ValueError):
            run(plan([[1, 2]]), schedule_policy="sjf")

    def test_tier_bytes_to_config_preserves_the_base_knobs(self):
        # to_config rebuilds the config from bytes; every behavioural knob on the base must
        # survive (a missing line here once silently reset concurrency and the L1 policy).
        base = TierConfig(l2_kv_pages=1, l3_kv_pages=1, l1_eviction="fifo", l2_eviction="optimal",
                          l3_prefix_protection=True, swa_window_tokens=64, concurrent_requests=7,
                          prefetch_threshold_tokens=512, host_prefetch_fraction=0.25)
        tb = TierBytes(page_bytes=100, state_bytes=1000, l2_kv_bytes=10**6, l2_state_bytes=10**6,
                       l3_file_bytes=10**6)
        cfg = tb.to_config(base)
        self.assertEqual(cfg.concurrent_requests, 7)
        self.assertEqual(cfg.l1_eviction, "fifo")
        self.assertEqual(cfg.l2_eviction, "optimal")
        self.assertTrue(cfg.l3_prefix_protection)
        self.assertEqual(cfg.swa_window_tokens, 64)
        self.assertEqual(cfg.prefetch_threshold_tokens, 512)
        self.assertEqual(cfg.host_prefetch_fraction, 0.25)

    def test_gpu_budget_splits_like_sglang(self):
        # kv_cache_configurator.py: budget = gpu * mem_fraction; state pool = budget*ratio/(1+ratio);
        # KV pages = the rest.  100 GiB x 0.8 = 80 -> 40 GiB states + 40 GiB KV.
        GIB = 1024 ** 3
        tb = TierBytes(page_bytes=1000, state_bytes=1_000_000,
                       l2_kv_bytes=0, l2_state_bytes=0, l3_file_bytes=0,
                       l1_budget_bytes=100 * GIB, l1_mem_fraction=0.8, l1_mamba_ratio=1.0)
        cfg = tb.to_config(TierConfig(l2_kv_pages=0, l3_kv_pages=0, has_state=True))
        self.assertEqual(cfg.l1_states, (40 * GIB) // 1_000_000)
        self.assertEqual(cfg.l1_kv_pages, (40 * GIB) // 1000)


if __name__ == "__main__":
    unittest.main()
class TimeAxis(unittest.TestCase):
    """Arrival timestamps -> hit rate per time bucket."""

    @staticmethod
    def traced(rows):
        lines = [json.dumps({"block_size": 64, "hash_ids": r["ids"], "input_length": len(r["ids"]) * 64,
                             "timestamp": r["ts"]}) for r in rows]
        return build_execution_plan(parse_trace_lines(lines), warmup_fraction=0.0)

    def test_timestamps_are_milliseconds_relative_to_the_earliest_arrival(self):
        lines = [
            json.dumps({"block_size": 64, "hash_ids": [1, 2], "input_length": 128, "timestamp": 5000}),
            json.dumps({"block_size": 64, "hash_ids": [3, 4], "input_length": 128, "timestamp": 1000}),
            json.dumps({"block_size": 64, "hash_ids": [5, 6], "input_length": 128, "timestamp": 9000}),
        ]
        trace = parse_trace_lines(lines)
        self.assertEqual(trace.timestamps, [0.0, 4.0, 8.0])
        self.assertEqual(build_execution_plan(trace).timestamps, [0.0, 4.0, 8.0])

    def test_seconds_unit_and_missing_timestamps(self):
        line = json.dumps({"block_size": 64, "hash_ids": [1], "input_length": 64, "timestamp": 120})
        self.assertEqual(parse_trace_lines([line], timestamp_unit="s").timestamps, [0.0])
        no_stamp = json.dumps({"block_size": 64, "hash_ids": [1], "input_length": 64})
        self.assertEqual(parse_trace_lines([no_stamp]).timestamps, [0.0])

    def test_buckets_split_the_run_by_arrival_time(self):
        from kvcache_sim.tiered_cli import _time_buckets

        p = self.traced([
            {"ids": [1, 2, 3], "ts": 0},
            {"ids": [1, 2, 3], "ts": 100_000},      # second 100: the first request's pages are now hits
            {"ids": [1, 2, 3], "ts": 200_000},
            {"ids": [1, 2, 3], "ts": 300_000},
        ])
        rows: list = []
        simulate_tiered(p, TierConfig(**{**BIG, "l2_kv_pages": 10, "l3_kv_pages": 10}), timeline=rows)
        buckets = _time_buckets(rows, p, page_bytes=1.0, state_bytes=0.0, bucket_s=100.0)

        self.assertEqual([b["startS"] for b in buckets], [0.0, 100.0, 200.0, 300.0])
        self.assertEqual([b["requests"] for b in buckets], [1, 1, 1, 1])
        self.assertEqual(buckets[0]["hitRate"], 0.0)          # nothing cached yet
        self.assertEqual(buckets[1]["hitRate"], 1.0)           # all 3 pages restored from the host
        self.assertEqual([round(b["cumHitRate"], 3) for b in buckets], [0.0, 0.5, 0.667, 0.75])

    def test_buckets_ignore_warmup_and_off_setting(self):
        from kvcache_sim.tiered_cli import _time_buckets

        p = self.traced([{"ids": [1, 2], "ts": 0}, {"ids": [1, 2], "ts": 60_000}])
        p.warmup_requests = 1
        rows: list = []
        simulate_tiered(p, TierConfig(**{**BIG, "l2_kv_pages": 10, "l3_kv_pages": 10}), timeline=rows)
        buckets = _time_buckets(rows, p, 1.0, 0.0, 60.0)
        self.assertEqual([b["requests"] for b in buckets], [1])       # the warmup request is not reported
        self.assertEqual(_time_buckets(rows, p, 1.0, 0.0, 0.0), [])
