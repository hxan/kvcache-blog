"""Multi-tier (L2 host + L3 3FS) hit-rate replay for hybrid recurrent-state + MLA models such as Kimi K3
(and any formula carrying a fixed-size per-sequence state: KDA, GDN, or Mamba/SSM).

This module is separate from policies.py on purpose: the original single-tier
FIFO/LRU/optimal simulation is untouched.  What it adds, each item traced to
SGLang HiCache source (see HICACHE_NOTES at the bottom for line references):

  * THREE tiers: L1 = GPU (optional; one memory budget split like SGLang's joint
    solve, kv_cache_configurator.py), L2 = host memory (private), L3 = 3FS.
  * 3FS keeps TWO independent page pools:
        - "kv"    pool: one entry per 64-token MLA page, bytes = page_bytes
        - "mamba" pool: one entry per recurrent-state checkpoint, bytes = state_bytes (~428 MiB for K3)
    Each pool runs its tier's eviction policy (l2_eviction / l3_eviction): lru is the
    faithful one (OrderedDict recency, no prefix protection); fifo and optimal
    (Belady next-use, from the plan) are what-if knobs.
  * A prefix is only restorable at a position where BOTH exist:
        KV pages 0..p-1 all present (ALL_PAGES, stops at first miss)
        AND a recurrent state keyed at the last page of the prefix (TRAILING_PAGES)
  * Where KDA checkpoints are created (hybrid_cache_checkpoints_level):
        level 2: where this request diverges from an earlier one, and at the end
                 of every request.  Per-path soft cap.
        level 3: additionally every `checkpoint_interval` tokens.
  * Concurrency (optional): up to C requests in flight as a wave; wave members look up
    against the wave-START cache state (no intra-wave visibility), writes land at wave end.
    schedule_policy fcfs = the next C arrivals; lpm = SGLang's cache-aware admission, each
    wave picks the C of the next C+lookahead waiting requests with the deepest cached prefix.
  * Write policy: write_through (threshold 1), write_through_selective (2),
    write_back (only when evicted from L2).
  * Prefetch rule: if the L3-only part of the match is shorter than
    prefetch_threshold tokens, nothing is fetched from L3.

What it does NOT model: time (bandwidth, latency, prefetch timeouts), concurrency,
multi-rank sync.  It is a hit-rate replay, like the rest of the package.  Everything
a real system would do differently is a parameter or listed in `TierResult.notes`.
"""
from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import heapq
import math

from .plan import ExecutionPlan


# --------------------------------------------------------------------- config
@dataclass
class TierConfig:
    # ---- capacities, in PAGES (kv) or STATES (mamba) -------------------------
    l2_kv_pages: int                 # host KV pool capacity
    l3_kv_pages: int                 # 3FS kv-file capacity  (file_size // page_bytes)
    l2_states: int = 0               # host mamba pool capacity (0 -> no recurrent state in L2)
    l3_states: int = 0               # 3FS mamba-file capacity (file_size // state_bytes)

    # ---- what the model needs -------------------------------------------------
    has_state: bool = True           # False -> plain KV model (ignore all recurrent-state logic)
    page_tokens: int = 64            # tokens per page (== block_size of the trace)

    # ---- HiCache behaviour ------------------------------------------------------
    write_policy: str = "write_through"       # write_through | write_through_selective | write_back
    checkpoints_level: int = 2                # 2 (default) or 3
    checkpoint_interval_tokens: int = 256     # level 3: extra checkpoint every N tokens (mamba_track_interval)
    max_states_per_path: int = 1              # soft cap, level 2 default; -1 = unlimited
    prefetch_threshold_tokens: int = 256      # below this L3-only span, SGLang does not prefetch
    # SGLang refuses a storage prefetch when the staged pages would not fit in host memory: occupancy is capped at
    # half of the host pool (cache_controller.py:789 prefetch_capacity_limit = 0.5 * mem_pool_host.logical_size).
    # The cap counts pages being fetched for ALL in-flight requests; we replay requests one at a time, so only
    # the single-request limit is modelled: a 3FS-only span longer than host_prefetch_fraction * host pages is
    # declined.  Set to 0 to switch this off (old behaviour).
    host_prefetch_fraction: float = 0.5
    # Non-buffer SGLang allocates what fits and serves a shorter prefix
    # (`allocate_storage_hit(..., allow_partial=True)`) instead of dropping the whole fetch.
    # True (default) = partial prefetch; False = buffer-mode all-or-nothing decline.
    host_prefetch_partial: bool = True
    l3_prefix_protection: bool = False        # False = real 3FS (plain LRU); True = what-if
    require_pressure: bool = True             # same rule as the base simulator: omit points where no tier filled before the window
    # Eviction policy per tier; applies to both pools of the tier (KV pages and recurrent states).
    # lru = faithful (3FS Hf3fsMetadata), fifo / optimal = what-if knobs.
    l2_eviction: str = "lru"
    l3_eviction: str = "lru"
    # ---- GPU tier (L1) -----------------------------------------------------------
    # SGLang sizes these jointly from ONE memory budget (kv_cache_configurator.py: total GPU mem
    # minus weights/activations, then state pool = budget * mamba_ratio/(1+ratio), rest = KV tokens).
    # Use TierBytes(l1_budget_bytes=...) to get that split; set the page counts directly only in tests.
    # 0 = GPU not modelled (the original behaviour: restore serves straight from host/3FS).
    l1_kv_pages: int = 0
    l1_states: int = 0
    l1_eviction: str = "lru"
    # ---- SWA window (e.g. DeepSeek V4.1) ------------------------------------------------
    # Sliding-window KV is NOT prefix-cacheable: on a cache hit SGLang recomputes the last
    # <=window tokens (encoder_swa_replay.py: replay_len = min(prefix_len, window)).  These
    # tokens are counted in swa_replay_tokens on top of the normal hit counts.  0 = no SWA.
    swa_window_tokens: int = 0
    # ---- concurrency (wave model) ---------------------------------------------------------
    # Requests do not arrive one at a time: up to `concurrent_requests` requests are in flight
    # together.  Within one wave, every request looks up the cache as it was at the wave start —
    # in-flight requests cannot see each other's freshly written pages (SGLang matches the prefix
    # once at schedule time).  All of a wave's writes land at wave end, in request order.
    # 1 = the original sequential replay.
    concurrent_requests: int = 1
    # ---- admission policy inside the wave model (SGLang --schedule-policy) -----------------
    # "fcfs": a wave is simply the next C arrivals (default, what the wave model originally did).
    # "lpm" : each wave PICKS its C members from the next C+lookahead waiting requests, favouring
    #         the deepest prefix already in cache (sglang schedule_policy.py CacheAwarePolicy.LPM).
    #         Cache-aware admission rescues hits under concurrency; ties keep arrival order.
    # Only selection changes - the two-phase wave visibility rule is identical for both.
    schedule_policy: str = "fcfs"
    schedule_lookahead: int = 0        # extra waiting requests the scheduler may look past

    def thresholds(self) -> int:
        if self.write_policy == "write_through":
            return 1
        if self.write_policy == "write_through_selective":
            return 2
        return 10**9                          # write_back: never by hit count


    def validate(self) -> None:
        if self.write_policy not in {"write_through", "write_through_selective", "write_back"}:
            raise ValueError(f"unknown write_policy {self.write_policy!r}")
        for attr in ("l2_eviction", "l3_eviction", "l1_eviction"):
            if getattr(self, attr) not in {"lru", "fifo", "optimal"}:
                raise ValueError(f"unknown {attr} {getattr(self, attr)!r}")
        if self.l1_kv_pages > 0 and self.has_state and self.l1_states <= 0:
            raise ValueError("a model with a recurrent state needs a GPU state pool (l1_states > 0): "
                             "SGLang always co-locates the mamba state pool on device")
        if self.concurrent_requests < 1:
            raise ValueError("concurrent_requests must be >= 1")
        if self.schedule_policy not in {"fcfs", "lpm"}:
            raise ValueError(f"unknown schedule_policy {self.schedule_policy!r} (fcfs | lpm)")
        if self.schedule_lookahead < 0:
            raise ValueError("schedule_lookahead must be >= 0")
        if self.checkpoints_level not in (2, 3):
            raise ValueError("checkpoints_level must be 2 or 3")
        if self.l2_kv_pages < 0 or self.l3_kv_pages < 0:
            raise ValueError("capacities must be >= 0")
        if self.l3_kv_pages > 0 and self.l2_kv_pages <= 0:
            # HiCache always stages through host memory: GPU -> host (D2H) -> storage.
            raise ValueError(
                "an L3 (3FS) tier needs a non-empty host tier: SGLang writes GPU->host first and only "
                "then host->storage, and prefetches storage->host before host->GPU."
            )
        if self.has_state and self.l3_kv_pages > 0 and self.l2_states <= 0:
            raise ValueError("a model with a recurrent state needs a host state pool (l2_states > 0) to stage states for 3FS")


@dataclass
class TierResult:
    # token counts inside the measurement window
    total_tokens: int = 0
    kv_hit_tokens: int = 0            # longest KV prefix present anywhere (what the OLD simulator would report)
    hit_tokens: int = 0               # tokens actually reusable (KV prefix AND a state at that boundary)
    l1_hit_tokens: int = 0            # of hit_tokens: already on the GPU tier -> no host/3FS transfer
    l2_tokens: int = 0                # of hit_tokens: transferred from host memory
    l3_tokens: int = 0                # of hit_tokens: had to come from 3FS
    wasted_kv_tokens: int = 0         # KV present but no matching state -> recompute anyway
    prefetch_declined_tokens: int = 0 # L3-only span below the prefetch threshold -> ignored
    prefetch_oversize_tokens: int = 0 # L3-only span too big to stage in host memory -> ignored
    prefetch_partial_tokens: int = 0  # L3-only span that did fit in the staging budget (partial prefetch)
    prefetch_partial_tokens: int = 0  # L3-only span that did fit in the staging budget (partial prefetch)
    swa_replay_tokens: int = 0        # hit tokens that still get recomputed for the SWA window
    measured_requests: int = 0
    l3_restore_requests: int = 0      # requests that had to fetch something from 3FS
    l3_assisted_tokens: int = 0       # reusable tokens of requests that needed ANY 3FS read (KV page or recurrent state)
    l3_pages_fetched: int = 0         # KV pages read from 3FS (each = page_bytes)
    l3_states_fetched: int = 0        # recurrent states read from 3FS (each = state_bytes, ~hundreds of MiB for K3)
    # bookkeeping
    states_created: int = 0
    l3_kv_writes: int = 0
    l3_state_writes: int = 0
    l3_kv_evictions: int = 0
    l3_state_evictions: int = 0
    l3_orphan_kv_pages_end: int = 0   # kv pages in 3FS whose parent page is gone (unreachable)
    l1_evictions: int = 0             # GPU pages evicted during the replay
    measured_mode: str = "fixed_window"
    notes: list[str] = field(default_factory=list)

    @property
    def hit_rate(self) -> float:
        return self.hit_tokens / self.total_tokens if self.total_tokens else 0.0

    @property
    def kv_only_hit_rate(self) -> float:
        return self.kv_hit_tokens / self.total_tokens if self.total_tokens else 0.0

    @property
    def saved_tokens(self) -> int:
        """tokens whose compute is actually skipped: hits minus the SWA replay tail."""
        return max(0, self.hit_tokens - self.swa_replay_tokens)

    @property
    def saved_rate(self) -> float:
        return self.saved_tokens / self.total_tokens if self.total_tokens else 0.0

    def to_json(self) -> dict:
        d = {k: getattr(self, k) for k in self.__dataclass_fields__ if k != "notes"}
        d["hitRate"] = self.hit_rate
        d["kvOnlyHitRate"] = self.kv_only_hit_rate
        d["savedTokens"] = self.saved_tokens
        d["savedRate"] = self.saved_rate
        d["notes"] = list(self.notes)
        return d


# ---------------------------------------------------------------- pool helpers
NEVER_USE = 10**15


class _Pool:
    """One capacity-bounded pool with a configurable eviction policy:

    lru     — touch refreshes recency, oldest recency evicted first (default; matches
              Hf3fsMetadata get_page_indices / reserve_and_allocate move_to_end on a hit)
    fifo    — insertion order decides, touches change nothing
    optimal — evict the entry whose next use is farthest away.  `next_use` is the next
              request index that touches the key, taken from the execution plan
              (plan.next_request_for_event); it must be passed to put/touch.  This is a
              what-if upper bound, not something a real system can run.
    """

    __slots__ = ("cap", "policy", "d", "evictions", "_heap", "_ver")

    def __init__(self, cap: int, policy: str = "lru") -> None:
        self.cap = max(0, int(cap))
        if policy not in ("lru", "fifo", "optimal"):
            raise ValueError(f"unknown eviction policy {policy!r}")
        self.policy = policy
        self.d: OrderedDict[int, None] = OrderedDict()
        self.evictions = 0
        self._heap: list[tuple[int, int, int]] = []      # optimal only: (-next_use, version, key); max-heap via negation
        self._ver: dict[int, int] = {}

    def __contains__(self, k) -> bool:
        return k in self.d

    def __len__(self) -> int:
        return len(self.d)

    def touch(self, k, next_use: int | None = None) -> None:
        if k not in self.d:
            return
        if self.policy == "lru":
            self.d.move_to_end(k)
        elif self.policy == "optimal" and next_use is not None:
            self._ver[k] = self._ver.get(k, 0) + 1
            heapq.heappush(self._heap, (-next_use, self._ver[k], k))

    def _victim_fifo(self, protect) -> int | None:
        if protect is None:
            return self.d.popitem(last=False)[0]
        for cand in self.d:
            if not protect(cand):
                del self.d[cand]
                return cand
        return None            # nothing evictable -> drop the new item

    def _victim_optimal(self, protect) -> int | None:
        skipped: list[tuple[int, int, int]] = []
        victim = None
        while self._heap:
            neg_use, ver, k = heapq.heappop(self._heap)
            if k not in self.d or self._ver.get(k) != ver:
                continue                       # stale heap entry
            if protect is not None and protect(k):
                skipped.append((neg_use, ver, k))
                continue
            victim = k                         # smallest -next_use = farthest next use (Belady)
            break
        for item in skipped:
            heapq.heappush(self._heap, item)
        if victim is not None:
            del self.d[victim]
            return victim
        return self._victim_fifo(protect)      # heap exhausted (entries never pushed)

    def put(self, k, next_use: int | None = None, protect=None) -> int | None:
        """Insert k; return an evicted key or None.  `protect(key)->bool` lets the
        what-if mode skip victims (never used for the faithful 3FS model)."""
        if self.cap <= 0:
            return None
        if k in self.d:
            self.touch(k, next_use)
            return None
        victim = None
        if len(self.d) >= self.cap:
            victim = self._victim_optimal(protect) if self.policy == "optimal" else self._victim_fifo(protect)
            if victim is None:
                return None
            self.evictions += 1
        self.d[k] = None
        if self.policy == "optimal":
            self.touch(k, NEVER_USE if next_use is None else next_use)
        return victim

    def pop(self, k) -> None:
        self.d.pop(k, None)


# ------------------------------------------------------------ checkpoint rules
def _checkpoint_positions(
    plan: ExecutionPlan,
    r: int,
    cfg: TierConfig,
    seen_before: set[int],
) -> list[int]:
    """Block indices (0-based, within request r) that get a recurrent-state checkpoint after
    request r finishes.  Index i means 'state after block i', i.e. a restore
    boundary of (i+1) pages.

    level 2 : the request end, plus the deepest block that this request SHARED
              with an earlier request (the divergence point) if it is not the end.
    level 3 : additionally every checkpoint_interval tokens.
    max_states_per_path then drops the SHALLOWEST ones beyond the cap
    (mamba.py `_evict_excess_path_states` keeps the tail, evicts shallow first).
    """
    s, e = plan.request_starts[r], plan.request_starts[r + 1]
    n = e - s
    if n == 0:
        return []
    # The radix tree is page aligned (unified_tree_core: key.page_aligned(page_size)), so a trailing PARTIAL
    # page never enters the tree and can never be named by a later request's key.  The end-of-request state
    # therefore sits on the last FULL page.  (Measured on the public Mooncake traces: 99.9% of requests end in a
    # partial block and that block is reused as an inner block 0 times.)
    full = n - 1 if plan.tokens[e - 1] >= cfg.page_tokens else n - 2
    if full < 0:
        return []                                   # request shorter than one page: nothing can be cached
    pos = {full}                                    # request end (last full page)
    shared = -1
    for k in range(n):                              # deepest block seen in an earlier request
        if plan.node_for_event[s + k] in seen_before:
            shared = k
        else:
            break
    if 0 <= shared < full:
        pos.add(shared)                             # divergence point
    if cfg.checkpoints_level >= 3:
        step = max(1, cfg.checkpoint_interval_tokens // max(1, cfg.page_tokens))
        pos.update(p for p in range(step - 1, n, step) if p <= full)
    out = sorted(pos)
    # max_states_per_path is a SOFT cap (docs: "Tail, fork, locked ... states can be preserved";
    # mamba.py _evict_excess_path_states skips the tail and any node with != 1 children).
    # So the tail and the fork point always survive; only extra interval checkpoints are pruned,
    # shallowest first.
    cap = cfg.max_states_per_path
    if cap >= 0:
        keep_always = {full}
        if 0 <= shared < full:
            keep_always.add(shared)
        extras = [p for p in out if p not in keep_always]
        allowed = max(0, cap - len(keep_always))
        extras = extras[len(extras) - allowed:] if allowed else []
        out = sorted(keep_always | set(extras))
    return out


# --------------------------------------------------------------------- replay
def simulate_tiered(plan: ExecutionPlan, cfg: TierConfig, timeline: list | None = None) -> TierResult:
    """Replay `plan` through host + 3FS.  If `timeline` is a list, one dict per request is appended
    (used only for visualisation; leaving it None changes nothing about the result)."""
    cfg.validate()
    res = TierResult()
    n_nodes = len(plan.parent)

    l2_kv = _Pool(cfg.l2_kv_pages, cfg.l2_eviction)
    l3_kv = _Pool(cfg.l3_kv_pages, cfg.l3_eviction)
    l2_st = _Pool(cfg.l2_states, cfg.l2_eviction)
    l3_st = _Pool(cfg.l3_states, cfg.l3_eviction)
    has_l1 = cfg.l1_kv_pages > 0
    l1_kv = _Pool(cfg.l1_kv_pages, cfg.l1_eviction) if has_l1 else None
    l1_st = _Pool(cfg.l1_states, cfg.l1_eviction) if (has_l1 and cfg.has_state) else None
    hit_count = [0] * n_nodes                       # write_through threshold counter
    seen_nodes: set[int] = set()                    # nodes that appeared in any earlier request
    nu = plan.next_request_for_event                # per-event next-use request index (static, from the plan)
    key_of = [NEVER_USE] * n_nodes                  # last known next-use per node (optimal only)
    thr = cfg.thresholds()
    full_before = False
    page = cfg.page_tokens

    # what-if: protect an L3 kv page if any child page is still in L3
    child_in_l3 = [0] * n_nodes
    def l3kv_protect(node: int) -> bool:
        return child_in_l3[node] > 0

    def l3_kv_put(node: int, next_use: int | None = None) -> None:
        if next_use is not None:
            key_of[node] = next_use
        use = key_of[node]
        if node in l3_kv:
            l3_kv.touch(node, use)
            return
        v = l3_kv.put(node, use, protect=l3kv_protect if cfg.l3_prefix_protection else None)
        if node in l3_kv:
            res.l3_kv_writes += 1
            child_in_l3[plan.parent[node]] += 1
        if v is not None:
            res.l3_kv_evictions += 1
            child_in_l3[plan.parent[v]] -= 1

    def l3_st_put(node: int, next_use: int | None = None) -> None:
        if next_use is not None:
            key_of[node] = next_use
        use = key_of[node]
        if node in l3_st:
            l3_st.touch(node, use)
            return
        v = l3_st.put(node, use)
        if node in l3_st:
            res.l3_state_writes += 1
        if v is not None:
            res.l3_state_evictions += 1

    def l2_kv_put(node: int, next_use: int | None = None) -> None:
        if next_use is not None:
            key_of[node] = next_use
        v = l2_kv.put(node, key_of[node])
        if v is not None and cfg.write_policy == "write_back":
            l3_kv_put(v)                            # write-back: persist on eviction from L2 (last known key)

    def l2_st_put(node: int, next_use: int | None = None) -> None:
        if next_use is not None:
            key_of[node] = next_use
        v = l2_st.put(node, key_of[node])
        if v is not None and cfg.write_policy == "write_back" and cfg.has_state:
            l3_st_put(v)

    C = max(1, cfg.concurrent_requests)

    def lookup_request(r: int) -> dict | None:
        """Wave phase 1 for request r: prefix lookup + metric accounting, against the pool state
        as it was at the START of this request's wave (wave siblings cannot see each other).
        Returns the info dict consumed by publish_request, or None when the measurement window
        is underfilled (caller must return res)."""
        nonlocal full_before
        s, e = plan.request_starts[r], plan.request_starts[r + 1]
        n = e - s
        measured = r >= plan.warmup_requests
        if measured and not full_before:
            # window starts: the lower tiers must have been under pressure, same rule as the base simulator
            lowest_full = (
                (cfg.l3_kv_pages > 0 and len(l3_kv) >= cfg.l3_kv_pages)
                or (cfg.l3_kv_pages == 0 and cfg.l2_kv_pages > 0 and len(l2_kv) >= cfg.l2_kv_pages)
            )
            if cfg.require_pressure and not lowest_full:
                res.measured_mode = "underfilled_at_window"
                res.total_tokens = plan.total_measured_tokens
                res.notes.append("no tier was full before the measurement window; no cache pressure")
                return None
            full_before = True

        # ---------------- 1. lookup: longest KV prefix present in L1/L2/L3 ----------------
        kv_len = 0                                  # pages present on any tier
        h2_prefix = 0                               # contiguous prefix served by GPU|host (below it no 3FS fetch)
        h2_ok = True
        for k in range(n):
            node = plan.node_for_event[s + k]
            if node in l2_kv or (l1_kv is not None and node in l1_kv):
                kv_len += 1
                if h2_ok:
                    h2_prefix += 1
            elif node in l3_kv:
                kv_len += 1
                h2_ok = False                       # a 3FS-only page breaks the fetch-free prefix
            else:
                break

        # ---------------- 2. choose the restore boundary ----------------------------------
        # With a recurrent state the reusable prefix ends at the deepest position <= kv_len that owns a state
        # (HiCache: KV is ALL_PAGES, the state pool is TRAILING_PAGES -> the state must sit exactly
        # at the end of the restored prefix).
        restore = kv_len
        if cfg.has_state:
            restore = 0
            for p in range(kv_len, 0, -1):          # p pages -> state keyed at block p-1
                node = plan.node_for_event[s + p - 1]
                if node in l2_st or node in l3_st or (l1_st is not None and node in l1_st):
                    restore = p
                    break

        # ---------------- 3. prefetch threshold -------------------------------------------
        # KV pages that exist only in 3FS must be prefetched to host; SGLang skips the fetch when
        # that span is shorter than prefetch_threshold (unified_radix_cache.py:3869, "below_threshold").
        l3_only_pages = max(0, restore - h2_prefix)
        if 0 < l3_only_pages * page < cfg.prefetch_threshold_tokens:
            declined = l3_only_pages * page
            restore = h2_prefix                     # fall back to what GPU/host memory alone can serve
            if cfg.has_state and restore > 0:
                # need a state exactly at the shortened boundary, and it has to be on GPU, in host
                # memory or in 3FS (a state-only fetch is not gated by the KV threshold, a simplification)
                node = plan.node_for_event[s + restore - 1]
                if node not in l2_st and node not in l3_st and not (l1_st is not None and node in l1_st):
                    restore = 0
            if measured:
                res.prefetch_declined_tokens += declined
        l3_only_pages = max(0, restore - h2_prefix)

        # ---------------- 3b. host staging limit -------------------------------------------
        # Pages fetched from 3FS land in host memory first.  SGLang's buffer mode requires the whole
        # bounce to fit in an empty host arena and declines the fetch otherwise
        # (buffer_mode/pipeline.py `_reject_oversized_prefetch`, allow_partial=False).  The regular
        # (non-buffer) path allocates what it can and serves a shorter prefix
        # (`allocate_storage_hit(..., allow_partial=True)`), which is what `host_prefetch_partial`
        # reproduces: keep as much of the 3FS-only span as the staging budget allows instead of
        # discarding all of it.  host_prefetch_fraction=0 means "no staging limit".
        if cfg.host_prefetch_fraction > 0 and l3_only_pages > 0:
            limit = int(cfg.l2_kv_pages * cfg.host_prefetch_fraction)
            if l3_only_pages > limit:
                if cfg.host_prefetch_partial and limit > 0:
                    # partial prefetch: restore what fits, the rest is recomputed
                    dropped = l3_only_pages - limit
                    restore -= dropped
                    if measured:
                        res.prefetch_partial_tokens += limit * page
                        res.prefetch_oversize_tokens += dropped * page
                    if cfg.has_state and restore > 0:
                        node = plan.node_for_event[s + restore - 1]
                        if node not in l2_st and node not in l3_st and not (l1_st is not None and node in l1_st):
                            restore = 0
                    l3_only_pages = min(l3_only_pages, limit)
                else:
                    if measured:
                        res.prefetch_oversize_tokens += l3_only_pages * page
                    restore = h2_prefix
                    if cfg.has_state and restore > 0:
                        node = plan.node_for_event[s + restore - 1]
                        if node not in l2_st and node not in l3_st and not (l1_st is not None and node in l1_st):
                            restore = 0
                    l3_only_pages = 0

        fetch_state_from_l3 = False
        if cfg.has_state and restore > 0:
            fetch_state_from_l3 = plan.node_for_event[s + restore - 1] not in l2_st \
                and not (l1_st is not None and plan.node_for_event[s + restore - 1] in l1_st)

        # per-tier split of the restored prefix: every page is attributed to the tier that
        # actually holds it.  h2_prefix still describes the contiguous GPU|host run used for the
        # prefetch rules above, but it must NOT decide the accounting: one 3FS-only page in the
        # middle (GPU evicted it before it reached host memory) used to push the whole tail into
        # the 3FS bucket, which reported host hits as 0% and 3FS as the dominant tier.
        l1_tok = l2_tok = l3_tok = 0
        for k in range(restore):
            tk_k = plan.tokens[s + k]
            node = plan.node_for_event[s + k]
            if l1_kv is not None and node in l1_kv:
                l1_tok += tk_k
            elif node in l2_kv:
                l2_tok += tk_k
            else:
                l3_tok += tk_k

        tok = plan.tokens
        info = {
            "r": r, "n": n, "measured": measured, "restore": restore,
            "kv_sum": sum(tok[s : s + kv_len]), "hit_sum": sum(tok[s : s + restore]),
            "total_sum": sum(tok[s:e]), "wasted_sum": sum(tok[s + restore : s + kv_len]),
            "l1_tok": l1_tok, "l2_tok": l2_tok, "l3_tok": l3_tok,
            "l3_only_pages": l3_only_pages, "fetch_state": fetch_state_from_l3,
        }
        if measured:
            res.measured_requests += 1
            res.total_tokens += info["total_sum"]
            res.kv_hit_tokens += info["kv_sum"]
            res.hit_tokens += info["hit_sum"]
            res.swa_replay_tokens += min(info["hit_sum"], cfg.swa_window_tokens)
            res.l1_hit_tokens += l1_tok
            res.l2_tokens += l2_tok
            res.l3_tokens += l3_tok
            res.wasted_kv_tokens += info["wasted_sum"]
            res.l3_pages_fetched += l3_only_pages
            res.l3_states_fetched += 1 if fetch_state_from_l3 else 0
            if l3_only_pages or fetch_state_from_l3:
                res.l3_restore_requests += 1
                res.l3_assisted_tokens += info["hit_sum"]
        return info

    def publish_request(info: dict) -> None:
        """Wave phase 2: recency refresh + all writes for one request, in request order across
        the wave so the hit-count thresholds and write policies see the same order as before."""
        r = info["r"]
        s, e = plan.request_starts[r], plan.request_starts[r + 1]
        n = info["n"]
        restore = info["restore"]

        if timeline is not None:
            tl_row = {
                "r": r, "measured": info["measured"], "pages": n, "tokens": info["total_sum"],
                "kv": info["kv_sum"],                              # KV prefix present anywhere
                "hit": info["hit_sum"],                            # actually reusable
                "l1": info["l1_tok"], "l2": info["l2_tok"], "l3": info["l3_tok"],
                "wasted": info["wasted_sum"],
                "needs3fs": bool(info["l3_only_pages"] or info["fetch_state"]),
                "l3pages": info["l3_only_pages"], "l3state": info["fetch_state"],
            }

        # ---------------- 4. recency refresh for what was actually used --------------------
        for k in range(restore):
            node = plan.node_for_event[s + k]
            if l1_kv is not None and node in l1_kv:
                l1_kv.touch(node, nu[s + k])
            if node in l2_kv:
                l2_kv.touch(node, nu[s + k])
            if node in l3_kv:
                l3_kv.touch(node, nu[s + k])        # get_page_indices -> move_to_end
        if cfg.has_state and restore > 0:
            node = plan.node_for_event[s + restore - 1]
            if l1_st is not None and node in l1_st:
                l1_st.touch(node, nu[s + restore - 1])
            l2_st.touch(node, nu[s + restore - 1])
            l3_st.touch(node, nu[s + restore - 1])

        # ---------------- 5. publish this request ------------------------------------------
        ckpts = _checkpoint_positions(plan, r, cfg, seen_nodes) if cfg.has_state else []
        for k in range(n):
            node = plan.node_for_event[s + k]
            l2_kv_put(node, nu[s + k])              # request KV lands in host memory
            hit_count[node] += 1
            if node in l2_kv and hit_count[node] >= thr and cfg.write_policy != "write_back":
                l3_kv_put(node, nu[s + k])          # write-through: L2 -> L3 when the threshold is hit
        if cfg.has_state:
            for k in ckpts:
                node = plan.node_for_event[s + k]
                res.states_created += 1
                l2_st_put(node, nu[s + k])
                if cfg.write_policy != "write_back" and hit_count[node] >= thr:
                    l3_st_put(node, nu[s + k])
            if cfg.write_policy != "write_back":
                # Incremental backup: a node whose hit count reaches the threshold LATER, and that already
                # owns a host state that 3FS does not have yet, gets that state written then
                # (unified_tree_core._should_backup_after_insert / _needs_incremental_component_backup).
                # Without this, write_through_selective would never persist a state created on first touch.
                for k in range(n):
                    node = plan.node_for_event[s + k]
                    if hit_count[node] >= thr and node in l2_st and node not in l3_st:
                        l3_st_put(node, nu[s + k])
        # the whole request (restored + freshly computed) is resident on GPU after it finishes
        if l1_kv is not None:
            for k in range(n):
                node = plan.node_for_event[s + k]
                key_of[node] = nu[s + k]
                l1_kv.put(node, nu[s + k])
            if l1_st is not None:
                for k in ckpts:
                    node = plan.node_for_event[s + k]
                    key_of[node] = nu[s + k]
                    l1_st.put(node, nu[s + k])
        seen_nodes.update(plan.node_for_event[s : e])
        if timeline is not None:
            tl_row.update({"l1kv": len(l1_kv) if l1_kv is not None else 0,
                           "l2kv": len(l2_kv), "l3kv": len(l3_kv),
                           "l1st": len(l1_st) if l1_st is not None else 0,
                           "l2st": len(l2_st), "l3st": len(l3_st)})
            timeline.append(tl_row)

    def prefix_present(r: int) -> int:
        """LPM key: pages of request r whose KV already sits on some tier (first miss stops).
        Same walk as the lookup phase, but cheap and side-effect free."""
        s, e = plan.request_starts[r], plan.request_starts[r + 1]
        depth = 0
        for k in range(e - s):
            node = plan.node_for_event[s + k]
            if node in l2_kv or node in l3_kv or (l1_kv is not None and node in l1_kv):
                depth += 1
            else:
                break
        return depth

    # ---- wave driver: up to C requests in flight; lookups against wave-start state, ----
    # ---- writes land at wave end (C=1 + fcfs is exactly the old sequential replay). ----
    # schedule_policy="lpm": each wave is SELECTED from the next C+lookahead waiting arrivals,  ----
    # deepest cached prefix first (SGLang CacheAwarePolicy.LPM); losers wait for a later wave.
    queue = list(range(plan.request_count))
    while queue:
        if cfg.schedule_policy == "fcfs":
            wave, queue = queue[:C], queue[C:]
        else:
            width = C + cfg.schedule_lookahead
            window, rest = queue[:width], queue[width:]
            order = sorted(range(len(window)), key=lambda j: (-prefix_present(window[j]), j))
            chosen = order[:C]
            wave = [window[j] for j in chosen]
            taken = set(chosen)
            queue = [x for j, x in enumerate(window) if j not in taken] + rest
        pending: list[dict] = []
        for r in wave:
            info = lookup_request(r)
            if info is None:
                return res
            pending.append(info)
        for info in pending:
            publish_request(info)

    # unreachable pages: kv pages in 3FS whose parent is neither root nor in 3FS
    orphan = 0
    for node in l3_kv.d:
        par = plan.parent[node]
        if par != 0 and par not in l3_kv and par not in l2_kv:
            orphan += 1
    res.l3_orphan_kv_pages_end = orphan
    res.l1_evictions = l1_kv.evictions if l1_kv is not None else 0
    if res.total_tokens == 0:
        res.total_tokens = plan.total_measured_tokens
    return res


# ----------------------------------------------------------- sizing from bytes
@dataclass
class TierBytes:
    """Byte-level inputs, converted to page/state counts exactly like the code does:
    num_pages = file_size // bytes_per_page   (storage_hf3fs.py:229, :631)."""
    page_bytes: float            # MLA KV bytes per page (bytes_per_token * block_size)
    state_bytes: float           # one recurrent-state checkpoint (conv + recurrent parts, all state layers)
    l2_kv_bytes: float
    l2_state_bytes: float
    l3_file_bytes: float         # 3FS file_size for the kv pool (same value reused for the mamba file)
    l3_state_file_bytes: float | None = None   # None -> same as l3_file_bytes (matches register_mem_host_pool_v2)
    # GPU tier: ONE budget, split like SGLang's joint solve (kv_cache_configurator.py):
    #   budget   = total GPU memory * l1_mem_fraction   (fraction plays the role of mem_fraction_static,
    #              i.e. what is left for the pools after weights/activations/cuda graphs)
    #   states   = floor(budget * ratio/(1+ratio) / state_bytes)     (mamba_full_memory_ratio)
    #   kv pages = floor(rest / page_bytes)
    l1_budget_bytes: float = 0.0               # 0 -> GPU tier not modelled
    l1_mem_fraction: float = 0.85
    l1_mamba_ratio: float = 1.0
    swa_window_tokens: int = 0                 # >0: SWA model; each hit replays the last <=N tokens

    def to_config(self, base: TierConfig) -> TierConfig:
        st_file = self.l3_file_bytes if self.l3_state_file_bytes is None else self.l3_state_file_bytes
        floor = lambda b, per: int(max(0, math.floor(b / per))) if per and per > 0 else 0
        l1_kv_pages = 0
        l1_states = 0
        if self.l1_budget_bytes > 0:
            budget = self.l1_budget_bytes * self.l1_mem_fraction
            if base.has_state:
                state_budget = budget * self.l1_mamba_ratio / (1.0 + self.l1_mamba_ratio)
                l1_states = floor(state_budget, self.state_bytes)
                budget -= state_budget
            l1_kv_pages = floor(budget, self.page_bytes)
        return TierConfig(
            l2_kv_pages=floor(self.l2_kv_bytes, self.page_bytes),
            l3_kv_pages=floor(self.l3_file_bytes, self.page_bytes),
            l2_states=floor(self.l2_state_bytes, self.state_bytes) if base.has_state else 0,
            l3_states=floor(st_file, self.state_bytes) if base.has_state else 0,
            l1_kv_pages=l1_kv_pages,
            l1_states=l1_states,
            l1_eviction=base.l1_eviction,
            has_state=base.has_state,
            page_tokens=base.page_tokens,
            write_policy=base.write_policy,
            checkpoints_level=base.checkpoints_level,
            checkpoint_interval_tokens=base.checkpoint_interval_tokens,
            max_states_per_path=base.max_states_per_path,
            prefetch_threshold_tokens=base.prefetch_threshold_tokens,
            host_prefetch_fraction=base.host_prefetch_fraction,
            host_prefetch_partial=base.host_prefetch_partial,
            l3_prefix_protection=base.l3_prefix_protection,
            require_pressure=base.require_pressure,
            l2_eviction=base.l2_eviction,
            l3_eviction=base.l3_eviction,
            swa_window_tokens=self.swa_window_tokens or base.swa_window_tokens,
            concurrent_requests=base.concurrent_requests,
            schedule_policy=base.schedule_policy,
            schedule_lookahead=base.schedule_lookahead,
        )


HICACHE_NOTES = {
    "GPU pools: one budget, state pool = budget*ratio/(1+ratio), rest = KV tokens": "kv_cache_configurator.py:3898-3913 (mamba_full_memory_ratio); mem_fraction_static",
    "3FS kv / mamba are separate page pools with separate LRUs": "mini_3fs_metadata_server.py RankMetadata (OrderedDict); storage_hf3fs.py:613-668 register_mem_host_pool_v2",
    "num_pages = file_size // bytes_per_page": "storage_hf3fs.py:229 (kv), :631 (hybrid pools)",
    "KV hit = consecutive pages, stop at first miss": "storage_hf3fs.py:554-568 batch_exists",
    "Mamba/KDA state uses TRAILING_PAGES": "unified_cache/components/mamba.py:975,984; storage_hf3fs.py:812",
    "hybrid prefetch is all-or-nothing": "unified_radix_cache.py:3195-3235 _check_hybrid_prefetch_result",
    "write_through threshold 1, selective 2": "unified_cache/storage_attachment.py:404",
    "prefetch threshold 256 tokens": "unified_radix_cache.py:2729",
    "level2 checkpoints: divergence + request end, cap 1": "docs/advanced_features/hybrid_cache_checkpoints.mdx; arg_groups/overrides.py:271",
    "level3 track interval default 256": "arg_groups/fields/exec_.py:597",
}

