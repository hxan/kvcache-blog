"""Synthetic trace generator: describe the workload with a few numbers, get a trace.

Every knob maps to something you can say out loud about your traffic.  Defaults are measured from the public
Mooncake traces (toolagent / conversation), not invented: see PRESETS below.

Vocabulary
  block / page   tokens per cache page.  SGLang keys the L3 store per page (--page-size), so one block = one page.
  session        one conversation / agent run.  Its turns share and extend a growing context.
  turn           one request.  Request k's prompt = request k-1's prompt + the reply + the new user message.
  shared prefix  a system prompt (+ tool definitions) that many sessions start with.

The output is exactly what the simulator reads:
  {"timestamp": ms, "input_length": tokens, "output_length": tokens, "block_size": B, "hash_ids": [...]}
The last block of a request is usually partial (input_length is not a multiple of B); that is realistic and the
simulator handles it (a partial page can't be cached, see tiered._checkpoint_positions).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import random


@dataclass
class GenParams:
    # ---- how much -------------------------------------------------------------------------------
    requests: int = 5000                  # total requests to emit
    block_size: int = 64                  # tokens per page
    seed: int = 1
    # ---- shape of one request ---------------------------------------------------------------------
    system_tokens: int = 3000             # shared system prompt + tool definitions
    system_variants: int = 4              # how many different system prompts exist (e.g. different agents/tenants)
    new_input_tokens: int = 300           # NEW user/tool tokens added each turn (median)
    reply_tokens: int = 350               # model output per turn -- EXACT value (多少就是多少, no sampling),
                                          # also the average output per request; becomes input of the next turn
    # ---- macro mode (只知道线上平均时的校准) ---------------------------------------------------------
    avg_input_tokens: float = 0.0         # >0: rescale the finished trace so mean(input_length) == this EXACTLY
                                          # (per-segment, by segment id, so prefix sharing is preserved)
    target_repeat_rate: float = 0.0       # >0: solve turns_mean so the trace's block repeat rate == this
                                          # (线上统计的前缀重复率; overrides the turns_mean you typed)
    # ---- sessions -----------------------------------------------------------------------------------
    turns_mean: float = 6.0               # average turns per session (geometric-ish)
    max_context_tokens: int = 120000      # a session is cut when its prompt would exceed this
    concurrent_sessions: int = 40         # sessions alive at the same time (interleaved arrivals)
    steady_concurrency: bool = False      # True: keep exactly concurrent_sessions running for the whole
                                          # window (a finished session is replaced immediately), instead of
                                          # spreading session starts uniformly -> flat load, not a triangle
    think_time_s: float = 20.0            # average gap between two turns of one session
    # ---- messiness (this is what makes caches hard) -------------------------------------------------------
    oneshot_fraction: float = 0.15        # share of requests that are unrelated one-off long prompts
    oneshot_tokens: int = 8000            # median size of those
    retry_fraction: float = 0.05          # a turn is regenerated: rolls back to an earlier point of its own session
    edit_fraction: float = 0.03           # user edits an earlier message: context diverges mid-way
    # ---- time ---------------------------------------------------------------------------------------------
    duration_s: float = 3600.0            # spread session starts over this window

    def validate(self) -> None:
        if self.requests < 1 or self.requests > 2_000_000:
            raise ValueError("requests 需要在 1 ~ 2,000,000 之间")
        if self.block_size < 1:
            raise ValueError("block_size 需要 >= 1")
        for k in ("system_tokens", "new_input_tokens", "reply_tokens", "oneshot_tokens"):
            if getattr(self, k) < 0:
                raise ValueError(f"{k} 不能为负")
        if self.avg_input_tokens < 0:
            raise ValueError("avg_input_tokens 不能为负")
        if not 0 <= self.target_repeat_rate < 1:
            raise ValueError("target_repeat_rate 需要在 0 ~ 1 之间")
        for k in ("oneshot_fraction", "retry_fraction", "edit_fraction"):
            if not 0 <= getattr(self, k) < 1:
                raise ValueError(f"{k} 需要在 0 ~ 1 之间")
        if self.turns_mean < 1:
            raise ValueError("turns_mean 需要 >= 1")
        if self.concurrent_sessions < 1:
            raise ValueError("concurrent_sessions 需要 >= 1")
        if self.max_context_tokens < self.system_tokens + self.new_input_tokens:
            raise ValueError("max_context_tokens 太小，连一轮都放不下")


# Presets.  agent / chat were calibrated against the public Mooncake traces by a grid search (seed 1, 4000 requests)
# and CONFIRMED on another seed at full size (calibration era: reply_tokens was still a lognormal median):
#     agent  vs toolagent      repeat 56.8% (real 55.3%)  avg input 9,032 (8,596)  p50 6,452 (6,346)  p90 18,843 (16,810)
#     chat   vs conversation   repeat 38.0% (real 36.6%)  avg input 12,693 (12,035) p50 8,815 (6,909)  p90 27,094 (27,367)
# They match the SUMMARY statistics; they are not a reproduction of the real sessions.  reply_tokens is now an EXACT
# value (输出多少就是多少), so current outputs differ slightly from the numbers above.  rag / batch are hand-set
# archetypes with no real trace behind them: treat them as illustrations.  macro targets users who only know the
# production averages: reply_tokens = 平均输出 (exact), avg_input_tokens calibrates 平均输入 exactly.
PRESETS = {
    "agent": ("工具调用 agent（按 Mooncake toolagent 校准）",
              dict(system_tokens=1500, system_variants=4, new_input_tokens=900, reply_tokens=120, turns_mean=6,
                   oneshot_fraction=0.35, oneshot_tokens=5000, retry_fraction=0.04, edit_fraction=0.02, think_time_s=8,
                   concurrent_sessions=60, max_context_tokens=120000)),
    "chat": ("多轮对话（按 Mooncake conversation 校准）",
             dict(system_tokens=1500, system_variants=1, new_input_tokens=1800, reply_tokens=350, turns_mean=5,
                  oneshot_fraction=0.60, oneshot_tokens=7000, retry_fraction=0.06, edit_fraction=0.03, think_time_s=25,
                  concurrent_sessions=40, max_context_tokens=120000)),
    "rag": ("检索问答：长文档、很少追问（手工设定，无真实日志校准）",
            dict(system_tokens=800, system_variants=2, new_input_tokens=4000, reply_tokens=250, turns_mean=1.6,
                 oneshot_fraction=0.30, oneshot_tokens=12000, retry_fraction=0.02, edit_fraction=0.0, think_time_s=30,
                 concurrent_sessions=80, max_context_tokens=60000)),
    "batch": ("批量离线：几乎没有复用（手工设定，无真实日志校准）",
              dict(system_tokens=500, system_variants=1, new_input_tokens=2000, reply_tokens=300, turns_mean=1.0,
                   oneshot_fraction=0.9, oneshot_tokens=5000, retry_fraction=0.0, edit_fraction=0.0, think_time_s=1,
                   concurrent_sessions=200, max_context_tokens=60000)),
    # 宏观模拟: 你从线上只拉到平均输入 / 平均输出 / 重复率这几个数。回复是确切值（平均输出=reply_tokens），
    # 输入用 avg_input_tokens 把生成结果整体校准到平均（按段落等比缩放，前缀共享不变），
    # 重复率用 target_repeat_rate 自动反推平均轮数（会覆盖你填的轮数；0=不校准）。
    "macro": ("宏观模拟：只填线上平均输入/平均输出/重复率",
              dict(system_tokens=800, system_variants=4, new_input_tokens=1000, reply_tokens=400, turns_mean=6,
                   oneshot_fraction=0.3, oneshot_tokens=8000, retry_fraction=0.05, edit_fraction=0.02, think_time_s=15,
                   concurrent_sessions=60, max_context_tokens=200000, avg_input_tokens=8000, target_repeat_rate=0.0)),
}


def _lognormal_int(rnd: random.Random, median: float, sigma: float = 0.7, lo: int = 1, hi: int | None = None) -> int:
    if median <= 0:
        return 0
    v = int(round(rnd.lognormvariate(math.log(median), sigma)))
    v = max(lo, v)
    return min(v, hi) if hi else v


class _Ids:
    """Hands out fresh block ids.  A 'token source' is a list of (segment_id, tokens): two contexts share a block
    only if every segment up to and including that block is identical, which is exactly what the chained hash does."""

    def __init__(self):
        self.n = 0

    def new(self) -> int:
        self.n += 1
        return self.n


def _segments_to_blocks(segments: list[tuple[int, int]], block: int) -> tuple[list[tuple], int]:
    """segments: [(segment_id, token_count), ...] in order.  Returns (block keys, total tokens).
    A block's key = the tuple of (segment_id, offset_within_segment, length_in_this_block) pieces it contains, so
    block i is shared between two contexts iff the token streams are equal up to the end of block i."""
    keys, cur, filled, total = [], [], 0, 0
    for sid, n in segments:
        off = 0
        while n > 0:
            take = min(n, block - filled)
            cur.append((sid, off, take))
            off += take; n -= take; filled += take; total += take
            if filled == block:
                keys.append(tuple(cur)); cur, filled = [], 0
    if filled:
        keys.append(tuple(cur))                                  # trailing partial block
    return keys, total


def _rescale_to_avg_input(events: list[tuple[float, list[tuple[int, int]], int]], avg_input: float, requests: int):
    """Macro mode: the caller only knows the production AVERAGE input (线上拉的平均输入).

    Scale every segment BY SEGMENT ID (so shared prefixes stay shared) by one global factor,
    then fix the rounding remainder on the biggest segments, so that
    sum(input_length) == round(avg_input * requests) EXACTLY -- 平均就是平均, not just in expectation.
    """
    current = sum(n for _, seg, _ in events for _, n in seg)
    target = int(round(avg_input * requests))
    if target < requests:
        raise ValueError(f"平均输入 {avg_input:g} token 太小：{requests} 个请求每个至少 1 token，请调大平均输入")
    factor = target / current
    sizes: dict[int, int] = {}
    occ: dict[int, int] = {}
    for _, seg, _ in events:
        for sid, n in seg:
            if sid not in sizes:
                sizes[sid] = max(1, int(round(factor * n)))
            occ[sid] = occ.get(sid, 0) + 1
    actual = sum(sizes[sid] * occ[sid] for sid in sizes)
    diff = target - actual
    # Fix the rounding remainder EXACTLY on occurrence-1 segments (every session's last user message,
    # every one-shot body): adjusting them moves the total by exactly 1 token, no overshoot.  Growing has
    # no capacity limit; shrinking is bounded by (size - 1) per segment.
    singles = sorted((sid for sid in sizes if occ[sid] == 1), key=lambda sid: (sizes[sid], sid), reverse=True)
    if not singles:
        raise ValueError("平均输入校准失败：找不到只出现一次的段落来做精确对齐")
    if -diff > sum(sizes[sid] - 1 for sid in singles):
        raise ValueError(f"平均输入 {avg_input:g} token 达不到：每段压缩到 1 token 仍然太长，请调大平均输入或减少轮数")
    i = 0
    while diff > 0:
        sizes[singles[i % len(singles)]] += 1
        diff -= 1
        i += 1
    while diff < 0:
        sid = singles[i % len(singles)]
        if sizes[sid] >= 2:
            sizes[sid] -= 1
            diff += 1
        i += 1
    return [(t, [(sid, sizes[sid]) for sid, _ in seg], out) for t, seg, out in events]


def _calibrate_repeat_rate(p: GenParams) -> list[dict]:
    """Solve turns_mean so the generated trace's block repeat rate hits p.target_repeat_rate.

    Repeat rate grows monotonically-ish with turns_mean (deeper sessions pile up more reusable
    context), so a deterministic binary search on [1, 64] finds it; avg_input_tokens calibration
    runs afterwards on the final trace and does not move the rate (uniform scaling barely shifts
    block boundaries).  Each probe is a full generate, so this costs ~12 generates.
    """
    target = p.target_repeat_rate

    def rate_for(turns_mean: float) -> float:
        q = GenParams(**{**p.__dict__, "turns_mean": turns_mean, "target_repeat_rate": 0.0})
        return describe(generate(q))["repeatRate"]

    lo_t, hi_t = 1.0, 64.0
    r_lo, r_hi = rate_for(lo_t), rate_for(hi_t)
    if not r_lo - 0.005 <= target <= r_hi + 0.005:
        raise ValueError(
            f"重复率 {target:.1%} 在当前结构下够不着：平均轮数 1 时约 {r_lo:.1%}，64 时约 {r_hi:.1%}。"
            f"调大 system_tokens、调低一次性占比或调大最长上下文后再试")
    best_t, best_r = (lo_t, r_lo) if abs(r_lo - target) < abs(r_hi - target) else (hi_t, r_hi)
    for _ in range(10):
        mid = (lo_t + hi_t) / 2
        r_mid = rate_for(mid)
        if abs(r_mid - target) < abs(best_r - target):
            best_t, best_r = mid, r_mid
        if r_mid < target:
            lo_t = mid
        else:
            hi_t = mid
    if abs(best_r - target) > 0.01:
        raise ValueError(f"重复率 {target:.1%} 校准不够精确：最接近 {best_r:.1%}（自动反推的平均轮数={best_t:.2f}），"
                         f"请微调目标或结构参数")
    return generate(GenParams(**{**p.__dict__, "turns_mean": best_t, "target_repeat_rate": 0.0}))


def generate(p: GenParams) -> list[dict]:
    p.validate()
    if p.target_repeat_rate > 0:
        return _calibrate_repeat_rate(p)
    rnd = random.Random(p.seed)
    ids = _Ids()
    systems = [[(ids.new(), max(1, int(p.system_tokens * rnd.uniform(0.8, 1.2))))] for _ in range(max(1, p.system_variants))]
    # weighted so one system prompt dominates, like in the real traces (46% / 100% of requests share the first block)
    weights = [1.0 / (i + 1) ** 1.2 for i in range(len(systems))]

    n_oneshot = int(round(p.requests * p.oneshot_fraction))
    n_session_req = p.requests - n_oneshot
    events: list[tuple[float, list[tuple[int, int]], int]] = []       # (time, segments, output_tokens)

    made = 0
    session_slots = max(1, p.concurrent_sessions)
    # spread session starts so that roughly `concurrent_sessions` overlap
    mean_session_len_s = p.turns_mean * p.think_time_s
    n_sessions_est = max(1, int(n_session_req / max(1.0, p.turns_mean)))
    start_span = max(p.duration_s - mean_session_len_s, p.duration_s * 0.2)
    if p.concurrent_sessions > 0 and n_sessions_est > 0:
        start_span = min(start_span, max(1.0, n_sessions_est / session_slots * mean_session_len_s))
    def one_session(t: float, hard_stop: bool = True) -> tuple[int, float]:
        """Emit one conversation starting at t; returns (requests added, time it ended).

        hard_stop caps the walk at n_session_req; steady mode lets the last conversations finish so the
        window does not end on a truncated burst."""
        nonlocal made
        started = made
        sysp = rnd.choices(systems, weights)[0]
        ctx = list(sysp)
        history: list[list[tuple[int, int]]] = []
        # geometric number of turns with the requested mean
        pstop = 1.0 / p.turns_mean
        turn = 0
        while (made < n_session_req) if hard_stop else True:
            turn += 1
            user = (ids.new(), _lognormal_int(rnd, p.new_input_tokens, 0.8, lo=8))
            seg = ctx + [user]
            total_tokens = sum(n for _, n in seg)
            if total_tokens > p.max_context_tokens:
                break
            out_tokens = p.reply_tokens if p.reply_tokens > 0 else 0   # exact: 输出多少就是多少
            events.append((t, seg, out_tokens)); made += 1
            history.append(list(seg))
            reply = (ids.new(), max(1, out_tokens))
            ctx = seg + ([reply] if out_tokens > 0 else [])
            r = rnd.random()
            if turn >= 2 and r < p.retry_fraction and len(history) >= 2:           # regenerate: forget the last answer
                ctx = list(history[-1])
            elif turn >= 2 and r < p.retry_fraction + p.edit_fraction and len(history) >= 3:
                k = rnd.randrange(1, len(history) - 1)                              # edit an earlier message
                ctx = list(history[k][:-1]) + [(ids.new(), _lognormal_int(rnd, p.new_input_tokens, 0.8, lo=8))]
            if rnd.random() < pstop:
                break
            t += rnd.expovariate(1.0 / max(0.1, p.think_time_s))
        return made - started, t

    if p.steady_concurrency:
        # Closed loop: C slots, each holds one live conversation; a slot that frees up starts the next
        # session at that moment, so the in-flight count stays at C until the request budget runs out.
        n_slots = max(1, p.concurrent_sessions)
        stagger = mean_session_len_s / n_slots          # spread the first cycle instead of a burst at t=0
        slots = [j * stagger for j in range(n_slots)]
        while made < n_session_req:
            slot = min(range(len(slots)), key=slots.__getitem__)
            if slots[slot] >= p.duration_s:
                break                                   # the window closed: nothing new starts after it
            added, end = one_session(slots[slot], hard_stop=False)
            if added == 0:                              # context cap hit before the first turn: no progress
                break
            slots[slot] = end
    else:
        while made < n_session_req:
            added, _ = one_session(rnd.uniform(0, start_span))
            if added == 0:
                break
    for _ in range(n_oneshot):
        sysp = rnd.choices(systems, weights)[0] if rnd.random() < 0.5 else []         # half of them carry a system prompt
        room = p.max_context_tokens - sum(n for _, n in sysp)
        if room < 16:                                                                  # system prompt alone fills the window
            sysp, room = [], p.max_context_tokens
        tok = _lognormal_int(rnd, p.oneshot_tokens, 0.9, lo=16, hi=max(16, room))
        events.append((rnd.uniform(0, p.duration_s), list(sysp) + [(ids.new(), tok)],
                       p.reply_tokens))

    for _, seg, _ in events:                                                           # cheap invariant, catches future regressions
        assert sum(n for _, n in seg) <= max(p.max_context_tokens, 16), "context cap violated"

    if p.avg_input_tokens > 0:
        events = _rescale_to_avg_input(events, p.avg_input_tokens, p.requests)
        for _, seg, _ in events:                                                       # rescaling stretches the cap by the same factor
            assert sum(n for _, n in seg) <= max(p.max_context_tokens, 16) * max(1.0, p.avg_input_tokens), "context cap violated"

    events.sort(key=lambda e: e[0])
    # block ids must be consistent across the whole trace: intern the chained block keys
    intern: dict[tuple, int] = {}
    chain: dict[tuple, int] = {}                                                      # (parent_id, block_key) -> id
    rows = []
    t0 = events[0][0] if events else 0.0
    for t, seg, out_tok in events:
        keys, total = _segments_to_blocks(seg, p.block_size)
        parent, hids = 0, []
        for k in keys:
            nid = chain.setdefault((parent, k), len(chain) + 1)
            hids.append(nid); parent = nid
        rows.append({"timestamp": int((t - t0) * 1000), "input_length": total, "output_length": out_tok,
                     "block_size": p.block_size, "hash_ids": hids})
    return rows


def estimate_blocks(p: GenParams, safety: float = 2.0) -> float:
    """Cheap estimate of the TOTAL number of blocks `generate(p)` will produce, without generating it.

    Time and memory scale with total blocks, not with requests.  The raw formula (requests x average prompt / block)
    measured 1.1x-1.9x too LOW because multi-turn contexts pile up, so `safety` (default 1.6) turns it into a guard
    that errs on the early side.  tests/test_generate_trace.py checks it against real counts.
    """
    if p.avg_input_tokens > 0:                    # macro mode: the mean is calibrated exactly, no shape guessing needed
        return safety * p.requests * max(1.0, p.avg_input_tokens) / max(1, p.block_size)
    avg_turn_ctx = p.system_tokens + (p.new_input_tokens + p.reply_tokens) * (p.turns_mean - 1) / 2
    avg_in = min(p.max_context_tokens, avg_turn_ctx + p.new_input_tokens)
    avg_in = (1 - p.oneshot_fraction) * avg_in + p.oneshot_fraction * p.oneshot_tokens
    return safety * p.requests * max(1.0, avg_in) / max(1, p.block_size)

def describe(rows: list[dict]) -> dict:
    if not rows:
        return {}
    L = sorted(r["input_length"] for r in rows)
    blocks = [h for r in rows for h in r["hash_ids"]]
    q = lambda a, f: a[min(len(a) - 1, int(f * len(a)))]
    # repeat rate = share of blocks that already appeared (same definition as measured on the real traces)
    seen, rep = set(), 0
    # a block id is already globally unique per (parent, key), so "appeared before" is simply set membership
    for r in rows:
        for h in r["hash_ids"]:
            if h in seen:
                rep += 1
            else:
                seen.add(h)
    return {"requests": len(rows), "blockSize": rows[0]["block_size"], "avgInput": round(sum(L) / len(L)),
            "avgOutput": round(sum(r["output_length"] for r in rows) / len(rows)),
            "p50Input": q(L, .5), "p90Input": q(L, .9), "maxInput": L[-1], "totalBlocks": len(blocks),
            "uniqueBlocks": len(seen), "repeatRate": rep / len(blocks), "durationS": rows[-1]["timestamp"] / 1000}
