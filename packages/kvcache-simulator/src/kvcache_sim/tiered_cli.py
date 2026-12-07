"""`kvcache-simulator tiered`: replay a trace through GPU-less host + 3FS tiers for a hybrid model.

Kept apart from cli.py so the original `run` command is unchanged.  Wired in with a 3-line hook there.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .calculator import calculate_cache_size, load_models_data, models_by_id
from .plan import build_execution_plan
from .tiered import TierBytes, TierConfig, TierResult, simulate_tiered
from .trace import parse_trace_file

GIB = 1024 ** 3


def sizes_from_model(model: dict, *, precision, state_precision, block_size, models_data, include_draft=False):
    """(page_bytes, state_bytes, swa_bytes_per_sequence) from the bundled calculator, no formulas duplicated here.

    page_bytes  = per-token KV bytes * block_size        (KV only, linear state excluded)
    state_bytes = (with state) - (without state)         (one recurrent-state checkpoint; independent of token count)
    swa_bytes   = per-sequence sliding-window snapshot, or None for models without SWA
                  (fixed size, NOT prefix-cacheable: SGLang recomputes <=window tokens on a hit)
    """
    common = dict(tokens=1024, precision=precision, block_size=block_size,
                  include_draft_kv_cache=include_draft, models_data=models_data)
    kv_only = calculate_cache_size(model, include_linear_attention_state=False, **common)
    page_bytes = kv_only.bytes_per_token * block_size
    swa_bytes = kv_only.swa_bytes_per_sequence
    state_bytes = 0.0
    try:
        with_state = calculate_cache_size(model, include_linear_attention_state=True,
                                          recurrent_state_precision=state_precision, **common)
        state_bytes = max(0.0, with_state.total_bytes - kv_only.total_bytes)
    except Exception:
        state_bytes = 0.0
    return page_bytes, state_bytes, swa_bytes


def swa_window_for_model(model: dict) -> int:
    """SWA replay window in tokens (sliding_window) for SWA models, else 0."""
    fields = model.get("fields") or {}
    if fields.get("swa_bytes_per_element"):
        return int(fields.get("sliding_window") or 0)
    return 0


def _gib(v: float) -> float:
    return v / GIB


def _fmt_bytes(b: float) -> str:
    for unit, div in (("TiB", 1024 ** 4), ("GiB", GIB), ("MiB", 1024 ** 2), ("KiB", 1024)):
        if b >= div:
            return f"{b / div:.2f} {unit}"
    return f"{b:.0f} B"


def add_tiered_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "tiered",
        help="Hit-rate replay through host memory + 3FS (HiCache L2/L3), including recurrent-state (KDA/Mamba/GDN) checkpoints",
        description="Models SGLang HiCache for a hybrid recurrent-state + MLA model: a prefix is reusable only where "
                    "both the KV pages and a recurrent state at that boundary exist.  See kvcache_sim/tiered.py for exactly what is "
                    "and is not modelled.",
    )
    p.add_argument("--trace", required=True)
    p.add_argument("--model", default="kimi-k3")
    p.add_argument("--kv-precision", default=None, help="bf16_fp16 (default for K3) or fp8_int8")
    p.add_argument("--state-precision", default=None, help="recurrent-state precision (KDA/GDN/Mamba): fp32 (default) or bf16_fp16")
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--l2-gib", type=float, required=True, help="host memory for KV pages, per instance (GiB)")
    p.add_argument("--gpu-gib", type=float, default=0.0,
                   help="total GPU memory per instance (GiB); >0 models the GPU tier: one budget, split "
                        "like SGLang (state pool = fraction*ratio/(1+ratio), rest = KV pages). 0 = skip GPU tier")
    p.add_argument("--l2-state-gib", type=float, default=None,
                   help="host memory for recurrent states (GiB). Default: same as --l2-gib * 0.5")
    p.add_argument("--timestamp-unit", choices=("ms", "s"), default="ms",
                   help="unit of the trace's timestamp field (default ms, the Autobench format)")
    p.add_argument("--bucket-seconds", type=float, default=0.0,
                   help="0 = off. >0: also report the hit rate per N-second arrival-time bucket")
    p.add_argument("--bucket-l3-gib", type=float, default=None,
                   help="3FS size used for the time-bucket table (default: the largest --l3-gib)")
    p.add_argument("--l3-gib", type=float, nargs="+", required=True,
                   help="3FS file_size values to scan (GiB). hf3fs uses ONE file_size for the kv file AND the state file")
    p.add_argument("--l3-state-gib", type=float, default=None,
                   help="override the 3FS state-file size (GiB). Default: same as the kv file, like the real backend")
    p.add_argument("--write-policy", choices=["write_through", "write_through_selective", "write_back"], default="write_through")
    p.add_argument("--checkpoints-level", type=int, choices=[2, 3], default=2)
    p.add_argument("--checkpoint-interval", type=int, default=256, help="level 3 only: tokens between checkpoints")
    p.add_argument("--max-states-per-path", type=int, default=1, help="-1 = unlimited")
    p.add_argument("--prefetch-threshold", type=int, default=256, help="tokens; below this 3FS-only span nothing is fetched")
    p.add_argument("--no-state", action="store_true", help="ignore the recurrent state (treat as a plain KV model) for comparison")
    p.add_argument("--protect-prefix", action="store_true", help="WHAT-IF: 3FS evicts leaf-first (real 3FS does not)")
    p.add_argument("--l2-eviction", choices=["lru", "fifo", "optimal"], default="lru",
                   help="host-tier eviction policy for KV pages AND recurrent states (default lru, the faithful one)")
    p.add_argument("--l3-eviction", choices=["lru", "fifo", "optimal"], default="lru",
                   help="3FS-tier eviction policy for KV pages AND recurrent states (default lru, the faithful one)")
    p.add_argument("--mem-fraction", type=float, default=0.85,
                   help="with --gpu-gib: fraction of GPU memory left for the KV+state pools after weights/"
                        "activations (role of --mem-fraction-static)")
    p.add_argument("--mamba-ratio", type=float, default=1.0,
                   help="with --gpu-gib: mamba_full_memory_ratio, the state pool's share of the pool budget")
    p.add_argument("--concurrent-requests", type=int, default=1,
                   help="requests in flight together (wave model): within one wave requests cannot see each "
                        "other's freshly written cache (prefix is matched once at schedule time, as in SGLang). "
                        "1 = sequential replay")
    p.add_argument("--schedule-policy", choices=["fcfs", "lpm"], default="fcfs",
                   help="with --concurrent-requests>1: fcfs = the next C arrivals; lpm = pick the C of the "
                        "next C+lookahead waiting requests with the deepest cached prefix first (SGLang's "
                        "cache-aware admission, rescues hits under concurrency)")
    p.add_argument("--schedule-lookahead", type=int, default=0,
                   help="LPM: how many extra waiting requests the scheduler may reorder past the next C")
    p.add_argument("--require-pressure", action="store_true", help="drop points where no tier filled before the window")
    p.add_argument("--max-records", type=int, default=0)
    p.add_argument("--format", choices=["table", "json"], default="table")
    p.add_argument("--output", "-o", default="-")
    p.set_defaults(func=run_tiered)


def run_tiered(args: argparse.Namespace) -> int:
    data = load_models_data()
    model = models_by_id(data)[args.model]
    trace = parse_trace_file(args.trace, block_size=args.block_size, max_records=args.max_records,
                             timestamp_unit=args.timestamp_unit)
    plan = build_execution_plan(trace)
    page_bytes, state_bytes, swa_bytes = sizes_from_model(
        model, precision=args.kv_precision, state_precision=args.state_precision,
        block_size=trace.block_size, models_data=data)
    has_state = (not args.no_state) and state_bytes > 0
    swa_window = swa_window_for_model(model)

    base = TierConfig(
        l2_kv_pages=0, l3_kv_pages=0, has_state=has_state, page_tokens=trace.block_size,
        write_policy=args.write_policy, checkpoints_level=args.checkpoints_level,
        checkpoint_interval_tokens=args.checkpoint_interval, max_states_per_path=args.max_states_per_path,
        prefetch_threshold_tokens=args.prefetch_threshold, l3_prefix_protection=args.protect_prefix,
        l2_eviction=args.l2_eviction, l3_eviction=args.l3_eviction,
        concurrent_requests=args.concurrent_requests,
        schedule_policy=args.schedule_policy,
        schedule_lookahead=args.schedule_lookahead if args.schedule_lookahead or args.schedule_policy == "fcfs" else args.concurrent_requests,
        require_pressure=args.require_pressure)

    l2_state_gib = args.l2_state_gib if args.l2_state_gib is not None else args.l2_gib * 0.5
    sizes = sorted({float(x) for x in args.l3_gib})
    bucket_l3 = args.bucket_l3_gib if args.bucket_l3_gib is not None else (sizes[-1] if sizes else 0.0)
    if args.bucket_seconds > 0 and bucket_l3 not in sizes:
        raise ValueError(f"--bucket-l3-gib {bucket_l3:g} must be one of --l3-gib {sizes}")
    bucket_rows: list = []
    rows = []
    for l3 in sizes:
        tb = TierBytes(
            page_bytes=page_bytes, state_bytes=state_bytes if has_state else 1.0,
            l2_kv_bytes=args.l2_gib * GIB, l2_state_bytes=l2_state_gib * GIB,
            l3_file_bytes=l3 * GIB,
            l3_state_file_bytes=None if args.l3_state_gib is None else args.l3_state_gib * GIB,
            l1_budget_bytes=args.gpu_gib * GIB,
            l1_mem_fraction=args.mem_fraction, l1_mamba_ratio=args.mamba_ratio,
            swa_window_tokens=swa_window)
        cfg = tb.to_config(base)
        timeline = [] if (args.bucket_seconds > 0 and l3 == bucket_l3) else None
        res = simulate_tiered(plan, cfg, timeline=timeline)
        if timeline is not None:
            bucket_rows = timeline
        rows.append((l3, cfg, res))

    meta = {
        "model": args.model, "blockSize": trace.block_size, "requests": trace.request_count,
        "pageBytes": page_bytes, "stateBytes": state_bytes, "hasState": has_state,
        "stateToPageRatio": (state_bytes / page_bytes) if page_bytes else None,
        "uniquePages": plan.unique_blocks, "writePolicy": args.write_policy,
        "checkpointsLevel": args.checkpoints_level, "l2Gib": args.l2_gib, "l2StateGib": l2_state_gib,
        "l2Eviction": args.l2_eviction, "l3Eviction": args.l3_eviction,
        "gpuGib": args.gpu_gib, "memFraction": args.mem_fraction, "mambaRatio": args.mamba_ratio,
        "swaWindowTokens": swa_window, "swaBytesPerSeq": swa_bytes,
        "concurrentRequests": args.concurrent_requests,
        "schedulePolicy": args.schedule_policy,
        "durationS": (plan.timestamps[-1] if plan.timestamps else 0.0),
        "bucketSeconds": args.bucket_seconds, "bucketL3Gib": bucket_l3,
    }
    buckets = _time_buckets(bucket_rows, plan, page_bytes,
                            state_bytes if has_state else 0.0, args.bucket_seconds)
    meta["buckets"] = buckets
    if args.format == "json":
        out = json.dumps({"metadata": meta, "points": [
            {"l3Gib": l3, "config": cfg.__dict__, "result": res.to_json(),
             "buckets": buckets if l3 == bucket_l3 else []} for l3, cfg, res in rows]},
            indent=2, ensure_ascii=False)
    else:
        out = render_table(meta, rows, plan)
    if args.output == "-":
        print(out)
    else:
        Path(args.output).write_text(out + "\n", encoding="utf-8")
    return 0


def _time_buckets(rows, plan, page_bytes: float, state_bytes: float, bucket_s: float) -> list:
    """Hit rate per arrival-time bucket, over the measured (post-warmup) requests.

    Requests keep their trace order for the replay; this only regroups the per-request results by
    timestamp, so it answers "how did the hit rate evolve over the run" without changing the cache model.
    """
    if not rows or bucket_s <= 0:
        return []
    agg: dict[int, dict] = {}
    for row in rows:
        if not row.get("measured"):
            continue
        r = row["r"]
        t = plan.timestamps[r] if r < len(plan.timestamps) else 0.0
        b = int(t // bucket_s)
        a = agg.setdefault(b, {"requests": 0, "tokens": 0, "hit": 0, "host": 0, "l3": 0, "read": 0.0})
        a["requests"] += 1
        a["tokens"] += row["tokens"]
        a["hit"] += row["hit"]
        a["host"] += row["l2"]
        a["l3"] += row["l3"]
        a["read"] += row["l3pages"] * page_bytes + (state_bytes if row.get("l3state") else 0.0)
    out, cum_t, cum_h = [], 0, 0
    for b in sorted(agg):
        a = agg[b]
        tot = a["tokens"] or 1
        cum_t += a["tokens"]
        cum_h += a["hit"]
        out.append({"startS": b * bucket_s, "requests": a["requests"], "tokens": a["tokens"],
                    "hitRate": a["hit"] / tot, "hostRate": a["host"] / tot, "l3Rate": a["l3"] / tot,
                    "cumHitRate": (cum_h / cum_t) if cum_t else 0.0, "readBytes": a["read"]})
    return out


def _mmss(seconds: float) -> str:
    seconds = int(round(seconds))
    return f"{seconds // 60:02d}:{seconds % 60:02d}"


def _render_buckets(meta: dict) -> list:
    L = ["", f"Hit rate per {meta['bucketSeconds']:g} s of arrival time "
             f"(3FS {meta['bucketL3Gib']:g} GiB, measured requests only, trace timeline {_mmss(meta['durationS'])}):"]
    hdr = ["window", "requests", "hit", "host", "3FS", "cumulative", "3FS read"]
    table = [hdr]
    for b in meta["buckets"]:
        end = b["startS"] + meta["bucketSeconds"]
        table.append([f"{_mmss(b['startS'])}-{_mmss(end)}", f"{b['requests']:,}",
                      f"{b['hitRate'] * 100:.1f}%", f"{b['hostRate'] * 100:.1f}%",
                      f"{b['l3Rate'] * 100:.1f}%", f"{b['cumHitRate'] * 100:.1f}%",
                      _fmt_bytes(b["readBytes"])])
    widths = [max(len(row[i]) for row in table) for i in range(len(hdr))]
    for i, row in enumerate(table):
        L.append("  ".join(c.rjust(widths[j]) for j, c in enumerate(row)))
        if i == 0:
            L.append("  ".join("-" * x for x in widths))
    L.append("The first buckets are empty because the first half of the trace is warmup (--warmup-fraction).")
    return L


def render_table(meta: dict, rows, plan) -> str:
    L = []
    L.append(f"Model: {meta['model']}   trace: {meta['requests']:,} requests, {meta['uniquePages']:,} unique pages, page = {meta['blockSize']} tokens")
    L.append(f"One KV page : {_fmt_bytes(meta['pageBytes'])}")
    if meta["hasState"]:
        L.append(f"One recurrent state: {_fmt_bytes(meta['stateBytes'])}  (= {meta['stateToPageRatio']:.0f} KV pages; fixed size, one per checkpoint)")
    else:
        L.append("recurrent state: not used by this model" if not meta["stateBytes"]
                 else "recurrent state: ignored (--no-state)")
    L.append(f"Host tier   : {meta['l2Gib']:g} GiB KV + {meta['l2StateGib']:g} GiB state   write={meta['writePolicy']}  evict={meta['l2Eviction']}  checkpoints level {meta['checkpointsLevel']}")
    if meta.get("gpuGib"):
        L.append(f"GPU tier    : {meta['gpuGib']:g} GiB total x {meta['memFraction']:g} fraction -> "
                 f"state pool share {meta['mambaRatio']:g}/(1+{meta['mambaRatio']:g}), rest KV pages (SGLang's joint solve)")
    else:
        L.append("GPU tier    : not modelled (0 = GPU unlimited for restore; only host/3FS reads are counted)")
    if meta.get("swaWindowTokens"):
        L.append(f"SWA window  : {meta['swaWindowTokens']} tokens recomputed per request even on a full hit "
                 f"(window KV is not cacheable); hit rates below are the restorable-prefix measure")
    L.append("Hit = tokens whose KV AND state can both be restored.  'KV-only' is what a plain single-tier simulator would report.")
    L.append("")
    hdr = ["3FS GiB", "kv pages", "states", "hit", "GPU", "host", "3FS", "KV-only", "wasted", "declined", "3FS read", "3FS evict kv/st"]
    table = [hdr]
    for l3, cfg, r in rows:
        fetched = f"{_fmt_bytes(r.l3_pages_fetched * meta['pageBytes'] + r.l3_states_fetched * (meta['stateBytes'] if meta['hasState'] else 0))}"
        tot = r.total_tokens or 1
        table.append([
            f"{l3:g}", f"{cfg.l3_kv_pages:,}", f"{cfg.l3_states:,}" if meta["hasState"] else "-",
            f"{r.hit_rate*100:.1f}%", f"{r.l1_hit_tokens/tot*100:.1f}%", f"{r.l2_tokens/tot*100:.1f}%",
            f"{r.l3_tokens/tot*100:.1f}%",
            f"{r.kv_only_hit_rate*100:.1f}%", f"{r.wasted_kv_tokens/tot*100:.1f}%",
            f"{r.prefetch_declined_tokens/tot*100:.1f}%", fetched,
            f"{r.l3_kv_evictions:,}/{r.l3_state_evictions:,}"])
        if r.measured_mode != "fixed_window":
            table[-1][3] = "n/a"
    w = [max(len(row[i]) for row in table) for i in range(len(hdr))]
    for i, row in enumerate(table):
        L.append("  ".join(c.rjust(w[j]) for j, c in enumerate(row)))
        if i == 0:
            L.append("  ".join("-" * x for x in w))
    L.append("")
    L.append("hit = reusable tokens / measured tokens.  GPU / host / 3FS are exactly the tokens of the restored prefix served")
    L.append("from each tier (they sum to hit).  'wasted' = KV was cached but no state at that boundary -> recomputed anyway.")
    L.append("'3FS read' = bytes read from 3FS in the window (KV pages + recurrent states).  Not modelled: bandwidth/latency/prefetch timeouts.")
    L.append("Concurrency is the wave model (--concurrent-requests): C requests share a wave and see the cache as of the wave start.")
    if meta.get("buckets"):
        L.extend(_render_buckets(meta))
    return "\n".join(L)
