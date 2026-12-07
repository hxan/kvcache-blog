"""`kvcache-simulator tiered-report`: run the tiered replay for several 3FS sizes and write ONE self-contained
HTML file (no network, no extra packages) with charts that explain the result.

Charts
  1. hit rate vs 3FS size, split into host-only / needs-3FS, with the KV-only line a plain simulator would report
  2. where the missing reuse goes: wasted (KV cached but no KDA state) vs genuinely missing
  3. what 3FS actually has to deliver: bytes read, split into KV pages and KDA states
  4. timeline for a chosen 3FS size: per-window hit rate and tier occupancy as the trace progresses
  5. a "what if" panel computed in the same run: the same config under the other write policies
Everything shown is data from simulate_tiered; the page only draws it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .calculator import load_models_data, models_by_id
from .plan import build_execution_plan
from .tiered import TierBytes, TierConfig, simulate_tiered
from .tiered_cli import GIB, sizes_from_model, swa_window_for_model
from .trace import parse_trace_file

WRITE_POLICIES = ("write_through", "write_through_selective", "write_back")


def add_report_parser(subparsers) -> None:
    p = subparsers.add_parser(
        "tiered-report",
        help="Same model as `tiered`, but writes an interactive HTML report",
    )
    p.add_argument("--trace", required=True)
    p.add_argument("--model", default="kimi-k3")
    p.add_argument("--kv-precision", default=None)
    p.add_argument("--state-precision", default=None)
    p.add_argument("--block-size", type=int, default=None)
    p.add_argument("--l2-gib", type=float, required=True)
    p.add_argument("--gpu-gib", type=float, default=0.0,
                   help="total GPU memory per instance (GiB); >0 models the GPU tier (SGLang-style split)")
    p.add_argument("--mem-fraction", type=float, default=0.85)
    p.add_argument("--mamba-ratio", type=float, default=1.0)
    p.add_argument("--l2-state-gib", type=float, default=None)
    p.add_argument("--l3-gib", type=float, nargs="+", required=True)
    p.add_argument("--l3-state-gib", type=float, default=None)
    p.add_argument("--write-policy", choices=WRITE_POLICIES, default="write_through")
    p.add_argument("--checkpoints-level", type=int, choices=[2, 3], default=2)
    p.add_argument("--checkpoint-interval", type=int, default=256)
    p.add_argument("--max-states-per-path", type=int, default=1)
    p.add_argument("--prefetch-threshold", type=int, default=256)
    p.add_argument("--protect-prefix", action="store_true")
    p.add_argument("--l2-eviction", choices=["lru", "fifo", "optimal"], default="lru")
    p.add_argument("--l3-eviction", choices=["lru", "fifo", "optimal"], default="lru")
    p.add_argument("--concurrent-requests", type=int, default=1,
                   help="requests in flight together; wave members cannot see each other's fresh writes")
    p.add_argument("--concurrent-scan", default=None,
                   help="comma-separated concurrency list for the report's comparison panel (e.g. 1,8,32); "
                        "the first one becomes the main config")
    p.add_argument("--schedule-policy", choices=["fcfs", "lpm"], default="fcfs",
                   help="wave admission: fcfs = next C arrivals; lpm = deepest-cached-prefix first "
                        "(SGLang's cache-aware default)")
    p.add_argument("--schedule-lookahead", type=int, default=0)
    p.add_argument("--max-records", type=int, default=0)
    p.add_argument("--timeline-l3-gib", type=float, default=None,
                   help="3FS size used for the timeline chart (default: the middle of --l3-gib)")
    p.add_argument("--output", "-o", default="tiered_report.html")
    p.set_defaults(func=run_report)


def _pack(rows: list[dict]) -> dict:
    """Column-oriented {"tokens":[...], "hit":[...], ...}: several times smaller than a list of objects."""
    if not rows:
        return {}
    cols = {k: [row[k] for row in rows] for k in rows[0]}
    for k in ("measured", "needs3fs", "l3state"):
        cols[k] = [1 if v else 0 for v in cols[k]]
    return cols


def _row(cfg: TierConfig, res, page_bytes: float, state_bytes: float) -> dict:
    d = res.to_json()
    d["l3KvPages"] = cfg.l3_kv_pages
    d["l3States"] = cfg.l3_states
    d["readBytesKv"] = res.l3_pages_fetched * page_bytes
    d["readBytesState"] = res.l3_states_fetched * state_bytes
    return d


def build_report_data(args: argparse.Namespace) -> dict:
    data = load_models_data()
    model = models_by_id(data)[args.model]
    trace = parse_trace_file(args.trace, block_size=args.block_size, max_records=args.max_records)
    plan = build_execution_plan(trace)
    page_bytes, state_bytes, swa_bytes = sizes_from_model(
        model, precision=args.kv_precision, state_precision=args.state_precision,
        block_size=trace.block_size, models_data=data)
    has_state = state_bytes > 0
    swa_window = swa_window_for_model(model)
    l2_state_gib = args.l2_state_gib if args.l2_state_gib is not None else args.l2_gib * 0.5
    # --concurrent-scan 1,8,32: the first value is the main config; all of them get a comparison panel.
    concurrent_scan = getattr(args, "concurrent_scan", None)
    if concurrent_scan:
        concs = sorted({max(1, int(c)) for c in concurrent_scan.replace(" ", "").split(",") if c})
    else:
        concs = [max(1, getattr(args, "concurrent_requests", 1))]
    main_conc = concs[0]

    def base(**over) -> TierConfig:
        kw = dict(l2_kv_pages=0, l3_kv_pages=0, has_state=has_state, page_tokens=trace.block_size,
                  write_policy=args.write_policy, checkpoints_level=args.checkpoints_level,
                  checkpoint_interval_tokens=args.checkpoint_interval, max_states_per_path=args.max_states_per_path,
                  prefetch_threshold_tokens=args.prefetch_threshold, l3_prefix_protection=args.protect_prefix,
                  l2_eviction=getattr(args, "l2_eviction", "lru"), l3_eviction=getattr(args, "l3_eviction", "lru"),
                  concurrent_requests=main_conc,
                  schedule_policy=getattr(args, "schedule_policy", "fcfs"),
                  schedule_lookahead=(getattr(args, "schedule_lookahead", 0) or
                                      (main_conc if getattr(args, "schedule_policy", "fcfs") == "lpm" else 0)),
                  require_pressure=False)
        kw.update(over)
        return TierConfig(**kw)

    def make(l3_gib: float, **over):
        tb = TierBytes(page_bytes=page_bytes, state_bytes=state_bytes if has_state else 1.0,
                       l2_kv_bytes=args.l2_gib * GIB, l2_state_bytes=l2_state_gib * GIB,
                       l3_file_bytes=l3_gib * GIB,
                       l3_state_file_bytes=None if args.l3_state_gib is None else args.l3_state_gib * GIB,
                       l1_budget_bytes=getattr(args, "gpu_gib", 0.0) * GIB,
                       l1_mem_fraction=getattr(args, "mem_fraction", 0.85),
                       l1_mamba_ratio=getattr(args, "mamba_ratio", 1.0),
                       swa_window_tokens=swa_window)
        return tb.to_config(base(**over))

    sizes = sorted(set(args.l3_gib))
    scan = []
    for g in sizes:
        cfg = make(g)
        scan.append({"l3Gib": g, **_row(cfg, simulate_tiered(plan, cfg), page_bytes, state_bytes)})

    tl_gib = args.timeline_l3_gib if args.timeline_l3_gib is not None else sizes[len(sizes) // 2]

    def key(g: float) -> str:
        return f"{g:g}"                                    # 16.0 -> "16", 0.5 -> "0.5": matches JS String(number)

    timelines = {}
    for g in sizes:
        rows_g: list[dict] = []
        simulate_tiered(plan, make(g), timeline=rows_g)
        timelines[key(g)] = _pack(rows_g)
    if key(tl_gib) not in timelines:                       # user asked for a size outside --l3-gib
        rows_g = []
        simulate_tiered(plan, make(tl_gib), timeline=rows_g)
        timelines[key(tl_gib)] = _pack(rows_g)

    policies = []
    for wp in WRITE_POLICIES:
        pts = []
        for g in sizes:
            c = make(g, write_policy=wp)
            r = simulate_tiered(plan, c)
            pts.append({"l3Gib": g, "hit": r.hit_rate, "kvOnly": r.kv_only_hit_rate,
                        "l3KvWrites": r.l3_kv_writes, "l3StateWrites": r.l3_state_writes})
        policies.append({"policy": wp, "points": pts})

    levels = []
    for lvl, cap in ((2, 1), (3, -1)):
        pts = []
        for g in sizes:
            c = make(g, checkpoints_level=lvl, max_states_per_path=cap)
            r = simulate_tiered(plan, c)
            pts.append({"l3Gib": g, "hit": r.hit_rate, "wasted": r.wasted_kv_tokens / (r.total_tokens or 1),
                        "statesCreated": r.states_created})
        levels.append({"level": lvl, "points": pts})

    plain = []
    for g in sizes:
        c = make(g, has_state=False)
        r = simulate_tiered(plan, c)
        plain.append({"l3Gib": g, "hit": r.hit_rate})

    conc_cmp = []
    for ci, c in enumerate(concs):
        if c == main_conc:
            pts = [{"l3Gib": s["l3Gib"], "hit": s["hitRate"],
                    "gpu": s["l1_hit_tokens"] / (s["total_tokens"] or 1),
                    "read": (s["readBytesKv"] + s["readBytesState"]) / GIB} for s in scan]
        else:
            pts = []
            for g in sizes:
                r = simulate_tiered(plan, make(g, concurrent_requests=c))
                pts.append({"l3Gib": g, "hit": r.hit_rate,
                            "gpu": r.l1_hit_tokens / (r.total_tokens or 1),
                            "read": (r.l3_pages_fetched * page_bytes + r.l3_states_fetched * state_bytes) / GIB})
        conc_cmp.append({"conc": c, "points": pts})

    ceiling = {
        "plainKvCeiling": simulate_tiered(plan, TierConfig(
            l2_kv_pages=10**8, l3_kv_pages=10**8, has_state=False, require_pressure=False,
            prefetch_threshold_tokens=0, page_tokens=trace.block_size)).hit_rate,
        "kdaCeiling": simulate_tiered(plan, TierConfig(
            l2_kv_pages=10**8, l3_kv_pages=10**8, l2_states=10**8, l3_states=10**8, has_state=has_state,
            require_pressure=False, prefetch_threshold_tokens=0, page_tokens=trace.block_size,
            checkpoints_level=args.checkpoints_level, max_states_per_path=args.max_states_per_path)).hit_rate,
    }

    return {
        "meta": {
            "model": args.model, "modelLabel": model.get("label", args.model),
            "requests": trace.request_count, "uniquePages": plan.unique_blocks, "blockSize": trace.block_size,
            "pageBytes": page_bytes, "stateBytes": state_bytes, "hasState": has_state,
            "l2Gib": args.l2_gib, "l2StateGib": l2_state_gib, "writePolicy": args.write_policy,
            "gpuGib": getattr(args, "gpu_gib", 0.0), "memFraction": getattr(args, "mem_fraction", 0.85),
            "mambaRatio": getattr(args, "mamba_ratio", 1.0),
            "swaWindowTokens": swa_window, "swaBytesPerSeq": swa_bytes,
            "concurrentRequests": main_conc, "concurrentList": concs,
            "schedulePolicy": base().schedule_policy,
            "checkpointsLevel": args.checkpoints_level, "maxStatesPerPath": args.max_states_per_path,
            "prefetchThreshold": args.prefetch_threshold, "protectPrefix": bool(args.protect_prefix),
            "l2Eviction": getattr(args, "l2_eviction", "lru"), "l3Eviction": getattr(args, "l3_eviction", "lru"),
            "warmupRequests": plan.warmup_requests, "timelineL3Gib": key(tl_gib),
            "l3StateGib": args.l3_state_gib, "trace": Path(args.trace).name,
        },
        "scan": scan, "timelines": timelines, "policies": policies, "levels": levels, "plain": plain, "conc": conc_cmp, "ceiling": ceiling,
    }


def run_report(args: argparse.Namespace) -> int:
    d = build_report_data(args)
    tpl = (Path(__file__).parent / "resources" / "tiered_report.html").read_text(encoding="utf-8")
    blob = json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    html = tpl.replace("/*__DATA__*/", "const DATA = " + blob + ";")
    Path(args.output).write_text(html, encoding="utf-8")
    n_req = len(next(iter(d["timelines"].values()), {}).get("r", []))
    print(f"wrote {args.output}  ({len(html) // 1024} KB, {len(d['scan'])} 3FS sizes, {n_req} requests per timeline)")
    return 0
