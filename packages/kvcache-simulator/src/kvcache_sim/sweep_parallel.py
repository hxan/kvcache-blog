"""Persist an ExecutionPlan to disk and replay policy/budget tasks in parallel.

Why this exists: building the prefix plan for a 100M-block trace costs ~2-3
minutes and ~4 GB of Python objects. The old path rebuilt it for every page
run and then simulated every (policy, budget) task in one thread, which made a
12-point sweep take ~15 minutes with no visible progress.

Here the plan is written once as flat uint32/uint16 arrays. Workers mmap the
same files (the OS shares the pages), so:

  * the second run skips parse + trie construction entirely;
  * N tasks run in N processes instead of serially.

Only read-only plan arrays are shared; each worker owns its policy state.
"""
from __future__ import annotations

import json
import mmap
import multiprocessing as mp
import os
from pathlib import Path
import shutil
import time
import uuid

from .plan import build_execution_plan
from .policies import simulate_ceiling, simulate_policy
from .trace import parse_trace_file

PLAN_FORMAT = 1

# name -> (array typecode, ExecutionPlan attribute)
ARRAYS = {
    "ids": ("I", "ids"),
    "tokens": ("H", "tokens"),
    "request_starts": ("I", "request_starts"),
    "node_for_event": ("I", "node_for_event"),
    "next_request_for_event": ("I", "next_request_for_event"),
    "parent": ("I", "parent"),
}

SCALARS = (
    "block_size",
    "request_count",
    "unique_raw_blocks",
    "unique_blocks",
    "warmup_requests",
    "total_measured_tokens",
    "total_input_tokens",
    "average_input_tokens",
)


def cache_key(trace_file: Path, block_size: int | None, warmup_fraction: float) -> str:
    stat = trace_file.stat()
    raw = f"v{PLAN_FORMAT}|{trace_file.name}|{stat.st_size}|{stat.st_mtime_ns}|b{block_size}|w{warmup_fraction:.4f}"
    import hashlib

    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def plan_dir_for(cache_root: Path, trace_file: Path, block_size: int | None, warmup_fraction: float) -> Path:
    return cache_root / cache_key(trace_file, block_size, warmup_fraction)


class PlanView:
    """ExecutionPlan-compatible read-only view over mmapped arrays."""

    __slots__ = ("_handles", *ARRAYS, *SCALARS)

    def __init__(self) -> None:
        self._handles = []

    @classmethod
    def load(cls, directory: Path, meta: dict) -> "PlanView":
        view = cls()
        for name, (typecode, _attr) in ARRAYS.items():
            path = directory / f"{name}.{typecode}"
            handle = path.open("rb")
            mapping = mmap.mmap(handle.fileno(), 0, access=mmap.ACCESS_READ)
            view._handles.append((handle, mapping))
            setattr(view, name, memoryview(mapping).cast("I" if typecode == "I" else "H"))
        for name in SCALARS:
            setattr(view, name, meta[name])
        return view

    def close(self) -> None:
        for name, _spec in ARRAYS.items():
            view = getattr(self, name, None)
            if isinstance(view, memoryview):
                try:
                    view.release()
                except Exception:
                    pass
            setattr(self, name, None)
        for handle, mapping in self._handles:
            try:
                mapping.close()
            finally:
                handle.close()
        self._handles = []


def is_complete(directory: Path) -> bool:
    meta_path = directory / "meta.json"
    if not meta_path.exists():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
    except Exception:
        return False
    if meta.get("format") != PLAN_FORMAT:
        return False
    for name, (typecode, _attr) in ARRAYS.items():
        if not (directory / f"{name}.{typecode}").exists():
            return False
    return True


def build_plan_cache(
    trace_file: Path,
    block_size: int | None,
    warmup_fraction: float,
    cache_root: Path,
    log=None,
) -> tuple[Path, dict, bool]:
    """Return (plan directory, meta, cache_hit). Builds atomically when missing."""
    log = log or (lambda _msg: None)
    directory = plan_dir_for(cache_root, trace_file, block_size, warmup_fraction)
    if is_complete(directory):
        meta = json.loads((directory / "meta.json").read_text(encoding="utf-8"))
        log(f"前缀树缓存命中：{directory.name}（{meta['request_count']:,} 请求，{meta['unique_blocks']:,} 节点）")
        return directory, meta, True

    started = time.time()
    log(f"解析日志：{trace_file.name}")
    trace = parse_trace_file(str(trace_file), block_size=block_size)
    log(f"解析完成：{trace.request_count:,} 请求，{len(trace.ids):,} block，用时 {time.time() - started:.1f}s")
    log("构建前缀树…")
    plan_started = time.time()
    plan = build_execution_plan(trace, warmup_fraction=warmup_fraction)
    log(f"前缀树完成：{plan.unique_blocks:,} 节点，用时 {time.time() - plan_started:.1f}s；开始落盘")

    cache_root.mkdir(parents=True, exist_ok=True)
    staging = cache_root / f".tmp-{uuid.uuid4().hex[:8]}"
    staging.mkdir(parents=True)
    try:
        for name, (typecode, attr) in ARRAYS.items():
            values = getattr(plan, attr)
            tmp = staging / f"{name}.{typecode}"
            with tmp.open("wb") as handle:
                from array import array

                array(typecode, values).tofile(handle)
            log(f"  写入 {name}.{typecode}：{len(values):,} 项，{tmp.stat().st_size / 2**20:.0f} MB")
        meta = {
            "format": PLAN_FORMAT,
            "trace_file": str(trace_file),
            "trace_mtime_ns": trace_file.stat().st_mtime_ns,
            "block_size": plan.block_size,
            "request_count": plan.request_count,
            "event_count": len(plan.ids),
            "unique_raw_blocks": plan.unique_raw_blocks,
            "unique_blocks": plan.unique_blocks,
            "warmup_requests": plan.warmup_requests,
            "total_measured_tokens": plan.total_measured_tokens,
            "total_input_tokens": plan.total_input_tokens,
            "average_input_tokens": plan.average_input_tokens,
            "created": time.strftime("%Y-%m-%d %H:%M:%S"),
            "build_seconds": round(time.time() - started, 1),
        }
        (staging / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        try:
            if directory.exists():
                shutil.rmtree(directory, ignore_errors=True)
            os.replace(staging, directory)
        except OSError as exc:
            log(f"缓存目录替换失败（{exc}），本次改用临时目录 {staging.name}")
            directory = staging
    except Exception:
        shutil.rmtree(staging, ignore_errors=True)
        raise
    log(f"前缀树已落盘：{directory.name}，总用时 {time.time() - started:.1f}s")
    return directory, meta, False


_WORKER_PLAN: PlanView | None = None


def _init_worker(directory: str, meta: dict) -> None:
    global _WORKER_PLAN
    _WORKER_PLAN = PlanView.load(Path(directory), meta)


def _run_task(task: tuple) -> tuple[tuple, dict, str]:
    kind, policy, capacity = task
    if kind == "ceiling":
        result = simulate_ceiling(_WORKER_PLAN)
    else:
        result = simulate_policy(_WORKER_PLAN, policy, capacity)
    return task, result.to_json(), result.measurementMode


def run_tasks(
    directory: Path,
    meta: dict,
    tasks: list[tuple],
    workers: int,
    on_done=None,
):
    """Run tasks in a spawn pool (Windows-safe) and yield results to the caller."""
    on_done = on_done or (lambda _task, _result, _mode: None)
    if not tasks:
        return
    if workers <= 1 or len(tasks) == 1:
        _init_worker(str(directory), meta)
        try:
            for task in tasks:
                task, result, mode = _run_task(task)
                on_done(task, result, mode)
        finally:
            global _WORKER_PLAN
            if _WORKER_PLAN is not None:
                _WORKER_PLAN.close()
                _WORKER_PLAN = None
        return

    import multiprocessing as mp

    context = mp.get_context("spawn")
    with context.Pool(
        processes=max(1, min(workers, len(tasks))),
        initializer=_init_worker,
        initargs=(str(directory), meta),
    ) as pool:
        for task, result, mode in pool.imap_unordered(_run_task, tasks, chunksize=1):
            on_done(task, result, mode)


_TIER_PLAN: PlanView | None = None


def _init_tier_worker(directory: str, meta: dict) -> None:
    global _TIER_PLAN
    _TIER_PLAN = PlanView.load(Path(directory), meta)


def _run_tier_task(task: tuple) -> tuple:
    from .tiered import simulate_tiered

    index, cfg, want_timeline = task
    rows = [] if want_timeline else None
    result = simulate_tiered(_TIER_PLAN, cfg, timeline=rows)
    return index, result.to_json(), rows


def wave_page_stats(directory: Path, meta: dict, c: int, cache_dir: Path | None = None) -> dict:
    """Distinct KV pages in each wave of C consecutive requests (the real working set)."""
    c = max(1, int(c))
    if cache_dir is not None:
        cache_path = cache_dir / f"{Path(directory).name}-c{c}.json"
        if cache_path.exists():
            try:
                return json.loads(cache_path.read_text(encoding="utf-8"))
            except Exception:
                pass
    view = PlanView.load(Path(directory), meta)
    try:
        starts = view.request_starts
        rc = meta["request_count"]
        sizes = []
        for start in range(0, rc, c):
            union: set[int] = set()
            for r in range(start, min(start + c, rc)):
                union.update(view.node_for_event[starts[r]:starts[r + 1]])
            sizes.append(len(union))
    finally:
        view.close()
    sizes.sort()
    out = {
        "c": c,
        "waves": len(sizes),
        "avg": sum(sizes) // max(1, len(sizes)),
        "p50": sizes[len(sizes) // 2],
        "p90": sizes[int(len(sizes) * 0.9)],
        "max": sizes[-1],
    }
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        (cache_dir / f"{Path(directory).name}-c{c}.json").write_text(json.dumps(out), encoding="utf-8")
    return out


def run_tiered_tasks(directory: Path, meta: dict, tasks: list[tuple], workers: int, on_done=None):
    """Run independent TierConfig tasks in parallel over one mmapped plan."""
    on_done = on_done or (lambda _index, _json, _rows: None)
    if not tasks:
        return
    if workers <= 1 or len(tasks) == 1:
        _init_tier_worker(str(directory), meta)
        try:
            for task in tasks:
                index, result_json, rows = _run_tier_task(task)
                on_done(index, result_json, rows)
        finally:
            global _TIER_PLAN
            if _TIER_PLAN is not None:
                _TIER_PLAN.close()
                _TIER_PLAN = None
        return

    context = mp.get_context("spawn")
    with context.Pool(
        processes=max(1, min(workers, len(tasks))),
        initializer=_init_tier_worker,
        initargs=(str(directory), meta),
    ) as pool:
        for index, result_json, rows in pool.imap_unordered(_run_tier_task, tasks, chunksize=1):
            on_done(index, result_json, rows)
