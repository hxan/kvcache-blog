"""K3 + 3FS 缓存模拟器：本地网页 + 后端。

    python webapp.py            然后浏览器打开 http://127.0.0.1:8765  (会自动打开)

只用 Python 标准库，不用 pip 安装任何东西。所有计算都在这个进程里完成，网页只负责选择和展示。

接口（给想自己调用的人）:
    GET  /api/state                    当前有哪些日志、模型、默认参数
    POST /api/trace/download           {"name": "toolagent"}           下载 Mooncake 公开日志
    POST /api/trace/upload             multipart: file, kind(hash_ids|sglang-log|chat|text), block_size
    POST /api/trace/delete             {"id": "..."}
    POST /api/run                      {...参数...}   -> {"job": "..."}   后台运行
    GET  /api/job/<id>                 进度 / 结果
    GET  /api/job/<id>/report.html     把结果导出成单文件 HTML
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import threading
import time
import traceback
import urllib.request
import uuid
import webbrowser
from email import policy
from email.parser import BytesParser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))

from kvcache_sim.calculator import calculate_cache_size, load_models_data, models_by_id  # noqa: E402
from kvcache_sim.policies import PolicyResult, simulate_ceiling, simulate_policy      # noqa: E402
from kvcache_sim.simulator import (cache_blocks_for_gib, estimate_tokens_for_trace,   # noqa: E402
                                   measured_tokens_for_trace, throughput_from_hit_rate,
                                   warmup_requests_for_trace)
from kvcache_sim.generate_trace import GenParams, PRESETS as GEN_PRESETS, describe as describe_gen, estimate_blocks, generate  # noqa: E402
from kvcache_sim.make_trace import (CharTokenizer, convert, order_by_time, read_openai_chat,   # noqa: E402
                                    read_sglang_log, read_text_lines, summarize)
from kvcache_sim.plan import build_execution_plan                                     # noqa: E402
from kvcache_sim import sweep_parallel                                                 # noqa: E402
from kvcache_sim.tiered import TierBytes, TierConfig, simulate_tiered                 # noqa: E402
from kvcache_sim.tiered_cli import sizes_from_model, swa_window_for_model                    # noqa: E402
from kvcache_sim.trace import parse_trace_file                                        # noqa: E402

DATA = HERE / "data"
TRACES = DATA / "traces"
GIB = 1024 ** 3
MAX_UPLOAD = 400 * 1024 * 1024
MAX_GEN_BLOCKS = 30_000_000                     # 网页版生成上限（总块数）。实测约 4 秒 / 百万块、约 120 MB / 百万块 → 上限处约 2 分钟、约 4 GB
PUBLIC = {
    "toolagent": ("Mooncake toolagent（真实生产日志，23,608 请求）",
                  "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/toolagent_trace.jsonl"),
    "conversation": ("Mooncake conversation（真实生产日志，12,031 请求）",
                     "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/conversation_trace.jsonl"),
}
LOCK = threading.Lock()
JOBS: dict[str, dict] = {}
PLAN_CACHE: dict[tuple, tuple] = {}


# --------------------------------------------------------------------------- traces
def _meta_path(tid: str) -> Path:
    return TRACES / f"{tid}.meta.json"


def list_traces() -> list[dict]:
    TRACES.mkdir(parents=True, exist_ok=True)
    out = []
    for m in sorted(TRACES.glob("*.meta.json"), key=lambda p: p.stat().st_mtime):
        try:
            d = json.loads(m.read_text(encoding="utf-8"))
        except Exception:
            continue
        if not isinstance(d, dict) or "file" not in d:
            continue
        if (TRACES / d["file"]).exists():
            out.append(d)
    return out


def trace_info(path: Path, block_size: int | None) -> dict:
    t = parse_trace_file(str(path), block_size=block_size)
    p = build_execution_plan(t)
    return {"requests": t.request_count, "uniqueBlocks": p.unique_blocks, "blockSize": t.block_size,
            "avgInput": round(t.average_input_tokens), "totalBlocks": len(t.ids)}


def detect_block_size(path: Path) -> tuple[int | None, str]:
    """日志里写了 block_size → (None, '')；否则反推，推不出来返回 (None, 原因)。"""
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
            if len(rows) >= 3000:
                break
    if not rows:
        return None, "文件是空的"
    if all("block_size" in r for r in rows):
        return None, ""
    best, fit_best = None, 0.0
    for bs in (16, 32, 64, 128, 256, 512, 1024, 2048):
        fit = sum(1 for r in rows if "hash_ids" in r and (len(r["hash_ids"]) - 1) * bs < r["input_length"] <= len(r["hash_ids"]) * bs) / len(rows)
        if fit > fit_best:
            best, fit_best = bs, fit
    if fit_best >= 0.99:
        return best, f"自动判断为 {best} token/块（{fit_best:.0%} 的请求吻合）"
    return None, "无法自动判断块大小，请手动填写"


def register_trace(src: Path, name: str, source: str, block_size: int | None, note: str = "") -> dict:
    tid = uuid.uuid4().hex[:10]
    dst = TRACES / f"{tid}.jsonl"
    src.replace(dst) if src.parent == TRACES else dst.write_bytes(src.read_bytes())
    info = trace_info(dst, block_size)
    meta = {"id": tid, "name": name, "file": dst.name, "source": source, "note": note, **info,
            "sizeKB": round(dst.stat().st_size / 1024), "created": time.strftime("%Y-%m-%d %H:%M")}
    _meta_path(tid).write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    return meta


def convert_upload(raw: Path, kind: str, block: int, tokenizer: str) -> tuple[Path, dict, list[str]]:
    warnings = []
    if tokenizer == "chars":
        tok = CharTokenizer()
    else:
        from kvcache_sim.make_trace import HFTokenizer
        tok = HFTokenizer(tokenizer)
    reader = {"sglang-log": read_sglang_log, "chat": read_openai_chat, "text": read_text_lines}[kind]
    rows, st = convert(reader(str(raw)), block=block, tokenizer=tok)
    rows = order_by_time(rows)
    if not rows:
        raise ValueError("没有转换出任何请求。" + ("SGLang 日志需用 --log-requests --log-requests-level 3 --log-requests-format json 采集。" if kind == "sglang-log" else ""))
    if st["truncated_dropped"]:
        warnings.append(f"{st['truncated_dropped']} 条提示词在日志里被截断，已丢弃（请用 --log-requests-level 3 重新采集）。")
    if st["tokenized"] and not getattr(tok, "exact", False):
        warnings.append("用的是近似分词（约 4 字符/token）：共享前缀的结构正确，但绝对 token 数是估算。要精确请在“分词器”里填模型目录。")
    out = TRACES / f"_tmp_{uuid.uuid4().hex[:8]}.jsonl"
    out.write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n", encoding="utf-8")
    return out, st, warnings


# ------------------------------------------------------------------------ simulation
def get_plan(trace_file: Path, block_size: int | None, warmup_fraction: float = 0.5):
    key = (str(trace_file), trace_file.stat().st_mtime_ns, block_size, round(warmup_fraction, 4))
    with LOCK:
        if key in PLAN_CACHE:
            return PLAN_CACHE[key]
    trace = parse_trace_file(str(trace_file), block_size=block_size)
    plan = build_execution_plan(trace, warmup_fraction=warmup_fraction)
    with LOCK:
        PLAN_CACHE.clear()                                   # 只缓存最近一个，避免占内存
        PLAN_CACHE[key] = (trace, plan)
    return trace, plan


def suggest_capacities(footprint_gib: float) -> dict:
    nice = lambda x: float(2 ** max(0, round(__import__("math").log2(max(x, 1.0)))))
    l2 = nice(footprint_gib / 64)
    return {"l2Gib": l2, "l2StateGib": l2 * 2, "l3Gib": sorted({nice(footprint_gib / d) for d in (64, 16, 4, 1)})}


def pack(rows):
    if not rows:
        return {}
    cols = {k: [r[k] for r in rows] for k in rows[0]}
    for k in ("measured", "needs3fs", "l3state"):
        cols[k] = [1 if v else 0 for v in cols[k]]
    return cols


def _tiered_cache_key(meta: dict, p: dict) -> str:
    trace_path = TRACES / meta["file"]
    stat = trace_path.stat()
    payload = {k: v for k, v in p.items() if k not in ("force",)}
    raw = json.dumps(payload, sort_keys=True, ensure_ascii=False) + f"|{trace_path.name}|{stat.st_size}|{stat.st_mtime_ns}|tiered9"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def _safe_print(text: str) -> None:
    """stdout may be a dead pipe after the launching terminal goes away."""
    try:
        print(text, flush=True)
    except Exception:
        pass


def run_job(job_id: str, p: dict) -> None:
    job = JOBS[job_id]
    logs = job.setdefault("logs", [])
    started = time.time()
    phase = ["初始化"]

    def log(msg: str) -> None:
        with LOCK:
            logs.append({"t": time.strftime("%H:%M:%S"), "e": round(time.time() - started, 1), "m": msg})
            job["message"] = msg
        _safe_print(f"[tiered {job_id}] {time.strftime('%H:%M:%S')} {msg}")

    def upd(msg: str, pct: float) -> None:
        job["message"], job["progress"] = msg, round(min(100.0, max(0.0, pct)))

    def heartbeat() -> None:
        while not stop.wait(5):
            with LOCK:
                job["message"] = f"{phase[0]}… 已用 {int(time.time() - started)}s"

    stop = threading.Event()
    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        meta = next((m for m in list_traces() if m["id"] == p["trace"]), None)
        if not meta:
            raise ValueError("找不到所选日志，请重新选择。")
        tfile = TRACES / meta["file"]
        data = load_models_data()
        model_id = p.get("model", "kimi-k3")
        model = models_by_id(data).get(model_id)
        if model is None:
            raise ValueError(f"未知模型 {model_id}")
        warm = float(p.get("warmupFraction", 0.5))
        if not 0.0 <= warm < 0.95:
            raise ValueError("预热比例需要在 0 ~ 0.95 之间。")

        cache_key = _tiered_cache_key(meta, p)
        cache_path = DATA / "tiered-cache" / f"{cache_key}.json"
        if cache_path.exists() and not p.get("force"):
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            job["result"] = cached["result"]
            job["status"] = "done"
            upd(f"命中结果缓存（{cached.get('created', '')}），直接返回，用时 {time.time() - started:.2f}s", 100)
            log(f"命中结果缓存：{cache_path.name}")
            return

        block = meta["blockSize"]
        phase[0] = "读取日志/前缀树"
        upd("读取日志、复用前缀树缓存…", 3)
        plan_dir, plan_meta, cache_hit = sweep_parallel.build_plan_cache(
            tfile, block, warm, DATA / "plan-cache", log=log)
        trace = sweep_parallel.PlanView.load(plan_dir, plan_meta)
        try:
            kvp, stp = p.get("kvPrecision") or None, p.get("statePrecision") or None
            page_bytes, state_bytes, swa_bytes = sizes_from_model(
                model, precision=kvp, state_precision=stp, block_size=trace.block_size, models_data=data)
            has_state = state_bytes > 0 and not p.get("noState")
            swa_window = swa_window_for_model(model)
            l2 = float(p["l2Gib"])
            if p.get("l2StateGib"):
                l2s = float(p["l2StateGib"])
            else:
                share = float(p.get("l2StateShare", 0.5))
                if not 0.0 <= share < 1.0:
                    raise ValueError("状态池占比需要在 0 ~ 1 之间。")
                l2s = l2 * share
            sizes = sorted({float(x) for x in p["l3Gib"]})
            if not sizes or any(s <= 0 for s in sizes):
                raise ValueError("3FS 大小需要至少一个正数。")
            if l2 <= 0:
                raise ValueError("主机内存必须大于 0（HiCache 总是先落主机内存再写 3FS）。")

            concs = p.get("concurrentList") or [p.get("concurrentRequests") or 1]
            concs = sorted({max(1, int(c)) for c in concs})
            main_conc = concs[-1]

            def base(**over):
                kw = dict(l2_kv_pages=0, l3_kv_pages=0, has_state=has_state, page_tokens=trace.block_size,
                          write_policy=p.get("writePolicy", "write_through"),
                          checkpoints_level=int(p.get("checkpointsLevel", 2)),
                          checkpoint_interval_tokens=int(p.get("checkpointInterval", 256)),
                          max_states_per_path=int(p.get("maxStatesPerPath", 1)),
                          prefetch_threshold_tokens=int(p.get("prefetchThreshold", 256)),
                          host_prefetch_fraction=float(p.get("hostPrefetchFraction", 0.5)),
                          host_prefetch_partial=not bool(p.get("noPartialPrefetch")),
                          l3_prefix_protection=bool(p.get("protectPrefix")),
                          l2_eviction=p.get("l2Eviction") or "lru", l3_eviction=p.get("l3Eviction") or "lru",
                          concurrent_requests=main_conc,
                          schedule_policy=p.get("schedulePolicy") if p.get("schedulePolicy") in ("fcfs", "lpm") else "fcfs",
                          schedule_lookahead=(int(p["scheduleLookahead"]) if p.get("scheduleLookahead")
                                              else (main_conc if p.get("schedulePolicy") == "lpm" else 0)),
                          require_pressure=False)
                kw.update(over)
                return TierConfig(**kw)

            def make(l3, **over):
                tb = TierBytes(page_bytes=page_bytes, state_bytes=state_bytes if has_state else 1.0,
                               l2_kv_bytes=(l2 - l2s) * GIB if has_state else l2 * GIB,
                               l2_state_bytes=l2s * GIB, l3_file_bytes=l3 * GIB,
                               l3_state_file_bytes=(float(p["l3StateGib"]) * GIB) if p.get("l3StateGib") else None,
                               l1_budget_bytes=float(p.get("gpuGib") or 0) * GIB,
                               l1_mem_fraction=float(p.get("memFraction") or 0.85),
                               l1_mamba_ratio=float(p.get("mambaRatio") or 1),
                               swa_window_tokens=swa_window)
                return tb.to_config(base(**over))

            tasks: list[tuple] = []
            cfgs: dict[int, TierConfig] = {}
            index: dict[tuple, int] = {}

            def add(key, cfg, want_timeline=False):
                idx = len(tasks)
                index[key] = idx
                cfgs[idx] = cfg
                tasks.append((idx, cfg, want_timeline))

            quick = bool(p.get("quick"))
            for g in sizes:
                add(("scan", g), make(g), True)
            if not quick:
                for wp in ("write_through", "write_through_selective", "write_back"):
                    for g in sizes:
                        add(("wp", wp, g), make(g, write_policy=wp))
                for lvl, cap in ((2, 1), (3, -1)):
                    for g in sizes:
                        add(("lvl", lvl, g), make(g, checkpoints_level=lvl, max_states_per_path=cap))
                for g in sizes:
                    add(("plain", g), make(g, has_state=False))
                for c in concs:
                    if c == main_conc:
                        continue
                    for g in sizes:
                        add(("conc", c, g), make(g, concurrent_requests=c))
            big = 10 ** 8
            add(("ceil", "plain"), TierConfig(
                l2_kv_pages=big, l3_kv_pages=big, has_state=False, require_pressure=False,
                prefetch_threshold_tokens=0, page_tokens=trace.block_size, concurrent_requests=main_conc))
            add(("ceil", "kda"), TierConfig(
                l2_kv_pages=big, l3_kv_pages=big, l2_states=big, l3_states=big, has_state=has_state,
                require_pressure=False, prefetch_threshold_tokens=0, page_tokens=trace.block_size,
                concurrent_requests=main_conc, checkpoints_level=int(p.get("checkpointsLevel", 2)),
                max_states_per_path=int(p.get("maxStatesPerPath", 1))))

            wave = sweep_parallel.wave_page_stats(plan_dir, plan_meta, main_conc, DATA / "wave-cache")
            log(f"并发 {main_conc} 的波工作集：avg {wave['avg']:,} / p90 {wave['p90']:,} / max {wave['max']:,} 页；"
                f"GPU 池 {cfgs[index[('scan', sizes[-1])]].l1_kv_pages:,} 页")
            workers = int(p.get("workers") or min(8, max(2, (os.cpu_count() or 4) - 2)))
            phase[0] = f"多级模拟（{len(tasks)} 个配置）"
            log(f"{len(tasks)} 个 3FS/多级配置，{workers} 进程并行；单配置约 84s，前缀树复用")
            done = [0]
            results: dict[int, tuple] = {}

            def on_done(idx, result_json, rows):
                results[idx] = (result_json, rows)
                done[0] += 1
                key = next(k for k, v in index.items() if v == idx)
                extra = f"hit {100 * result_json['hitRate']:.1f}%" if "hitRate" in result_json else ""
                upd(f"[{done[0]}/{len(tasks)}] {key} {extra}（累计 {time.time() - started:.0f}s）",
                    5 + 92 * done[0] / len(tasks))
                log(f"[{done[0]}/{len(tasks)}] {key} {extra}")

            sweep_parallel.run_tiered_tasks(plan_dir, plan_meta, tasks, workers, on_done=on_done)

            scan, timelines = [], {}
            for g in sizes:
                d = dict(results[index[("scan", g)]][0])
                cfg = cfgs[index[("scan", g)]]
                d.update({"l3Gib": g, "l3KvPages": cfg.l3_kv_pages, "l3States": cfg.l3_states,
                          "readBytesKv": d["l3_pages_fetched"] * page_bytes,
                          "readBytesState": d["l3_states_fetched"] * state_bytes})
                scan.append(d)
                timelines[f"{g:g}"] = pack(results[index[("scan", g)]][1])

            if quick:
                policies, levels, plain = [], [], []
            else:
                policies = []
                for wp in ("write_through", "write_through_selective", "write_back"):
                    pts = []
                    for g in sizes:
                        r = results[index[("wp", wp, g)]][0]
                        pts.append({"l3Gib": g, "hit": r["hitRate"], "kvOnly": r["kvOnlyHitRate"],
                                    "l3KvWrites": r["l3_kv_writes"], "l3StateWrites": r["l3_state_writes"]})
                    policies.append({"policy": wp, "points": pts})

                levels = []
                for lvl, cap in ((2, 1), (3, -1)):
                    pts = []
                    for g in sizes:
                        r = results[index[("lvl", lvl, g)]][0]
                        pts.append({"l3Gib": g, "hit": r["hitRate"],
                                    "wasted": r["wasted_kv_tokens"] / (r["total_tokens"] or 1),
                                    "statesCreated": r["states_created"]})
                    levels.append({"level": lvl, "points": pts})

                plain = [{"l3Gib": g, "hit": results[index[("plain", g)]][0]["hitRate"]} for g in sizes]

            conc_cmp = []
            for c in concs:
                if c == main_conc:
                    conc_cmp.append({"conc": c, "points": [
                        {"l3Gib": s["l3Gib"], "hit": s["hitRate"],
                         "gpu": s["l1_hit_tokens"] / (s["total_tokens"] or 1),
                         "read": (s["readBytesKv"] + s["readBytesState"]) / GIB} for s in scan]})
                    continue
                if quick:
                    continue
                pts = []
                for g in sizes:
                    r = results[index[("conc", c, g)]][0]
                    pts.append({"l3Gib": g, "hit": r["hitRate"],
                                "gpu": r["l1_hit_tokens"] / (r["total_tokens"] or 1),
                                "read": (r["l3_pages_fetched"] * page_bytes + r["l3_states_fetched"] * state_bytes) / GIB})
                conc_cmp.append({"conc": c, "points": pts})

            ceiling = {"plainKvCeiling": results[index[("ceil", "plain")]][0]["hitRate"],
                       "kdaCeiling": results[index[("ceil", "kda")]][0]["hitRate"]}

            tl_gib = float(p.get("timelineGib") or sizes[-1])
            if f"{tl_gib:g}" not in timelines:
                tl_gib = sizes[-1]

            result = {
                "meta": {"model": model_id, "modelLabel": model.get("label", model_id), "requests": trace.request_count,
                         "uniquePages": plan_meta["unique_blocks"], "blockSize": trace.block_size, "pageBytes": page_bytes,
                         "stateBytes": state_bytes, "hasState": has_state, "l2Gib": l2, "l2StateGib": l2s,
                         "writePolicy": p.get("writePolicy", "write_through"), "checkpointsLevel": int(p.get("checkpointsLevel", 2)),
                         "maxStatesPerPath": int(p.get("maxStatesPerPath", 1)), "prefetchThreshold": int(p.get("prefetchThreshold", 256)),
                         "hostPrefetchFraction": float(p.get("hostPrefetchFraction", 0.5)),
                         "hostPrefetchPartial": not bool(p.get("noPartialPrefetch")), "warmupFraction": warm,
                         "protectPrefix": bool(p.get("protectPrefix")), "warmupRequests": trace.warmup_requests,
                         "l2Eviction": p.get("l2Eviction") or "lru", "l3Eviction": p.get("l3Eviction") or "lru",
                         "gpuGib": float(p.get("gpuGib") or 0), "memFraction": float(p.get("memFraction") or 0.85),
                         "mambaRatio": float(p.get("mambaRatio") or 1),
                         "swaWindowTokens": swa_window, "swaBytesPerSeq": swa_bytes,
                         "concurrentRequests": main_conc, "concurrentList": concs,
                         "l1KvPages": cfgs[index[("scan", sizes[-1])]].l1_kv_pages,
                         "l1States": cfgs[index[("scan", sizes[-1])]].l1_states,
                         "l2KvPages": cfgs[index[("scan", sizes[-1])]].l2_kv_pages,
                         "l3KvPages": cfgs[index[("scan", sizes[-1])]].l3_kv_pages,
                         "wavePages": wave,
                         "schedulePolicy": base().schedule_policy,
                         "timelineL3Gib": f"{tl_gib:g}", "l3StateGib": p.get("l3StateGib"), "trace": meta["name"]},
                "scan": scan, "timelines": timelines, "policies": policies, "levels": levels,
                "plain": plain, "conc": conc_cmp, "ceiling": ceiling}
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps({"created": time.strftime("%Y-%m-%d %H:%M"), "key": cache_key,
                                              "result": result}, ensure_ascii=False), encoding="utf-8")
            job["result"] = result
            job["status"] = "done"
            upd(f"完成：{len(tasks)} 个配置，总用时 {time.time() - started:.0f}s（结果已缓存）", 100)
            log(f"完成，结果缓存 {cache_path.name}")
        finally:
            trace.close()
    except Exception as e:
        job["status"] = "error"
        job["error"] = f"{type(e).__name__}: {e}"
        job["trace"] = traceback.format_exc()
        upd(f"失败：{type(e).__name__}: {e}", job.get("progress", 0))
        log(f"失败：{type(e).__name__}: {e}")
        _safe_print(traceback.format_exc())
        try:
            (DATA / "last-error.txt").write_text(
                time.strftime("%Y-%m-%d %H:%M:%S") + "\n" + json.dumps(p, ensure_ascii=False, default=str)
                + "\n\n" + traceback.format_exc(), encoding="utf-8")
        except Exception:
            pass
    finally:
        stop.set()


def friendly_trace_error(e: Exception, kind: str) -> str:
    """把库里的原始英文报错翻成网页用户能照着做的话；认不出的原样给出，不吞信息。"""
    s = str(e)
    if "need --block-size" in s:
        return ("这份日志里没有写“每块多少 token”，我也没法从 input_length 和 hash_ids 的个数反推出来。"
                "请在上面的“每块 token 数”里填一个数字再上传（一般是 16、64、128 或 512）。")
    if "no 'request.received' events" in s:
        return ("没有在文件里找到 SGLang 的请求记录。可能是文件类型选错了，或者服务启动时没有加 "
                "--log-requests --log-requests-level 3 --log-requests-format json。")
    if isinstance(e, json.JSONDecodeError) or "Expecting value" in s or "Extra data" in s:
        return "这个文件不是“每行一个 JSON”的格式。如果它是 SGLang 日志、聊天记录或纯文本，请在“文件类型”里选对应的类型。"
    if "No valid trace records" in s:
        return "文件里没有找到有效的请求。每行需要有 hash_ids（列表）和 input_length（正整数）。如果是别的格式，请换“文件类型”。"
    if "positive input_length" in s:
        return "有些请求的 input_length 不是正整数；每行都需要这个字段。"
    if "must be consistent" in s:
        return "文件里不同行写了不同的 block_size，需要统一。"
    if "hash_ids must be" in s or "hash_ids" in s and "decimal" in s:
        return "hash_ids 里要么是整数，要么是字符串，不能是别的类型。"
    return s


def export_html(result: dict) -> str:
    tpl = (HERE / "src" / "kvcache_sim" / "resources" / "tiered_report.html").read_text(encoding="utf-8")
    blob = json.dumps(result, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    return tpl.replace("/*__DATA__*/", "const DATA = " + blob + ";")


# ---------------------------------------------------------------------------- HTTP
class H(BaseHTTPRequestHandler):
    server_version = "kvsim/1"

    def log_message(self, fmt, *a):
        pass

    def _send(self, code: int, body: bytes, ctype: str = "application/json; charset=utf-8", extra: dict | None = None):
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj, code=200):
        self._send(code, json.dumps(obj, ensure_ascii=False).encode("utf-8"))

    def _err(self, msg: str, code=400):
        self._json({"error": msg}, code)

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_UPLOAD:
            raise ValueError(f"文件超过 {MAX_UPLOAD // 2**20} MB 上限")
        return self.rfile.read(n)

    def do_GET(self):
        try:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                return self._send(200, (HERE / "webapp.html").read_bytes(), "text/html; charset=utf-8")
            if path in ("/sweep", "/sweep.html"):
                return self._send(200, (HERE / "cc_sweep.html").read_bytes(), "text/html; charset=utf-8")
            m = re.fullmatch(r"/api/sweep/job/([0-9a-f]+)", path)
            if m:
                job = JOBS.get(m.group(1))
                if not job:
                    return self._err("任务不存在", 404)
                out = {k: job[k] for k in ("status", "message", "progress", "error", "logs", "trace") if k in job}
                if job["status"] == "done":
                    out["result"] = job["result"]
                return self._json(out)
            if path == "/api/state":
                return self._json(self._state())
            m = re.fullmatch(r"/api/job/([0-9a-f]+)(/report\.html)?", path)
            if m:
                job = JOBS.get(m.group(1))
                if not job:
                    return self._err("任务不存在", 404)
                if m.group(2):
                    if job["status"] != "done":
                        return self._err("任务还没完成", 409)
                    return self._send(200, export_html(job["result"]).encode("utf-8"), "text/html; charset=utf-8",
                                      {"Content-Disposition": 'attachment; filename="k3_3fs_report.html"'})
                out = {k: job[k] for k in ("status", "message", "progress", "error", "trace") if k in job}
                if job["status"] == "done":
                    out["result"] = job["result"]
                return self._json(out)
            self._err("not found", 404)
        except Exception as e:
            self._err(f"{type(e).__name__}: {e}", 500)

    def do_POST(self):
        try:
            path = self.path.split("?")[0]
            if path == "/api/trace/upload":
                return self._upload()
            body = json.loads(self._body() or b"{}")
            if path == "/api/trace/download":
                return self._download(body)
            if path == "/api/trace/generate":
                return self._generate(body)
            if path == "/api/suggest":
                return self._suggest(body)
            if path == "/api/trace/delete":
                tid = re.sub(r"[^0-9a-f]", "", str(body.get("id", "")))
                for suffix in (".jsonl", ".meta.json"):
                    f = TRACES / f"{tid}{suffix}"
                    if f.exists():
                        f.unlink()
                return self._json({"ok": True})
            if path == "/api/sweep/run":
                jid = uuid.uuid4().hex[:12]
                JOBS[jid] = {"status": "running", "message": "排队中", "progress": 0, "kind": "sweep", "logs": []}
                threading.Thread(target=run_sweep_job, args=(jid, body), daemon=True).start()
                return self._json({"job": jid})
            if path == "/api/run":
                jid = uuid.uuid4().hex[:12]
                JOBS[jid] = {"status": "running", "message": "排队中", "progress": 0}
                threading.Thread(target=run_job, args=(jid, body), daemon=True).start()
                return self._json({"job": jid})
            self._err("not found", 404)
        except ValueError as e:
            self._err(str(e))
        except Exception as e:
            self._err(f"{type(e).__name__}: {e}", 500)

    def _suggest(self, body):
        """按所选日志 + 模型 + 精度，用后端的真实字节数换算，给出容量建议（前端不再自己猜）。"""
        meta = next((m for m in list_traces() if m["id"] == body.get("trace")), None)
        if not meta:
            raise ValueError("找不到所选日志")
        data = load_models_data()
        model = models_by_id(data).get(body.get("model") or "kimi-k3")
        if model is None:
            raise ValueError("未知模型")
        page_b, state_b, _swa_b = sizes_from_model(model, precision=body.get("kvPrecision") or None,
                                           state_precision=body.get("statePrecision") or None,
                                           block_size=meta["blockSize"], models_data=data)
        footprint = meta["uniqueBlocks"] * page_b / GIB
        s = suggest_capacities(footprint)
        return self._json({"pageBytes": page_b, "stateBytes": state_b, "footprintGib": footprint, **s})

    def _state(self) -> dict:
        data = load_models_data()
        models = [{"id": k, "label": v.get("label", k), "formula": v.get("formula")} for k, v in models_by_id(data).items()
                  if v.get("formula") in ("kimi_kda_mla_hybrid", "qwen_linear_full_hybrid", "standard_gqa", "mla", "dsa_mla", "deepseek_v41_shared")]
        defaults = GenParams()
        return {"traces": list_traces(),
                "public": [{"name": k, "label": v[0]} for k, v in PUBLIC.items()],
                "models": models,
                "genPresets": [{"id": k, "label": v[0], "params": v[1]} for k, v in GEN_PRESETS.items()],
                "genDefaults": {k: getattr(defaults, k) for k in defaults.__dataclass_fields__},
                "version": "1"}

    def _generate(self, body):
        allowed = set(GenParams.__dataclass_fields__)
        kw = {k: v for k, v in body.items() if k in allowed and v is not None and v != ""}
        for k, v in list(kw.items()):                          # 表单里都是字符串/数字,统一成正确类型
            t = type(getattr(GenParams(), k))
            try:
                kw[k] = t(float(v)) if t is int else t(v)
            except (TypeError, ValueError):
                raise ValueError(f"参数 {k} 的值 {v!r} 不是有效的数字")
        # 表单上没暴露的参数（思考间隔、并发会话数、时长）：用所选预设的值打底，表单值覆盖。
        # 这样隐藏输入框只影响界面，不改变语义；选“自定义”时就是纯默认值 + 表单。
        preset_id = body.get("preset")
        if preset_id:
            preset = GEN_PRESETS.get(preset_id)
            if preset is None:
                raise ValueError(f"未知预设 {preset_id!r}")
            merged = {**preset[1], **kw}
            kw = merged
        params = GenParams(**kw)
        params.validate()
        # 耗时和内存都跟“总块数”线性相关，而不是请求数。实测（本机，Python 3.14）：每百万块生成+解析约 4 秒，内存约 120 MB。
        est_blocks = estimate_blocks(params)
        if est_blocks > MAX_GEN_BLOCKS:
            ok_req = int(params.requests * MAX_GEN_BLOCKS / est_blocks)
            raise ValueError(
                f"这组参数会产生约 {est_blocks / 1e6:.1f} 百万个块，超过网页版上限（{MAX_GEN_BLOCKS // 1_000_000} 百万个块，"
                f"生成和运行会很慢、占用数 GB 内存）。可以：把请求数降到约 {max(1, ok_req):,}，或把块大小调大"
                f"（块大小 = page size，调大一倍块数就减半）。")
        t0 = time.time()
        rows = generate(params)
        TRACES.mkdir(parents=True, exist_ok=True)
        tmp = TRACES / f"_gen_{uuid.uuid4().hex[:8]}.jsonl"
        tmp.write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n", encoding="utf-8")
        d = describe_gen(rows)
        name = body.get("name") or f"合成日志（{params.requests:,} 请求，块 {params.block_size}）"
        note = (f"合成数据：重复率 {d['repeatRate']:.0%}，p50 输入 {d['p50Input']:,} / p90 {d['p90Input']:,} token；"
                f"用 {time.time() - t0:.1f}s 生成")
        meta = register_trace(tmp, name, "generated", params.block_size, note)
        tmp.unlink(missing_ok=True)
        return self._json({"trace": meta, "stats": d})

    def _download(self, body):
        name = body.get("name")
        if name not in PUBLIC:
            raise ValueError("未知的公开日志")
        label, url = PUBLIC[name]
        if any(m["source"] == f"public:{name}" for m in list_traces()):
            raise ValueError("这份日志已经下载过了，直接在下方选择即可。")
        TRACES.mkdir(parents=True, exist_ok=True)
        tmp = TRACES / f"_dl_{uuid.uuid4().hex[:8]}.jsonl"
        try:
            urllib.request.urlretrieve(url, tmp)
        except Exception as e:
            tmp.unlink(missing_ok=True)
            raise ValueError(f"下载失败（需要能访问 raw.githubusercontent.com）：{e}")
        bs, note = detect_block_size(tmp)
        meta = register_trace(tmp, label, f"public:{name}", bs, note)
        tmp.unlink(missing_ok=True)
        return self._json({"trace": meta})

    def _upload(self):
        ctype = self.headers.get("Content-Type", "")
        if "multipart/form-data" not in ctype:
            raise ValueError("需要 multipart/form-data 上传")
        raw = self._body()
        msg = BytesParser(policy=policy.HTTP).parsebytes(b"Content-Type: " + ctype.encode() + b"\r\nMIME-Version: 1.0\r\n\r\n" + raw)
        fields, fname, fbytes = {}, None, None
        for part in msg.iter_parts():
            n = part.get_param("name", header="content-disposition")
            if part.get_filename():
                fname, fbytes = part.get_filename(), part.get_payload(decode=True)
            elif n:
                fields[n] = part.get_content().strip()
        if not fbytes:
            raise ValueError("没有收到文件（或文件是空的）")
        kind = fields.get("kind", "hash_ids")
        try:
            block = int(fields.get("block_size") or 0) or None
        except ValueError:
            raise ValueError("“每块 token 数”需要是整数")
        TRACES.mkdir(parents=True, exist_ok=True)
        raw_path = TRACES / f"_up_{uuid.uuid4().hex[:8]}"
        raw_path.write_bytes(fbytes)
        try:
            if fname and fname.endswith(".gz"):
                import gzip
                raw_path.write_bytes(gzip.decompress(fbytes))
            warnings, note = [], ""
            try:
                if kind == "hash_ids":
                    bs, note = detect_block_size(raw_path)
                    if block is None:
                        block = bs
                    trace_info(raw_path, block)                   # 提前校验：格式不对 / 缺块大小，这里就报错
                    meta = register_trace(raw_path, fname or "上传的日志", "upload", block, note)
                else:
                    conv, st, warnings = convert_upload(raw_path, kind, block or 64, fields.get("tokenizer") or "chars")
                    meta = register_trace(conv, fname or "转换的日志", f"convert:{kind}", block or 64,
                                          f"{summarize([json.loads(l) for l in conv.read_text(encoding='utf-8').splitlines()[:20000]])}")
                    conv.unlink(missing_ok=True)
            except Exception as e:
                raise ValueError(friendly_trace_error(e, kind)) from e
            return self._json({"trace": meta, "warnings": warnings})
        finally:
            raw_path.unlink(missing_ok=True)


def _sweep_budgets(value) -> list[float]:
    if isinstance(value, str):
        items = value.replace("，", ",").split(",")
    elif isinstance(value, (list, tuple)):
        items = list(value)
    else:
        items = []
    out = []
    for item in items:
        try:
            number = float(str(item).strip())
        except (TypeError, ValueError):
            continue
        if number > 0:
            out.append(number)
    return sorted(set(out))


def _sweep_cache_key(meta: dict, model_id: str, kv_precision: str, indexer_precision: str,
                     budgets: list[float], policies: list[str], warm: float) -> str:
    trace_path = TRACES / meta["file"]
    stat = trace_path.stat()
    raw = "|".join([
        "sweep2", str(sweep_parallel.PLAN_FORMAT), trace_path.name, str(stat.st_size), str(stat.st_mtime_ns),
        model_id, kv_precision or "-", indexer_precision or "-",
        ",".join(f"{g:g}" for g in budgets), ",".join(policies), f"w{warm:.4f}",
    ])
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:20]


def run_sweep_job(job_id: str, p: dict) -> None:
    job = JOBS[job_id]
    logs = job.setdefault("logs", [])
    started = time.time()
    phase = ["初始化"]

    def log(msg: str) -> None:
        with LOCK:
            logs.append({"t": time.strftime("%H:%M:%S"), "e": round(time.time() - started, 1), "m": msg})
            job["message"] = msg
        _safe_print(f"[sweep {job_id}] {time.strftime('%H:%M:%S')} {msg}")

    def upd(pct: float, msg: str | None = None) -> None:
        job["progress"] = round(min(100.0, max(0.0, pct)), 1)
        if msg:
            log(msg)

    def heartbeat() -> None:
        while not stop.wait(5):
            with LOCK:
                logs.append({"t": time.strftime("%H:%M:%S"), "e": round(time.time() - started, 1),
                             "m": f"…{phase[0]}仍在进行，已用 {int(time.time() - started)}s"})

    stop = threading.Event()
    threading.Thread(target=heartbeat, daemon=True).start()
    try:
        meta = next((m for m in list_traces() if m["id"] == p.get("trace")), None)
        if not meta:
            raise ValueError("找不到所选日志，请重新选择。")
        tfile = TRACES / meta["file"]
        data = load_models_data()
        model_id = p.get("model", "kimi-k3")
        model = models_by_id(data).get(model_id)
        if model is None:
            raise ValueError(f"未知模型 {model_id}")
        warm = float(p.get("warmupFraction", 0.5))
        budgets = _sweep_budgets(p.get("budgets"))
        if not budgets:
            raise ValueError("请至少填一个 KV 预算（GiB）。")
        policies = [x for x in (p.get("policies") or ["lru", "optimal"]) if x in ("fifo", "lru", "optimal")]
        if not policies:
            raise ValueError("请至少选一种淘汰策略。")
        kvp = p.get("kvPrecision") or ""
        idxp = p.get("indexerPrecision") or ""
        workers = int(p.get("workers") or min(6, max(2, (os.cpu_count() or 4) - 2)))
        key = _sweep_cache_key(meta, model_id, kvp, idxp, budgets, policies, warm)
        cache_path = DATA / "sweep-cache" / f"{key}.json"
        if cache_path.exists() and not p.get("force"):
            cached = json.loads(cache_path.read_text(encoding="utf-8"))
            job["result"] = cached["result"]
            job["status"] = "done"
            upd(100, f"命中结果缓存（{cached.get('created', '')}），直接返回")
            return

        phase[0] = "解析/建树"
        upd(2, f"开始：{meta['name']}（{meta['totalBlocks']:,} block，{meta['requests']:,} 请求）")
        plan_dir, plan_meta, _ = sweep_parallel.build_plan_cache(
            tfile, meta["blockSize"], warm, DATA / "plan-cache", log=log)
        accounting = max(1, int(p.get("estimateTokens") or plan_meta["average_input_tokens"]))
        cache_size = calculate_cache_size(
            model, tokens=accounting, precision=kvp or None, indexer_precision=idxp or None,
            block_size=plan_meta["block_size"], include_linear_attention_state=False, models_data=data)
        bpb = float(cache_size.bytes_per_block or cache_size.bytes_per_token * plan_meta["block_size"])
        capacities = [(g, cache_blocks_for_gib(g, bpb)) for g in budgets]
        tasks = [("ceiling", "ceiling", 0)]
        seen: set[tuple[str, int]] = set()
        for _g, cap in capacities:
            if cap <= 0:
                continue
            if plan_meta["unique_blocks"] and cap > plan_meta["unique_blocks"]:
                break
            for pol in policies:
                if (pol, cap) not in seen:
                    seen.add((pol, cap))
                    tasks.append(("policy", pol, cap))
        log(f"模型 {cache_size.model_label}：{bpb:,.0f} B/block，{len(tasks)} 个任务，{workers} 进程并行")
        results: dict[tuple[str, int], tuple[dict, str]] = {}
        ceiling = [None]
        done = [0]

        def on_done(task, res, mode):
            done[0] += 1
            kind, pol, cap = task
            if kind == "ceiling":
                ceiling[0] = res
                label = "ceiling"
            else:
                results[(pol, cap)] = (res, mode)
                label = f"{pol} @ {cap:,} blocks"
            upd(8 + 90 * done[0] / max(1, len(tasks)),
                f"[{done[0]}/{len(tasks)}] {label} → {100 * res['hitRate']:.1f}%（累计 {time.time() - started:.0f}s）")

        phase[0] = f"单层模拟（{len(tasks)} 个任务）"
        sweep_parallel.run_tasks(plan_dir, plan_meta, tasks, workers, on_done=on_done)

        points = []
        for g, cap in capacities:
            if plan_meta["unique_blocks"] and cap > plan_meta["unique_blocks"]:
                break
            point_results = {}
            underfilled = False
            for pol in policies:
                if cap <= 0:
                    rj = {"policy": pol, "cacheBlocks": cap, "warmupRequests": plan_meta["warmup_requests"],
                          "measurementStartRequest": plan_meta["warmup_requests"], "measurementMode": "fixed_window",
                          "hitTokens": 0, "totalTokens": plan_meta["total_measured_tokens"], "hitRate": 0.0}
                else:
                    rj, mode = results[(pol, cap)]
                    if mode == "underfilled_at_window":
                        underfilled = True
                rj = dict(rj)
                rj["idealPrefillSpeedup"] = throughput_from_hit_rate(rj["hitRate"])
                point_results[pol] = rj
            if underfilled:
                break
            points.append({"gib": g, "cacheBlocks": cap, "results": point_results})

        result = {
            "metadata": {
                "modelId": cache_size.model_id, "modelLabel": cache_size.model_label,
                "precision": cache_size.precision, "precisionLabel": cache_size.precision_label,
                "indexerPrecision": cache_size.indexer_precision, "indexerPrecisionLabel": cache_size.indexer_precision_label,
                "blockSize": plan_meta["block_size"], "bytesPerToken": cache_size.bytes_per_token,
                "bytesPerBlock": bpb, "estimateTokens": accounting,
                "requestCount": plan_meta["request_count"], "eventCount": plan_meta.get("event_count"),
                "uniqueBlocks": plan_meta["unique_blocks"], "backend": f"python-spawn x{workers}",
                "warmupFraction": warm, "warmupRequests": plan_meta["warmup_requests"],
                "measurementWindow": "last_50_percent_requests" if warm == 0.5 else f"last_{max(0.0, 1.0 - warm):.6f}_fraction_requests",
                "underfilledBudgetPolicy": "omit_budget_and_larger_points",
                "totalMeasuredTokens": plan_meta["total_measured_tokens"],
                "averageInputTokens": plan_meta["average_input_tokens"], "trace": meta["name"],
            },
            "hitRateCeiling": ceiling[0]["hitRate"], "ceiling": ceiling[0],
            "points": points, "policies": policies,
        }
        cache_path.parent.mkdir(parents=True, exist_ok=True)
        cache_path.write_text(json.dumps({"created": time.strftime("%Y-%m-%d %H:%M"), "key": key,
                                          "result": result}, ensure_ascii=False), encoding="utf-8")
        job["result"] = result
        job["status"] = "done"
        upd(100, f"完成：{len(points)} 个预算点，总用时 {time.time() - started:.0f}s（结果已缓存）")
    except Exception as e:
        job["status"] = "error"
        job["error"] = f"{type(e).__name__}: {e}"
        job["trace"] = traceback.format_exc()
        log(f"失败：{type(e).__name__}: {e}")
        _safe_print(traceback.format_exc())
    finally:
        stop.set()


def main() -> int:
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    ap = argparse.ArgumentParser(description="K3 + 3FS 缓存模拟器（本地网页 + 后端）")
    ap.add_argument("--port", type=int, default=8765)
    ap.add_argument("--host", default="127.0.0.1", help="默认只允许本机访问。要给别的机器用，改成 0.0.0.0（该页面没有登录，仅限内网）")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    TRACES.mkdir(parents=True, exist_ok=True)
    try:
        srv = ThreadingHTTPServer((a.host, a.port), H)
    except OSError as e:
        print(f"端口 {a.port} 打不开：{e}\n换一个：python webapp.py --port 8800")
        return 1
    url = f"http://{'127.0.0.1' if a.host in ('0.0.0.0', '') else a.host}:{a.port}"
    print(f"已启动：{url}    （按 Ctrl+C 停止）")
    if a.host == "0.0.0.0":
        print("注意：监听了所有网卡，页面没有登录保护，请只在可信内网使用。")
    if not a.no_open:
        threading.Timer(0.6, lambda: webbrowser.open(url)).start()
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n已停止")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
