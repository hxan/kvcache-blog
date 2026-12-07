#!/usr/bin/env python3
"""Convert SemiAnalysis CC/Weka session traces into flat kvcache-simulator JSONL.

Input (one JSON object per line, as in
`cc-traces-weka-062126-256k/traces.jsonl`):

    {"id": "...", "block_size": 64, "hash_id_scope": "local",
     "requests": [
        {"t": 0.0, "in": 640, "out": 20, "hash_ids": [0, 1, ...]},
        {"t": 10.0, "type": "subagent", "requests": [ {...inner leaf...} ]}
     ]}

Output (one request per line, what `kvcache-simulator run/tiered` expects):

    {"timestamp": 0.0, "input_length": 640, "output_length": 20,
     "block_size": 64, "hash_ids": [0, 1, ...]}

Why the namespace remap: the source declares `hash_id_scope: local`, so block
id 17 in session A has nothing to do with block id 17 in session B. Each
session's ids are shifted into their own numeric range so the simulator never
invents cross-session prefix hits.

Requests are replayed in file order, so the writer sorts each session's leaves
by `t` and keeps sessions in source order (or the selected subset order).
"""
from __future__ import annotations

import argparse
import gzip
import json
import sys
import time
from pathlib import Path


def iter_leaves(records, depth=0):
    """Yield leaf request dicts that carry hash_ids, including nested groups."""
    for record in records or []:
        if not isinstance(record, dict):
            continue
        hash_ids = record.get("hash_ids")
        if isinstance(hash_ids, list) and hash_ids:
            yield record
        nested = record.get("requests")
        if isinstance(nested, list) and nested and depth < 32:
            yield from iter_leaves(nested, depth + 1)


def to_int_id(value):
    if isinstance(value, bool):
        raise ValueError("boolean hash id")
    if isinstance(value, int):
        return value
    if isinstance(value, str):
        return int(value, 10)
    raise ValueError(f"unsupported hash id type: {type(value).__name__}")


def parse_args(argv):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("input", type=Path, help="session JSONL (one session per line)")
    parser.add_argument("-o", "--output", type=Path, help="output .jsonl or .jsonl.gz (default: <input>.flat.jsonl.gz)")
    parser.add_argument("--block-size", type=int, default=None, help="fallback when a session omits block_size")
    parser.add_argument("--limit-sessions", type=int, default=0, help="convert at most N sessions")
    parser.add_argument("--stride", type=int, default=1, help="take every Nth session (for a representative sample)")
    parser.add_argument("--session-start", type=int, default=0, help="0-based source line offset to start from")
    parser.add_argument("--max-events", type=int, default=0, help="stop after this many blocks (whole sessions; the crossing session is kept)")
    parser.add_argument("--id-mode", choices=["offset", "string", "none"], default="offset",
                        help="offset: per-session integer namespace (default, compact); string: session:id; none: keep source ids (single session only)")
    parser.add_argument("--timestamp-gap", type=float, default=1.0, help="seconds inserted between sessions so timestamps stay monotonic")
    parser.add_argument("--no-timestamp-offset", action="store_true", help="keep source t values (only safe for one session)")
    parser.add_argument("--interleave", action="store_true",
                        help="merge sessions by their relative t so they replay concurrently (needs buffering)")
    parser.add_argument("--index-out", type=Path, help="optional CSV index of the converted sessions")
    parser.add_argument("--meta-out", type=Path, help="optional JSON metadata path")
    parser.add_argument("--quiet", action="store_true")
    return parser.parse_args(argv)


def main(argv=None):
    args = parse_args(argv or sys.argv[1:])
    source = args.input
    output = args.output or source.with_suffix(source.suffix + ".flat.jsonl.gz")
    started_at = time.time()

    opener = gzip.open if output.suffix == ".gz" else open
    total_requests = 0
    total_events = 0
    total_input_tokens = 0
    total_output_tokens = 0
    converted_sessions = 0
    source_sessions = 0
    skipped_requests = 0
    block_sizes = set()
    unique_blocks_total = 0
    global_offset = 0
    timestamp_cursor = 0.0
    pending: list[tuple] = []
    index_rows = []

    index_handle = args.index_out.open("w", encoding="utf-8") if args.index_out else None
    if index_handle:
        index_handle.write("line,session_id,requests,blocks,unique_blocks,input_tokens,t_min,t_max\n")

    with source.open("r", encoding="utf-8", errors="replace") as src, opener(output, "wt", encoding="utf-8") as dst:
        for line_no, line in enumerate(src, 1):
            line = line.strip()
            if not line:
                continue
            session = json.loads(line)
            source_sessions += 1
            if source_sessions - 1 < args.session_start:
                continue
            if (source_sessions - 1 - args.session_start) % max(1, args.stride) != 0:
                continue
            if args.limit_sessions and converted_sessions >= args.limit_sessions:
                break
            if args.max_events and total_events >= args.max_events:
                break

            session_id = str(session.get("id") or f"line{line_no}")
            block_size = session.get("block_size")
            if block_size is None:
                block_size = args.block_size
            if block_size is None:
                raise SystemExit(f"session {session_id} has no block_size and --block-size was not given")
            block_size = int(block_size)
            if block_size <= 0:
                raise SystemExit(f"session {session_id} has invalid block_size {block_size}")

            leaves = list(iter_leaves(session.get("requests")))
            if not leaves:
                continue
            rows = []
            max_local_id = -1
            seen_ids = set()
            session_events = 0
            session_input = 0
            session_output = 0
            for seq, record in enumerate(leaves):
                try:
                    hash_ids = [to_int_id(value) for value in record.get("hash_ids") or []]
                except (TypeError, ValueError):
                    skipped_requests += 1
                    continue
                input_length = int(record.get("in", record.get("input_length", 0)) or 0)
                if input_length <= 0 or not hash_ids:
                    skipped_requests += 1
                    continue
                output_length = max(0, int(record.get("out", record.get("output_length", 0)) or 0))
                stamp = float(record.get("t", record.get("timestamp", 0)) or 0)
                rows.append((stamp, seq, input_length, output_length, hash_ids))
                session_events += len(hash_ids)
                session_input += input_length
                session_output += output_length
                for value in hash_ids:
                    if value > max_local_id:
                        max_local_id = value
                    seen_ids.add(value)
            if not rows:
                continue

            rows.sort(key=lambda row: (row[0], row[1]))
            t_min = min(row[0] for row in rows)
            t_max = max(row[0] for row in rows)
            base_t = 0.0 if (args.no_timestamp_offset or args.interleave) else timestamp_cursor - t_min
            namespace_base = global_offset if args.id_mode == "offset" else 0

            session_seq = converted_sessions
            for stamp, _seq, input_length, output_length, hash_ids in rows:
                if args.id_mode == "offset":
                    out_ids = [namespace_base + value for value in hash_ids]
                elif args.id_mode == "string":
                    out_ids = [f"{session_id}:{value}" for value in hash_ids]
                else:
                    out_ids = hash_ids
                record = {
                    "timestamp": round(base_t + stamp, 3),
                    "input_length": input_length,
                    "output_length": output_length,
                    "block_size": block_size,
                    "hash_ids": out_ids,
                }
                if args.interleave:
                    pending.append((record["timestamp"], session_seq, _seq, record))
                else:
                    dst.write(json.dumps(record, separators=(",", ":")))
                    dst.write("\n")

            if args.id_mode == "offset":
                global_offset += max_local_id + 1
            if not args.no_timestamp_offset:
                timestamp_cursor = base_t + t_max + args.timestamp_gap

            total_requests += len(rows)
            total_events += session_events
            total_input_tokens += session_input
            total_output_tokens += session_output
            unique_blocks_total += len(seen_ids)
            block_sizes.add(block_size)
            converted_sessions += 1
            index_rows.append((line_no, session_id, len(rows), session_events, len(seen_ids), session_input, t_min, t_max))
            if index_handle:
                index_handle.write(f"{line_no},{session_id},{len(rows)},{session_events},{len(seen_ids)},{session_input},{t_min:.3f},{t_max:.3f}\n")
            if not args.quiet and converted_sessions % 25 == 0:
                print(f"[convert] {converted_sessions} sessions, {total_requests} requests, {total_events} blocks", file=sys.stderr)

        if args.interleave and pending:
            pending.sort(key=lambda item: (item[0], item[1], item[2]))
            for _t, _ss, _q, record in pending:
                dst.write(json.dumps(record, separators=(",", ":")))
                dst.write("\n")

    if index_handle:
        index_handle.close()

    elapsed = time.time() - started_at
    meta = {
        "source_file": str(source),
        "output_file": str(output),
        "source_sessions": source_sessions,
        "converted_sessions": converted_sessions,
        "requests": total_requests,
        "blocks": total_events,
        "uniqueBlocks": unique_blocks_total,
        "input_tokens": total_input_tokens,
        "output_tokens": total_output_tokens,
        "block_sizes": sorted(block_sizes),
        "skipped_requests": skipped_requests,
        "id_mode": args.id_mode,
        "stride": args.stride,
        "session_start": args.session_start,
        "max_events": args.max_events,
        "elapsed_seconds": round(elapsed, 1),
        "output_bytes": output.stat().st_size if output.exists() else 0,
        "created": time.strftime("%Y-%m-%d %H:%M:%S"),
        "note": "Flat request stream converted from SemiAnalysis CC/Weka sessions; hash ids are namespaced per session.",
    }
    if args.meta_out:
        args.meta_out.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(meta, indent=2, ensure_ascii=False))
    if not total_requests:
        raise SystemExit("no requests converted")


if __name__ == "__main__":
    main()
