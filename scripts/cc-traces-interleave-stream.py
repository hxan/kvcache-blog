#!/usr/bin/env python3
"""Stream-merge CC/Weka sessions by their relative t, without buffering the corpus.

Pass 1: one temp JSONL per session (requests sorted by t, local hash ids).
Pass 2: k-way merge on t, writing namespaced flat rows in arrival order.

Memory stays around one request per session; the 107M-block corpus never sits
in Python lists all at once.
"""
from __future__ import annotations

import argparse
import gzip
import heapq
import json
import shutil
import tempfile
from pathlib import Path


def iter_leaves(records, depth=0):
    for record in records or []:
        if not isinstance(record, dict):
            continue
        if isinstance(record.get("hash_ids"), list) and record["hash_ids"]:
            yield record
        nested = record.get("requests")
        if isinstance(nested, list) and nested and depth < 32:
            yield from iter_leaves(nested, depth + 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("input", type=Path)
    ap.add_argument("-o", "--output", type=Path, required=True)
    ap.add_argument("--stride", type=int, default=1)
    ap.add_argument("--max-events", type=int, default=0)
    args = ap.parse_args()

    tmp = Path(tempfile.mkdtemp(prefix="cc-interleave-"))
    files: list[Path] = []
    max_ids: list[int] = []
    bases: list[int] = []
    total_events = 0
    converted = 0
    try:
        with args.input.open("r", encoding="utf-8", errors="replace") as src:
            for line_no, line in enumerate(src, 1):
                line = line.strip()
                if not line:
                    continue
                session = json.loads(line)
                idx = line_no - 1
                if idx % max(1, args.stride) != 0:
                    continue
                if args.max_events and total_events >= args.max_events:
                    break
                rows = []
                max_id = -1
                events = 0
                for record in iter_leaves(session.get("requests")):
                    ids = [int(v) for v in record["hash_ids"]]
                    inp = int(record.get("in", 0) or 0)
                    if inp <= 0 or not ids:
                        continue
                    t = float(record.get("t", 0) or 0)
                    out = max(0, int(record.get("out", 0) or 0))
                    rows.append((t, inp, out, ids))
                    events += len(ids)
                    max_id = max(max_id, max(ids))
                if not rows:
                    continue
                rows.sort(key=lambda r: r[0])
                fn = tmp / f"{converted}.jsonl"
                with fn.open("w", encoding="utf-8") as fh:
                    for t, inp, out, ids in rows:
                        fh.write(json.dumps({"t": t, "i": inp, "o": out, "h": ids}, separators=(",", ":")) + "\n")
                files.append(fn)
                max_ids.append(max_id)
                bases.append(0)
                total_events += events
                converted += 1
                if converted % 50 == 0:
                    print(f"[pass1] {converted} sessions, {total_events:,} blocks", flush=True)

        # namespacing bases
        cur = 0
        for i, max_id in enumerate(max_ids):
            bases[i] = cur
            cur += max_id + 1

        handles = []
        heap = []
        for i, fn in enumerate(files):
            fh = fn.open("r", encoding="utf-8")
            handles.append(fh)
            line = fh.readline()
            if line:
                rec = json.loads(line)
                heapq.heappush(heap, (rec["t"], i, 0, rec))
        opener = gzip.open if args.output.suffix == ".gz" else open
        written = 0
        with opener(args.output, "wt", encoding="utf-8") as dst:
            while heap:
                t, i, seq, rec = heapq.heappop(heap)
                ids = [bases[i] + v for v in rec["h"]]
                dst.write(json.dumps({"timestamp": t, "input_length": rec["i"], "output_length": rec["o"],
                                      "block_size": 64, "hash_ids": ids}, separators=(",", ":")) + "\n")
                written += 1
                line = handles[i].readline()
                if line:
                    nxt = json.loads(line)
                    heapq.heappush(heap, (nxt["t"], i, seq + 1, nxt))
                if written % 5000 == 0:
                    print(f"[pass2] {written:,} requests", flush=True)
        for fh in handles:
            fh.close()
        print(json.dumps({"sessions": converted, "requests": written, "blocks": total_events,
                          "bytes": args.output.stat().st_size}, indent=2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
