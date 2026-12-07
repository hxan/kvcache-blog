"""`kvcache-simulator make-trace`: turn the logs you ALREADY have into the JSONL the simulator reads.

You do not need to collect anything new if one of these exists:

  sglang-log   SGLang `--log-requests --log-requests-level 3 --log-requests-format json [--log-requests-target DIR]`
               Needs the full prompt (level 3).  Level 2 truncates at 2048 chars and is rejected.
  openai-chat  A file with one chat request per line:  {"messages":[{"role":..,"content":..}], "timestamp":..}
               or any file with {"prompt": "..."} / {"text": "..."} per line.
  text         One prompt per line (plain text), timestamps = line number.
  tokens       {"input_ids":[...]} per line, e.g. already tokenised data.

How hash_ids are made (this is the part that matters):
  The prompt is turned into tokens, cut into blocks of --block-size tokens, and each block's id is a hash of
  (previous block id, this block's tokens).  Two prompts that start the same therefore get the same leading ids,
  and the id of a block depends on everything before it -- exactly the "chained hash" HiCache uses for its keys
  (sglang/srt/mem_cache/utils.py get_hash_str with prior_hash).

Tokenisation:
  * `--tokenizer PATH`  uses `transformers` (e.g. your Kimi-K3 folder).  Exact for that model.
  * `--tokenizer chars` (default when transformers is missing) uses ~4 characters per token.  The SHARING structure
    is still correct (same prefix text -> same ids) but token COUNTS are approximate; say so in any conclusion.
Only the prefix structure and the lengths matter to the simulator, never the text itself.
"""
from __future__ import annotations

import argparse
import gzip
import hashlib
import json
from pathlib import Path
import sys
from typing import Iterable, Iterator


# ---------------------------------------------------------------- tokenizers
class CharTokenizer:
    """~4 characters per token.  Deterministic, dependency-free, approximate counts."""
    name = "chars(~4/token)"
    exact = False

    def __init__(self, chars_per_token: int = 4):
        self.n = chars_per_token

    def encode(self, text: str) -> list[int]:
        b = text.encode("utf-8", errors="replace")
        # one pseudo-token per n BYTES of text; the value is the hash of those bytes so equal text -> equal tokens
        return [int.from_bytes(hashlib.blake2b(b[i:i + self.n], digest_size=4).digest(), "little")
                for i in range(0, len(b), self.n)]


class HFTokenizer:
    exact = True

    def __init__(self, path: str):
        from transformers import AutoTokenizer          # imported lazily; the package itself does not need it
        self.tok = AutoTokenizer.from_pretrained(path, trust_remote_code=True)
        self.name = f"hf:{path}"

    def encode(self, text: str) -> list[int]:
        return list(self.tok.encode(text, add_special_tokens=False))


def make_tokenizer(spec: str):
    if spec == "chars":
        return CharTokenizer()
    return HFTokenizer(spec)


# -------------------------------------------------------------- id chaining
def chain_ids(tokens: list[int], block: int, salt: str = "") -> list[str]:
    """Chained block ids: id_i = H(id_{i-1} || tokens of block i).  A partial last block still gets an id."""
    ids, prev = [], salt.encode()
    for i in range(0, len(tokens), block):
        h = hashlib.blake2b(prev, digest_size=8)
        h.update(b"|" + ",".join(map(str, tokens[i:i + block])).encode())
        prev = h.digest()
        ids.append(h.hexdigest())
    return ids


# --------------------------------------------------------------- input forms
def _open(path: str):
    p = Path(path)
    if p.suffix == ".gz":
        return gzip.open(p, "rt", encoding="utf-8", errors="replace")
    return p.open("r", encoding="utf-8", errors="replace")


def _chat_to_text(messages: list[dict]) -> str:
    out = []
    for m in messages:
        c = m.get("content", "")
        if isinstance(c, list):                                   # OpenAI "parts" form
            c = "".join(p.get("text", "") for p in c if isinstance(p, dict))
        out.append(f"<{m.get('role', 'user')}>{c}")
    return "\n".join(out)


def read_sglang_log(path: str) -> Iterator[dict]:
    """Yield {"timestamp": iso-str, "input_ids": [...] | None, "text": str | None, "truncated": bool}.

    The JSON log lines look like:  [2025-.. ..:..:..] {"timestamp": "...", "event": "request.received", "rid": ..., "obj": {...}}
    (a "[asctime] " prefix is added by the file/stdout handler, so it is stripped first).
    """
    seen_received = 0
    with _open(path) as fh:
        for line in fh:
            line = line.strip()
            i = line.find("{")
            if i < 0:
                continue
            try:
                rec = json.loads(line[i:])
            except json.JSONDecodeError:
                continue
            if rec.get("event") != "request.received":        # one row per request; ignore finished / openai echo
                continue
            obj = rec.get("obj") or {}
            ids = obj.get("input_ids")
            text = obj.get("text")
            if isinstance(ids, list) and ids and isinstance(ids[0], list):
                ids = ids[0]                                    # batched request: take the first (rare)
            if isinstance(text, list):
                text = text[0] if text else None
            seen_received += 1
            yield {"timestamp": rec.get("timestamp"), "input_ids": ids, "text": text,
                   "rid": rec.get("rid"), "truncated": _looks_truncated(ids, text)}
    if seen_received == 0:
        raise ValueError("no 'request.received' events found. Start SGLang with "
                         "--log-requests --log-requests-level 3 --log-requests-format json")


def _looks_truncated(ids, text) -> bool:
    """Mirror request_logger._transform_data_for_logging exactly.

    level 2 (max_length 2048): a str longer than 2048 chars becomes  head(1024) + "..." + tail(1024);
    a list longer than 2048 items becomes  head(1024) + ["..."] + tail(1024)  -- a literal "..." element.
    level 3 (max_length 2**30): nothing is cut.  A prompt that was never long is indistinguishable and is fine.
    """
    if isinstance(ids, list) and any(x == "..." for x in ids if isinstance(x, str)):
        return True
    if isinstance(text, str) and len(text) == 2048 + 3 and text[1024:1027] == "...":
        return True
    return False


def read_openai_chat(path: str) -> Iterator[dict]:
    with _open(path) as fh:
        for n, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                continue
            body = rec.get("body", rec)                           # OpenAI batch files wrap the request in "body"
            if isinstance(body.get("messages"), list):
                text = _chat_to_text(body["messages"])
            else:
                text = body.get("prompt") or body.get("text") or body.get("input")
                if isinstance(text, list):
                    text = "\n".join(map(str, text))
            if not text:
                continue
            yield {"timestamp": rec.get("timestamp") or rec.get("created") or n, "input_ids": None,
                   "text": text, "truncated": False}


def read_text_lines(path: str) -> Iterator[dict]:
    with _open(path) as fh:
        for n, line in enumerate(fh):
            if line.strip():
                yield {"timestamp": n, "input_ids": None, "text": line.rstrip("\n"), "truncated": False}


def read_tokens(path: str) -> Iterator[dict]:
    with _open(path) as fh:
        for n, line in enumerate(fh):
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            ids = rec.get("input_ids") or rec.get("tokens")
            if ids:
                yield {"timestamp": rec.get("timestamp", n), "input_ids": ids, "text": None, "truncated": False}


READERS = {"sglang-log": read_sglang_log, "openai-chat": read_openai_chat, "text": read_text_lines, "tokens": read_tokens}


# ---------------------------------------------------------------- conversion
def convert(rows: Iterable[dict], *, block: int, tokenizer, namespace: str = "", max_requests: int = 0,
            drop_truncated: bool = True) -> tuple[list[dict], dict]:
    out, stats = [], {"read": 0, "kept": 0, "truncated_dropped": 0, "empty": 0, "used_input_ids": 0, "tokenized": 0}
    for r in rows:
        stats["read"] += 1
        if r.get("truncated") and drop_truncated:
            stats["truncated_dropped"] += 1
            continue
        ids = r.get("input_ids")
        if isinstance(ids, list) and ids and all(isinstance(x, int) for x in ids):
            toks = ids; stats["used_input_ids"] += 1
        elif r.get("text"):
            toks = tokenizer.encode(r["text"]); stats["tokenized"] += 1
        else:
            stats["empty"] += 1
            continue
        if not toks:
            stats["empty"] += 1
            continue
        out.append({"timestamp": r["timestamp"], "input_length": len(toks),
                    "block_size": block, "hash_ids": chain_ids(toks, block, namespace)})
        stats["kept"] += 1
        if max_requests and stats["kept"] >= max_requests:
            break
    return out, stats


def _to_ms(ts) -> float | None:
    if isinstance(ts, (int, float)):
        return float(ts)
    if isinstance(ts, str):
        from datetime import datetime
        try:
            return datetime.fromisoformat(ts).timestamp() * 1000
        except ValueError:
            return None
    return None


def order_by_time(rows: list[dict]) -> list[dict]:
    """The simulator replays in FILE order and ignores timestamps, so sort here once."""
    keyed = [(_to_ms(r["timestamp"]), i, r) for i, r in enumerate(rows)]
    if any(k is None for k, _, _ in keyed):
        return rows                                                # unknown format: keep file order
    keyed.sort(key=lambda t: (t[0], t[1]))
    t0 = keyed[0][0] if keyed else 0
    out = []
    for k, _, r in keyed:
        r = dict(r); r["timestamp"] = int(k - t0)
        out.append(r)
    return out


def summarize(rows: list[dict]) -> str:
    if not rows:
        return "no requests"
    L = [r["input_length"] for r in rows]
    ids = [h for r in rows for h in r["hash_ids"]]
    uniq = len(set(ids))
    reuse = 1 - uniq / len(ids)
    L.sort()
    return (f"{len(rows):,} requests | input tokens mean {sum(L)/len(L):,.0f}, median {L[len(L)//2]:,}, max {L[-1]:,} | "
            f"{len(ids):,} blocks, {uniq:,} unique -> {reuse:.1%} of blocks repeat an earlier one")


# ------------------------------------------------------------------- CLI
def add_make_trace_parser(subparsers) -> None:
    p = subparsers.add_parser("make-trace", help="Convert existing logs (SGLang request log, chat JSONL, text) into a simulator trace",
                              description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--input", "-i", required=True, nargs="+", help="one or more log files (.log/.jsonl, optionally .gz)")
    p.add_argument("--format", choices=list(READERS), required=True, help="what the input files are")
    p.add_argument("--block-size", type=int, default=64, help="tokens per block; match your serving page size (default 64)")
    p.add_argument("--tokenizer", default="chars", help="'chars' (approximate) or a HF tokenizer folder, e.g. C:\\...\\Kimi-K3")
    p.add_argument("--namespace", default="", help="salt mixed into every id; use different values to keep tenants apart")
    p.add_argument("--max-requests", type=int, default=0)
    p.add_argument("--keep-truncated", action="store_true", help="keep rows whose prompt looks truncated (NOT recommended)")
    p.add_argument("--output", "-o", required=True)
    p.set_defaults(func=run_make_trace)


def run_make_trace(args: argparse.Namespace) -> int:
    tok = make_tokenizer(args.tokenizer)
    reader = READERS[args.format]
    def all_rows():
        for path in args.input:
            yield from reader(path)
    rows, st = convert(all_rows(), block=args.block_size, tokenizer=tok, namespace=args.namespace,
                       max_requests=args.max_requests, drop_truncated=not args.keep_truncated)
    rows = order_by_time(rows)
    with open(args.output, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    print(f"wrote {args.output}", file=sys.stderr)
    print(f"  read {st['read']:,} | kept {st['kept']:,} | used logged input_ids {st['used_input_ids']:,} | "
          f"tokenised from text {st['tokenized']:,} | empty {st['empty']:,} | truncated-dropped {st['truncated_dropped']:,}", file=sys.stderr)
    print(f"  {summarize(rows)}", file=sys.stderr)
    if st["truncated_dropped"]:
        print("  WARNING: some prompts were truncated in the log (log-requests-level 2). They were dropped. "
              "Re-collect with --log-requests-level 3.", file=sys.stderr)
    if st["tokenized"] and not getattr(tok, "exact", False):
        print(f"  NOTE: token counts are approximate ({tok.name}). Sharing structure is right; absolute sizes are not. "
              f"Pass --tokenizer <model folder> for exact counts.", file=sys.stderr)
    if st["kept"] == 0:
        print("  ERROR: nothing usable was produced.", file=sys.stderr)
        return 1
    return 0
