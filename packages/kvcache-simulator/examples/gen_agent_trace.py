"""Synthetic agent-style trace for the tiered (host + 3FS) demo.  Deterministic.

Why a new trace: the earlier demo had short requests (<=40 pages).  Kimi K3 targets long agentic
sessions, so this one has:
  * a few shared system prompts (every session starts with one of them)
  * long multi-turn sessions where each turn extends the previous context by a small amount
    (the ">95% shared with the previous turn" pattern described in the K3 day-0 blog)
  * sessions interleaved in time, so the cache sees pressure and returning sessions are far apart
  * a stream of one-shot long documents that pollute the cache and are never reused
  * some sessions branch (retry / tool-call fork) from an earlier point of their own history

Block size 64 tokens.  Every number below is a knob; the output is a plain JSONL accepted by the CLI.
This is SYNTHETIC: replace it with your own trace for real capacity planning.
"""
import json
import random
import sys


def gen(seed=11, sessions=140, block=64):
    rnd = random.Random(seed)
    nid = [10_000]

    def new(n):
        out = list(range(nid[0], nid[0] + n)); nid[0] += n; return out

    systems = [new(40), new(40), new(70)]          # 2.5k / 2.5k / 4.5k tokens
    events = []                                    # (time, hash_ids)
    horizon = 4000
    for _ in range(sessions):
        sys_p = systems[rnd.choices([0, 1, 2], [5, 3, 2])[0]]
        ctx = list(sys_p)
        t = rnd.randint(0, horizon // 2)
        turns = rnd.choice([3, 4, 6, 8, 10, 14])
        history = []
        for k in range(turns):
            user = new(rnd.randint(1, 4))
            events.append((t, ctx + user))
            reply = new(rnd.randint(1, 6))
            history.append(len(ctx))
            ctx = ctx + user + reply
            if k >= 2 and rnd.random() < 0.12:     # retry: branch from an earlier turn of this session
                cut = rnd.choice(history[:-1])
                ctx = ctx[:cut]
            t += rnd.randint(30, 400)
    for _ in range(sessions // 2):                 # one-shot long documents (cache pollution)
        events.append((rnd.randint(0, horizon), new(rnd.randint(60, 220))))
    events.sort(key=lambda e: e[0])
    rows = []
    for _, ids in events:
        n = len(ids)
        rows.append({"block_size": block, "hash_ids": ids,
                     "input_length": (n - 1) * block + rnd.randint(8, block)})
    return rows


if __name__ == "__main__":
    out = sys.argv[1] if len(sys.argv) > 1 else "agent_trace.jsonl"
    rows = gen()
    with open(out, "w", encoding="utf-8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, separators=(",", ":")) + "\n")
    toks = sum(r["input_length"] for r in rows)
    print(f"{len(rows)} requests, {sum(len(r['hash_ids']) for r in rows)} blocks, "
          f"avg input {toks/len(rows):,.0f} tokens -> {out}")
