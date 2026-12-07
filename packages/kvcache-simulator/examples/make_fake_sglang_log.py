"""Write a fake SGLang request log in the EXACT shape request_logger/log_json produce, so the whole
pipeline (make-trace -> tiered-report) can be exercised without a GPU.  Replace with your real log."""
import json, random, sys
from datetime import datetime, timedelta

rnd = random.Random(3)
SYSTEMS = ["You are a coding agent. Follow the repository conventions and think step by step. " * 30,
           "You are a customer support assistant for a payments company. Be concise and polite. " * 30]
WORDS = "alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau".split()

def sentence(n):
    return " ".join(rnd.choice(WORDS) for _ in range(n)) + ". "

lines, t0 = [], datetime(2026, 11, 27, 9, 0, 0)
clock = 0.0
for s in range(120):
    ctx = rnd.choice(SYSTEMS)
    clock += rnd.uniform(0.5, 6)
    t = clock
    for turn in range(rnd.choice([2, 3, 5, 8, 12])):
        ctx += "\nUser: " + sentence(rnd.randint(20, 90))
        rec = {"timestamp": (t0 + timedelta(seconds=t)).isoformat(), "event": "request.received", "rid": f"s{s}t{turn}",
               "obj": {"rid": f"s{s}t{turn}", "text": ctx, "input_ids": None, "sampling_params": {"max_new_tokens": 200}}}
        lines.append((t, f"[{(t0 + timedelta(seconds=t)).strftime('%Y-%m-%d %H:%M:%S')}] " + json.dumps(rec, ensure_ascii=False)))
        ctx += "\nAssistant: " + sentence(rnd.randint(20, 120))
        t += rnd.uniform(20, 240)
for _ in range(60):                                   # one-off long documents
    t = rnd.uniform(0, clock + 600)
    doc = sentence(rnd.randint(1500, 4000))
    rec = {"timestamp": (t0 + timedelta(seconds=t)).isoformat(), "event": "request.received", "rid": f"doc{_}",
           "obj": {"text": doc, "input_ids": None}}
    lines.append((t, f"[{(t0 + timedelta(seconds=t)).strftime('%Y-%m-%d %H:%M:%S')}] " + json.dumps(rec, ensure_ascii=False)))
lines.sort(key=lambda x: x[0] + rnd.random() * 1e-6)   # the real file is in arrival order already
out = sys.argv[1] if len(sys.argv) > 1 else "fake_sglang_requests.log"
with open(out, "w", encoding="utf-8", newline="\n") as f:
    for _, l in lines:
        f.write(l + "\n")
print(f"{len(lines)} request.received lines -> {out}")
