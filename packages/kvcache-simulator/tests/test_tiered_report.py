"""The HTML report must be built from real simulate_tiered output and stay consistent with it."""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from kvcache_sim.tiered_report import build_report_data, run_report


def _write_trace(path: Path) -> None:
    rows = []
    sysp = [1, 2, 3, 4]
    nid = 100
    for s in range(30):
        ctx = list(sysp)
        for t in range(4):
            ctx = ctx + [nid, nid + 1]; nid += 2
            rows.append({"block_size": 64, "hash_ids": list(ctx), "input_length": len(ctx) * 64})
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")


def _args(trace: Path, out: Path, **over):
    base = dict(trace=str(trace), model="kimi-k3", kv_precision=None, state_precision=None, block_size=None,
                l2_gib=0.05, l2_state_gib=1.0, l3_gib=[0.05, 0.5, 4.0], l3_state_gib=None,
                write_policy="write_through", checkpoints_level=2, checkpoint_interval=256,
                max_states_per_path=1, prefetch_threshold=256, protect_prefix=False, max_records=0,
                timeline_l3_gib=None, output=str(out))
    base.update(over)
    return argparse.Namespace(**base)


class ReportTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.trace = self.dir / "t.jsonl"
        _write_trace(self.trace)

    def tearDown(self):
        self.tmp.cleanup()

    def test_concurrent_scan_panel(self):
        # --concurrent-scan: the smallest value is the main config, and every listed concurrency
        # gets a comparison series aligned with the main scan's 3FS sizes.
        d = build_report_data(_args(self.trace, self.dir / "o.html", concurrent_scan="1,16"))
        self.assertEqual(d["meta"]["concurrentList"], [1, 16])
        self.assertEqual(d["meta"]["concurrentRequests"], 1)
        self.assertEqual([se["conc"] for se in d["conc"]], [1, 16])
        for se in d["conc"]:
            self.assertEqual([p["l3Gib"] for p in se["points"]], [p["l3Gib"] for p in d["scan"]])
            for p in se["points"]:
                self.assertLessEqual(p["gpu"], p["hit"] + 1e-9)
                self.assertGreaterEqual(p["read"], 0)
        main = d["conc"][0]["points"]
        for m, s in zip(main, d["scan"]):
            self.assertAlmostEqual(m["hit"], s["hitRate"])          # main series == the scan, not a rerun

    def test_report_data_is_internally_consistent(self):
        d = build_report_data(_args(self.trace, self.dir / "o.html"))
        self.assertEqual([r["l3Gib"] for r in d["scan"]], [0.05, 0.5, 4.0])
        for r in d["scan"]:
            self.assertEqual(r["l2_tokens"] + r["l3_tokens"], r["hit_tokens"])
            self.assertEqual(r["hit_tokens"] + r["wasted_kv_tokens"], r["kv_hit_tokens"])
        # every timeline sums to the scan row for the same size (timeline recording must not change results)
        for r in d["scan"]:
            tl = d["timelines"][f"{r['l3Gib']:g}"]
            hit = sum(h for h, m in zip(tl["hit"], tl["measured"]) if m)
            self.assertEqual(hit, r["hit_tokens"], r["l3Gib"])
            self.assertEqual(len(tl["r"]), d["meta"]["requests"])

    def test_html_is_self_contained_and_data_roundtrips(self):
        out = self.dir / "o.html"
        run_report(_args(self.trace, out))
        html = out.read_text(encoding="utf-8")
        self.assertNotIn("/*__DATA__*/", html)
        self.assertNotIn("http://", html.replace("http://www.w3.org", ""))      # no external resources
        self.assertNotIn("https://", html)
        blob = re.search(r"const DATA = (\{.*?\});\s*\"use strict\"", html, re.S).group(1)
        d = json.loads(blob)
        self.assertEqual(d["meta"]["model"], "kimi-k3")
        self.assertGreater(d["meta"]["stateBytes"], 100 * 2**20)              # K3 state is hundreds of MiB

    def test_timeline_size_outside_scan_still_works(self):
        d = build_report_data(_args(self.trace, self.dir / "o.html", timeline_l3_gib=1.0))
        self.assertIn("1", d["timelines"])
        self.assertEqual(d["meta"]["timelineL3Gib"], "1")


if __name__ == "__main__":
    unittest.main()
