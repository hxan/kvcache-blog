"""Mutation check of the JS engine: break it on purpose, the page's self-check MUST report failures.
If a mutation survives, the 40 reference cases are not strong enough and the engine port is unverified there."""
import json, re, subprocess, sys, pathlib, tempfile
sys.path.insert(0, "tools")
import build_tiered_lab as B

app = (B.HERE / "tiered_lab.app.js").read_text(encoding="utf-8")
tpl = (B.HERE / "tiered_lab.template.html").read_text(encoding="utf-8")
data = {"models": {}, "refCases": B.reference_cases(), "samples": {}}
blob = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")

MUT = {
 "ignore state existence":   ("if (l2st.has(node) || l3st.has(node)) { restore = p; break; }", "{ restore = p; break; }"),
 "no 3FS recency refresh":   ("if (l3kv.has(node)) l3kv.touch(node); }", "}"),
 "no host recency refresh":  ("if (l2kv.has(node)) l2kv.touch(node); if", "if"),
 "selective threshold 1":    ('c.write_policy === "write_through_selective" ? 2', 'c.write_policy === "write_through_selective" ? 1'),
 "write_back writes on touch": ('if (l2kv.has(node) && hitCount[node] >= thr && cfg.write_policy !== "write_back") l3KvPut(node);', 'if (l2kv.has(node)) l3KvPut(node);'),
 "prefetch gate off":        ("if (l3OnlyPages * page > 0 && l3OnlyPages * page < cfg.prefetch_threshold_tokens) {", "if (false) {"),
 "fork ckpt missing":        ("if (shared >= 0 && shared < n - 1) pos.add(shared);", ""),
 "no incremental state backup": ("if (hitCount[node] >= thr && l2st.has(node) && !l3st.has(node)) l3StPut(node);", ""),
 "evict newest not oldest":  ("victim = this.m.keys().next().value; this.m.delete(victim);", "victim = [...this.m.keys()].pop(); this.m.delete(victim);"),
 "orphan count off":         ("if (par !== 0 && !l3kv.has(par) && !l2kv.has(par)) orphan++;", ""),
}
js = """
const {chromium}=require('playwright');
"""
print("mutations:", len(MUT))
res = {}
for name, (old, new) in MUT.items():
    if old not in app:
        res[name] = "NOT APPLIED"; continue
    html = tpl.replace("/*__DATA__*/", "const DATA = " + blob + ";").replace("/*__APP__*/", app.replace(old, new) + "\ndocument.addEventListener('DOMContentLoaded',()=>selfCheck());")
    p = pathlib.Path("tools") / f"_mut_{abs(hash(name))%10000}.html"
    p.write_text(html, encoding="utf-8"); res[name] = str(p)
print(json.dumps(res, ensure_ascii=False))
