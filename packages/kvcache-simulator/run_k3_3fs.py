"""一个文件，一条命令：Kimi K3 + 主机内存 + 3FS 缓存模拟，并自动打开可视化报告。

最简单用法（什么都不用准备，不用安装）：
    python run_k3_3fs.py

它会自动：
    1. 下载 Mooncake 公开的真实生产日志（toolagent，约 4MB，下载一次后缓存在 data\\ 里）
    2. 自动识别块大小
    3. 按这份日志的总体量自动选缓存容量
    4. 跑模拟，在终端打印结果表，生成 k3_3fs_report.html 并用浏览器打开

用你自己的数据：
    python run_k3_3fs.py --trace 你的文件.jsonl                 # 已经是 hash_ids 格式
    python run_k3_3fs.py --sglang-log D:\\logs\\host_0.log       # SGLang 请求日志（服务需加 --log-requests --log-requests-level 3 --log-requests-format json）
    python run_k3_3fs.py --chat 对话.jsonl                       # 每行 {"messages":[...]} 或 {"prompt":"..."}

只有这些是可选的：
    --l2-gib 32 --l3-gib 64 256 1024 4096     自己指定主机内存和 3FS 大小（GiB），不写就自动
    --write-policy write_through_selective    写入策略
    --no-open                                 不自动打开浏览器
"""
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import sys
import urllib.request

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "src"))                      # 直接用源码，不需要 pip install

from kvcache_sim.calculator import load_models_data, models_by_id           # noqa: E402
from kvcache_sim.make_trace import (CharTokenizer, convert, order_by_time, read_openai_chat,   # noqa: E402
                                    read_sglang_log, summarize)
from kvcache_sim.plan import build_execution_plan                           # noqa: E402
from kvcache_sim.tiered_cli import sizes_from_model                         # noqa: E402
from kvcache_sim.trace import parse_trace_file                              # noqa: E402

GIB = 1024 ** 3
TOOLAGENT_URL = "https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/FAST25-release/traces/toolagent_trace.jsonl"


def _fix_console() -> None:
    """Windows 控制台默认 GBK/ANSI，直接打印中文会乱码。让 Python 自己按 UTF-8 输出，
    并让 Windows 终端也切到 UTF-8（仅当前这个进程用到的控制台，不改你的系统设置）。"""
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass
    if os.name == "nt":
        try:
            import ctypes
            ctypes.windll.kernel32.SetConsoleOutputCP(65001)
        except Exception:
            pass


def say(msg: str) -> None:
    print(msg, flush=True)


def get_default_trace() -> Path:
    cached = HERE / "data" / "toolagent_trace.jsonl"
    if cached.exists():
        say(f"[1/4] 使用已缓存的真实日志 {cached.name}")
        return cached
    bundled = HERE / "examples" / "real" / "toolagent_trace.jsonl"
    if bundled.exists():
        say(f"[1/4] 使用本地已有的真实日志 {bundled.name}")
        return bundled
    say("[1/4] 下载 Mooncake 公开的真实日志 (约 4MB) ...")
    cached.parent.mkdir(exist_ok=True)
    try:
        urllib.request.urlretrieve(TOOLAGENT_URL, cached)
    except Exception as e:                                   # 没网时给出明确出路，而不是堆栈
        fallback = HERE / "examples" / "agent_trace.jsonl"
        if cached.exists():
            cached.unlink()
        if fallback.exists():
            say(f"      下载失败 ({e}).\n      改用自带的合成日志 {fallback.name}（结论仅供演示）。")
            return fallback
        raise SystemExit(f"下载失败: {e}\n请手动下载 {TOOLAGENT_URL} 放到 {cached}，或用 --trace 指定你自己的文件。")
    return cached


def convert_own(args) -> Path:
    """把 SGLang 日志 / 聊天记录转成模拟器格式，写到 data\\converted_trace.jsonl。"""
    block = args.block_size or 64
    tok = CharTokenizer()
    if args.sglang_log:
        src, reader, what = args.sglang_log, read_sglang_log, "SGLang 请求日志"
    else:
        src, reader, what = args.chat, read_openai_chat, "聊天记录"
    say(f"[1/4] 转换你的{what}: {src}")
    rows, st = convert(reader(src), block=block, tokenizer=tok)
    rows = order_by_time(rows)
    if not rows:
        raise SystemExit("没有转换出任何请求。SGLang 日志要用 --log-requests-level 3 --log-requests-format json 采集。")
    out = HERE / "data" / "converted_trace.jsonl"
    out.parent.mkdir(exist_ok=True)
    out.write_text("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n", encoding="utf-8")
    say(f"      {summarize(rows)}")
    if st["truncated_dropped"]:
        say(f"      注意: {st['truncated_dropped']} 条提示词在日志里被截断，已丢弃。请用 --log-requests-level 3 重新采集。")
    if st["tokenized"]:
        say("      注意: 用的是近似分词（约 4 字符/token），共享前缀结构正确，但绝对大小是估算。")
    return out


def detect_block_size(path: Path) -> int | None:
    """日志里已写 block_size 就返回 None（不用管）；没写就按 input_length 和 hash_ids 个数反推。"""
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rows.append(json.loads(line))
            if len(rows) >= 3000:
                break
    if not rows or all("block_size" in r for r in rows):
        return None
    best, best_fit = None, 0.0
    for bs in (16, 32, 64, 128, 256, 512, 1024, 2048):
        fit = sum(1 for r in rows if (len(r["hash_ids"]) - 1) * bs < r["input_length"] <= len(r["hash_ids"]) * bs) / len(rows)
        if fit > best_fit:
            best, best_fit = bs, fit
    if best_fit < 0.99:
        raise SystemExit("无法自动判断块大小，请加 --block-size N（N 是每个 hash_id 对应的 token 数）。")
    say(f"      日志里没写块大小，反推为 {best} token/块（{best_fit:.0%} 的请求吻合）")
    return best


def nice(x: float) -> float:
    """取最接近的 2 的幂（GiB），让数字好读。"""
    return float(2 ** max(0, round(math.log2(max(x, 1.0)))))


def auto_capacities(trace_path: Path, block_size: int | None, model_id: str) -> tuple[float, float, list[float]]:
    data = load_models_data()
    model = models_by_id(data)[model_id]
    trace = parse_trace_file(str(trace_path), block_size=block_size)
    plan = build_execution_plan(trace)
    page_bytes, state_bytes, _swa_bytes = sizes_from_model(model, precision=None, state_precision=None,
                                                           block_size=trace.block_size, models_data=data)
    footprint = plan.unique_blocks * page_bytes / GIB                # 把这份日志里所有不同的块都存下要多少 GiB
    l2 = nice(footprint / 64)
    l3 = sorted({nice(footprint / d) for d in (64, 16, 4, 1)})
    say(f"      这份日志共 {trace.request_count:,} 个请求、{plan.unique_blocks:,} 个不同块；"
        f"全部存下约需 {footprint:,.0f} GiB 的 KV。")
    say(f"      自动选择：主机内存 {l2:g} GiB（+ {l2 * 2:g} GiB 放 KDA 状态），3FS 扫描 {', '.join(f'{v:g}' for v in l3)} GiB")
    return l2, l2 * 2, l3


def main() -> int:
    _fix_console()
    ap = argparse.ArgumentParser(description="Kimi K3 + 主机内存 + 3FS 缓存模拟（一条命令出报告）",
                                 formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--trace", help="已是 hash_ids 格式的 jsonl 文件")
    g.add_argument("--sglang-log", help="SGLang 请求日志文件")
    g.add_argument("--chat", help="聊天记录 jsonl")
    ap.add_argument("--block-size", type=int, default=None, help="每块多少 token（一般不用写，会自动判断）")
    ap.add_argument("--model", default="kimi-k3")
    ap.add_argument("--l2-gib", type=float, default=None, help="主机内存 GiB（不写自动）")
    ap.add_argument("--l2-state-gib", type=float, default=None)
    ap.add_argument("--l3-gib", type=float, nargs="+", default=None, help="3FS 大小列表 GiB（不写自动）")
    ap.add_argument("--write-policy", default="write_through",
                    choices=["write_through", "write_through_selective", "write_back"])
    ap.add_argument("--output", "-o", default=str(HERE / "k3_3fs_report.html"))
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()

    if a.sglang_log or a.chat:
        trace_path = convert_own(a)
        block = a.block_size or 64
    else:
        trace_path = Path(a.trace) if a.trace else get_default_trace()
        if not trace_path.exists():
            raise SystemExit(f"找不到文件: {trace_path}")
        if a.trace:
            say(f"[1/4] 使用你的日志 {trace_path}")
        block = a.block_size or detect_block_size(trace_path)

    say("[2/4] 估算容量 ...")
    if a.l2_gib is not None and a.l3_gib is not None:
        l2, l2s, l3 = a.l2_gib, (a.l2_state_gib if a.l2_state_gib is not None else a.l2_gib * 2), sorted(a.l3_gib)
    else:
        l2, l2s, l3 = auto_capacities(trace_path, block, a.model)
        if a.l2_gib is not None:
            l2, l2s = a.l2_gib, (a.l2_state_gib if a.l2_state_gib is not None else a.l2_gib * 2)
        if a.l3_gib is not None:
            l3 = sorted(a.l3_gib)

    say("[3/4] 运行模拟并生成报告（大日志约需 1 分钟，请稍候）...")
    out = Path(a.output)
    ns = argparse.Namespace(
        trace=str(trace_path), model=a.model, kv_precision=None, state_precision=None, block_size=block,
        l2_gib=l2, l2_state_gib=l2s, l3_gib=l3, l3_state_gib=None, write_policy=a.write_policy,
        checkpoints_level=2, checkpoint_interval=256, max_states_per_path=1, prefetch_threshold=256,
        protect_prefix=False, max_records=0, timeline_l3_gib=l3[len(l3) // 2], output=str(out))
    from kvcache_sim.tiered_report import build_report_data
    d = build_report_data(ns)
    tpl = (HERE / "src" / "kvcache_sim" / "resources" / "tiered_report.html").read_text(encoding="utf-8")
    blob = json.dumps(d, ensure_ascii=False, separators=(",", ":")).replace("</", "<\\/")
    out.write_text(tpl.replace("/*__DATA__*/", "const DATA = " + blob + ";"), encoding="utf-8")

    m = d["meta"]
    say("")
    say(f"模型 {m['modelLabel']}｜一个 KV 页 {m['pageBytes'] / 2**20:.1f} MiB｜一份 KDA 状态 {m['stateBytes'] / 2**20:.0f} MiB"
        f"（= {m['stateBytes'] / m['pageBytes']:.0f} 个 KV 页）")
    say(f"主机内存 {l2:g} GiB KV + {l2s:g} GiB 状态｜写入策略 {a.write_policy}")
    say("")
    say(f"{'3FS 大小':>10} {'命中率':>8} {'只看KV':>8} {'浪费':>8}   说明")
    for r in d["scan"]:
        t = r["total_tokens"] or 1
        say(f"{r['l3Gib']:>8g}G {r['hitRate']:>8.1%} {r['kvOnlyHitRate']:>8.1%} {r['wasted_kv_tokens'] / t:>8.1%}")
    say("")
    say("命中率 = KV 和 KDA 状态都在、真正能复用的 token 占比；只看KV = 普通模拟器会给的数；浪费 = KV 在缓存里但没有对应状态。")
    say("没有建模：带宽、延迟、预取超时、GPU 层、并发。结果只说明命中率，不说明快慢。")
    say("")
    say(f"[4/4] 报告已生成: {out}")
    if not a.no_open:
        try:
            os.startfile(out)                                    # Windows
        except AttributeError:
            import webbrowser
            webbrowser.open(out.as_uri())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
