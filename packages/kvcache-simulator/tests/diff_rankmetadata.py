"""Differential test: my _Lru vs the REAL RankMetadata class from sglang (extracted by AST, no sglang import).

The real server does:   reserve_and_allocate_page_indices(keys)  ->  (write data)  ->  confirm_write(written, release)
A "put" of one new key = reserve (pop free page or evict LRU) + confirm_write(key,page) (insert at MRU).
get_page_indices() refreshes recency; exists_keys() does not.
"""
import ast, random, sys, threading
from collections import OrderedDict
from pathlib import Path
from typing import List, Optional, Tuple

SRC = Path(r"c:\Users\wwxq\obs\sglang\python\sglang\srt\mem_cache\storage\hf3fs\mini_3fs_metadata_server.py")
tree = ast.parse(SRC.read_text(encoding="utf-8"))
cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "RankMetadata")
ns = {"threading": threading, "OrderedDict": OrderedDict, "List": List, "Optional": Optional, "Tuple": Tuple}
exec(compile(ast.Module([cls], []), str(SRC), "exec"), ns)
RankMetadata = ns["RankMetadata"]

from kvcache_sim.tiered import _Lru


def real_put(meta, key):
    res = meta.reserve_and_allocate_page_indices([(key, "")])
    existed, page = res[0]
    if not existed:
        meta.confirm_write([(key, page)], [])


def run(seed, cap, ops):
    rnd = random.Random(seed)
    meta = RankMetadata(cap)
    mine = _Lru(cap)
    for i in range(ops):
        k = f"k{rnd.randint(0, cap * 3)}"
        kind = rnd.random()
        if kind < 0.55:                       # write path
            real_put(meta, k)
            mine.put(k)
        elif kind < 0.85:                     # read path: get_page_indices refreshes recency
            got = meta.get_page_indices([k])[0] is not None
            if got: mine.touch(k)
            assert got == (k in mine), (seed, i, "get mismatch", k)
        else:                                 # exists: must NOT refresh
            got = meta.exists_keys([k])[0]
            assert got == (k in mine), (seed, i, "exists mismatch", k)
        if i % 17 == 0:
            assert list(meta.key_to_index.keys()) == list(mine.d.keys()), (seed, i, "order differs")
    assert list(meta.key_to_index.keys()) == list(mine.d.keys())
    return len(mine)


if __name__ == "__main__":
    total = 0
    for seed in range(300):
        cap = random.Random(seed).choice([1, 2, 3, 7, 16, 64])
        total += run(seed, cap, 600)
    print("OK: 300 random sequences, my LRU == real RankMetadata (contents AND recency order)")
