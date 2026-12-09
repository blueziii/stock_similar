# -*- coding: utf-8 -*-
"""只抓一只股票，更新到 data/sina_all.pkl（不碰其他 5000 多只）。

用法：
    python scripts/fetch_one.py 300979
    python scripts/fetch_one.py sz300979
    python scripts/fetch_one.py 华利集团          # 用名称也行
    python scripts/fetch_one.py 300979 --check   # 只要没有新 K 线就不动 sina_all.pkl

之后照常重建缓存（页面上的「只更新这只股票」按钮会自动连着做）：
    python scripts/update_data.py --fast

为什么不做"只重建这一列的缓存"：cache_{d,w,m}.npz 是 (T, N) 矩阵，
一旦来了新的交易日，所有矩阵都要多一行，全量重建省不掉；
真正省下的是**抓取**（全量 ~8 分钟 → 1 只 ~2 秒）。
"""
import os
import sys
import json
import pickle
import time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

for _f in (sys.stdout, sys.stderr):
    try:
        _f.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

from fetch_sina_all import work, DATA  # noqa: E402


def resolve(code, keys, uni):
    """代码/名称 → 新浪符号（sz300979 这种）。"""
    c = (code or "").strip().lower()
    if not c:
        return None
    if c in keys:
        return c
    # 纯数字：按交易所规则补前缀，并在现有键里核一遍
    digits = "".join(ch for ch in c if ch.isdigit())
    if digits and digits == c:
        for pre in ("sz", "sh", "bj"):
            if pre + digits in keys:
                return pre + digits
        # 不在池里也允许：6 开头当沪市，其余当深市
        return ("sh" if digits[0] == "6" else "sz") + digits
    if len(c) >= 8 and c[:2] in ("sh", "sz", "bj") and c[2:].isdigit():
        return c
    # 名称匹配
    for u in uni:
        if u.get("n") == code.strip() or (u.get("n") and code.strip() in u["n"]):
            return u["s"]
    return None


def cached_last_daily(sym):
    """缓存里这只股票最后一根日线的日期（只读 cache_d.npz，27MB，很快）。"""
    import numpy as np
    fp = os.path.join(DATA, "cache_d.npz")
    if not os.path.exists(fp):
        return None
    try:
        z = np.load(fp, allow_pickle=True)
        codes = [str(c) for c in z["codes"]]
        if sym not in codes:
            return None
        j = codes.index(sym)
        Lg = z["Lg"]
        ok = np.where(np.isfinite(Lg[:, j]))[0]
        return str(z["dates"][ok[-1]]) if len(ok) else None
    except Exception:
        return None


def main(code, check=False):
    path = os.path.join(DATA, "sina_all.pkl")
    if not os.path.exists(path):
        print(f"找不到 {path}，先跑一次 scripts/fetch_sina_all.py")
        return 1
    t0 = time.time()
    uni = json.load(open(os.path.join(DATA, "universe.json"), encoding="utf-8"))
    keys = [u.get("s") for u in uni]
    sym = resolve(code, keys, uni)
    if not sym:
        print(f"认不出这个代码/名称：{code}")
        return 1
    name = next((u.get("n") for u in uni if u.get("s") == sym), "")
    print(f"抓取 {sym} {name} …", flush=True)
    s, rec = work(sym)
    if not rec:
        print("抓取失败（可能停牌，或新浪接口暂时不可用）")
        print("__new__=0", flush=True)
        return 1
    nd, nw = len(rec.get("d") or []), len(rec.get("w") or [])
    tail = (rec.get("d") or [])[-1] if nd else None
    print(f"  日线 {nd} 根 / 周线 {nw} 根；最后一根：{tail}", flush=True)
    # --check：远端没有比缓存更新的日线，就什么都不写（省掉 1.2GB 的读写）
    if check:
        have = cached_last_daily(sym)
        remote = str(tail[0]) if tail else None
        if have and remote and remote <= have:
            print(f"  已是最新（缓存 {have} / 远端 {remote}），不写回", flush=True)
            print("__new__=0", flush=True)
            print(f"完成，用时 {time.time()-t0:.1f}s", flush=True)
            return 0
        print(f"  有新数据（缓存 {have} / 远端 {remote}）", flush=True)
    print("读取 sina_all.pkl …", flush=True)
    from fetch_sina_all import pkl_lock
    with pkl_lock():                       # 跨进程互斥：并发 fetch_one / fetch_sina_all 会丢更新
        with open(path, "rb") as fh:
            raw = pickle.load(fh)
        raw[sym] = rec
        print(f"写回 sina_all.pkl （约 1.2GB，要几十秒）…", flush=True)
        tmp = path + ".tmp"
        with open(tmp, "wb") as fh:
            pickle.dump(raw, fh)
        os.replace(tmp, path)
    print("__new__=1", flush=True)
    print(f"完成，用时 {time.time()-t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if not args:
        print("用法：python scripts/fetch_one.py <代码或名称> [--check]")
        sys.exit(2)
    sys.exit(main(args[0], check="--check" in sys.argv))
