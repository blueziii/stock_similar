# -*- coding: utf-8 -*-
"""融合权重 w 要不要收缩？——按时间顺序重做拟合/检验，比较四种取法。

发现的两个问题（先修口径，再谈调优）：
  1. `fit_weight` 里 by_bucket 的 w 是在**全部样本**上网格搜出来的（不是只在拟合段），
     所以分档权重从来没被样本外检验过；
  2. `samples` 的顺序是"先按股票、再按日期"，切 2/3 实际是**按股票切**，不是按时间切，
     与文档写的"前 2/3 拟合、后 1/3 检验"不符。

这里按日期排序后严格时间切分，在同一批样本外样本上比较：
  P0 纯重预测（w=0）
  P1 只用全局 w
  P2 分档 w（现在的做法，但在拟合段拟合）
  P3 收缩分档 w：w_b = (n_b·w_b + K·w_global) / (n_b + K)，K ∈ {5,10,20,40,80}

指标：融合路径与真实收盘价的平均 |对数误差|（和 fit_weight 同一个口径）。

用法：
    python -m trend.path_roll_shrink --period w --H 26 --dates 20 --stocks 10
"""
import argparse
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from trend.data import TrendData  # noqa: E402
from trend.path_roll import _one_date, deviation_bucket, fuse, WGRID  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")
KS = (5, 10, 20, 40, 80)


def err_of(w_or_fn, subset):
    """w_or_fn 可以是常数或 sample→w 的函数。"""
    errs = []
    for s in subset:
        w = w_or_fn(s) if callable(w_or_fn) else w_or_fn
        fused, _ = fuse(s["old"], s["new"], s["p0"], float(w))
        for q in fused:
            a = s["act"].get(int(q["step"]))
            if a:
                errs.append(abs(np.log(max(1e-9, q["price"]) / a)))
    return float(np.mean(errs)) if errs else np.nan


def run(period="w", H=26, n_dates=20, n_stocks=10, n_paths=120, seed=7, save=True):
    t0 = time.time()
    td = TrendData(period)
    d = td.d
    rng = np.random.default_rng(seed)
    pool = [c for c in d.codes if np.isfinite(d.Lg[-1, int(d.idx[c])])]
    codes = list(rng.choice(pool, size=min(n_stocks, len(pool)), replace=False))
    ud = sorted(set(list(d.dates)))
    oos = ud[int(round(len(ud) * 0.7)):]
    step = max(1, len(oos) // n_dates)
    picks = oos[::step][:n_dates]

    samples = []
    for ds in picks:                       # 注意：按日期在外层，保证能按时间切
        try:
            i = list(d.dates).index(ds)
        except ValueError:
            continue
        for c in codes:
            r = _one_date(td, c, i, H, n_paths)
            if r:
                r["i"] = i
                samples.append(r)
    if not samples:
        print("没有样本")
        return None
    samples.sort(key=lambda s: s["i"])
    print(f"[shrink] {period} H={H}：{len(samples)} 个样本外样本，"
          f"{samples[0]['as_of']} ~ {samples[-1]['as_of']}", flush=True)

    cut = int(len(samples) * 2 / 3)
    fit_s, test_s = samples[:cut], samples[cut:]
    print(f"  拟合段 {len(fit_s)}（~{fit_s[-1]['as_of']}）／检验段 {len(test_s)}"
          f"（{test_s[0]['as_of']} ~）", flush=True)

    # 1) 全局 w：拟合段网格
    grid = [(w, err_of(w, fit_s)) for w in WGRID]
    w_glob = float(min(grid, key=lambda x: x[1] if np.isfinite(x[1]) else 9e9)[0])
    # 2) 分档 w：**只在拟合段**拟合
    by = {}
    for buck in ("低", "中", "高"):
        sub = [s for s in fit_s if deviation_bucket(s["dev"]) == buck]
        if len(sub) < 5:
            continue
        g = [(w, err_of(w, sub)) for w in WGRID]
        bb = min(g, key=lambda x: x[1] if np.isfinite(x[1]) else 9e9)
        by[buck] = dict(w=float(bb[0]), n=len(sub), fit_err=float(bb[1]))
    print(f"  拟合段：全局 w={w_glob:.1f}；分档 " +
          " ".join(f"{k}={v['w']:.1f}(n={v['n']})" for k, v in by.items()), flush=True)

    def w_bucket(s):
        b = deviation_bucket(s["dev"])
        if w_glob <= 0 or b not in by:
            return w_glob
        return by[b]["w"]

    def make_shrunk(K):
        def f(s):
            b = deviation_bucket(s["dev"])
            if w_glob <= 0 or b not in by:
                return w_glob
            nb, wb = by[b]["n"], by[b]["w"]
            return (nb * wb + K * w_glob) / (nb + K)
        return f

    res = dict(period=period, H=H, n=len(samples), n_fit=len(fit_s), n_test=len(test_s),
               span=[samples[0]["as_of"], samples[-1]["as_of"]],
               w_global=w_glob, by_bucket_fit=by, policies={})
    pol = [("P0 纯重预测 w=0", 0.0), ("P1 只用全局 w", w_glob),
           ("P2 分档 w（拟合段拟合）", w_bucket)]
    for K in KS:
        pol.append((f"P3 收缩 K={K}", make_shrunk(K)))
    print(f"\n{'策略':24s} {'拟合段误差':>10s} {'检验段误差':>10s}")
    for nm, f in pol:
        e_fit, e_test = err_of(f, fit_s), err_of(f, test_s)
        res["policies"][nm] = dict(fit=e_fit, test=e_test)
        print(f"{nm:24s} {e_fit:10.5f} {e_test:10.5f}")
    best = min(res["policies"].items(), key=lambda kv: kv[1]["test"])
    print(f"\n检验段最好：{best[0]}（{best[1]['test']:.5f}），"
          f"vs 纯重预测 {res['policies']['P0 纯重预测 w=0']['test']:.5f}")
    if save:
        fp = os.path.join(OUT, f"roll_shrink_{period}_H{H}.json")
        with io.open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--dates", type=int, default=20)
    ap.add_argument("--stocks", type=int, default=10)
    a = ap.parse_args()
    run(a.period, a.H, a.dates, a.stocks)
