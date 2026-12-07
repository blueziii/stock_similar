# -*- coding: utf-8 -*-
"""图上那条紫色预测路径到底准不准。

对历史上真实的区间（模板之后确实有真实走势），逐点比较：
  1. 各时点的误差（预测路径 vs 真实路径）
  2. 整条路径的形状相关（走到哪一步都对得上吗）
  3. 分位阴影覆盖（真实路径有多少时点落在 10~90 带里）
  4. 末端方向命中

用法：python scripts/path_lab.py [样本数] [周期] [模板长度]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS


def rankdata(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(1, len(x) + 1, dtype=float)
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 8:
        return float("nan")
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def run(N=100, period="w", L=52, seed=1234):
    E = Engine(period)
    d = E.get(period)
    w = PRESETS["heavy"]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    recs = []
    done, t0 = 0, time.time()
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < L + 120:
            continue
        # 模板必须落在历史里，且之后要有完整的推演长度
        i1 = int(rng.integers(int(ok[0]) + L, int(ok[-1]) - 60))
        try:
            r = E.analog(period, code, i1 - L + 1, i1, 0.85, w=w, multi=False)
        except Exception:
            continue
        pp = r.get("predpath") or []
        real = r["target"].get("real") or []
        Q = r.get("percentiles") or {}
        bars = r["target"]["ohlc"]
        if len(pp) < 10 or not bars or not real:
            continue
        last = next((b for b in reversed(bars) if b), None)
        if not last:
            continue
        base = last[3]
        if not base or base <= 0:
            continue
        closes = [b[3] for b in real if b]
        if len(closes) < 10:
            continue
        true_path = [float(np.log(c / base)) for c in closes]
        n = min(len(pp) - 1, len(true_path))
        if n < 10:
            continue
        pred = np.array(pp[1:n + 1], dtype=float)
        true = np.array(true_path[:n], dtype=float)
        q10 = np.array(Q.get("10", [])[1:n + 1], dtype=float)
        q90 = np.array(Q.get("90", [])[1:n + 1], dtype=float)
        recs.append({"pred": pred, "true": true, "q10": q10, "q90": q90, "n": n})
        done += 1
        if done % 25 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== {len(recs)} 个历史模板（{period} 周期，模板 {L} 期，seed {seed}）===")
    if not recs:
        return

    # 1) 各时点误差（按相对长度取 10%/25%/50%/75%/100%）
    print(f"\n{'走到推演长度的':>12}{'相对误差(中位)':>14}{'方向一致率':>11}{'带内占比':>10}")
    for frac in (0.1, 0.25, 0.5, 0.75, 1.0):
        errs, hits, covs = [], [], []
        for rec in recs:
            k = max(1, int(round(rec["n"] * frac))) - 1
            p, t = rec["pred"][k], rec["true"][k]
            errs.append(abs(p - t))
            hits.append((p > 0) == (t > 0))
            if np.isfinite(rec["q10"][k]) and np.isfinite(rec["q90"][k]):
                covs.append(rec["q10"][k] <= t <= rec["q90"][k])
        print(f"{frac*100:>10.0f}%{np.median(errs)*100:>13.1f}pt"
              f"{np.mean(hits)*100:>10.1f}%{np.mean(covs)*100:>9.1f}%")

    # 2) 整条路径的形状
    cors = [spearman(rec["pred"], rec["true"]) for rec in recs]
    cors = [c for c in cors if np.isfinite(c)]
    print(f"\n整条路径形状相关：中位 {np.median(cors):+.3f}　"
          f"均值 {np.mean(cors):+.3f}　>0 占比 {np.mean(np.array(cors) > 0)*100:.0f}%")

    # 3) 整条路径的逐点覆盖
    covs_all = []
    for rec in recs:
        ok = np.isfinite(rec["q10"]) & np.isfinite(rec["q90"])
        if ok.sum() == 0:
            continue
        inside = (rec["true"][ok] >= rec["q10"][ok]) & (rec["true"][ok] <= rec["q90"][ok])
        covs_all.append(inside.mean())
    print(f"逐点带内占比：中位 {np.median(covs_all)*100:.0f}%（乐观估计，因为同一条路径内高度相关）")

    # 4) 末端
    ends = [(rec["pred"][-1], rec["true"][-1]) for rec in recs]
    e = np.array(ends)
    print(f"\n末端：误差中位 {np.median(np.abs(e[:,0]-e[:,1]))*100:.1f}pt　"
          f"方向命中 {np.mean((e[:,0]>0)==(e[:,1]>0))*100:.1f}%　"
          f"相关 {spearman(e[:,0], e[:,1]):+.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 100,
        a[1] if len(a) > 1 else "w",
        int(a[2]) if len(a) > 2 else 52)
