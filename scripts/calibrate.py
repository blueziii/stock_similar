# -*- coding: utf-8 -*-
"""标定分位区间的扩张系数：让「80% 区间」真的覆盖 80%。

现状：周线 13 周档位标称 80% 区间，实际只覆盖 76%；多尺度背离时更差（71%）。
做法：对每个 (周期, 档位, 质量组) 网格搜索一个以中位为中心的扩张系数 k，
使实际落在 [med-k*(med-p10), med+k*(p90-med)] 内的比例最接近 80%。

输出 data/calib.json，由 engine 读取并应用。

用法：python scripts/calibrate.py [模板数] [周期]
"""
import os, sys, time, json
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS, HZ_STD, MAIN_H

TARGET = 0.80
GRID = np.arange(0.6, 2.61, 0.05)
# 向 1.0 收缩：分组样本只有一两百个，直接网格最优会过拟合标定样本
# （实测 seed=1234 标出 split k=1.30，在 seed=999 上把覆盖推到 93.8%）
SHRINK = 0.6


def run(N=500, period="w", L=52, seed=1234):
    E = Engine(period)
    d = E.get(period)
    w = PRESETS["heavy"]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    per = {}     # (W, group) -> [(pred, act, p10, p90)]
    done, t0 = 0, time.time()
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < L + 200:
            continue
        lo, hi = int(ok[0]) + L, int(ok[-1]) - 200
        if hi <= lo:
            continue
        i1 = int(rng.integers(lo, hi))
        try:
            r = E.analog(period, code, i1 - L + 1, i1, 0.85, w=w, multi=True)
        except Exception:
            continue
        cons = "agree" if r["consensus"] in ("bull", "bear") else "split"
        for s in r["stats"]:
            W = s["W"]
            if i1 + W >= d.T:
                continue
            act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
            if not np.isfinite(act):
                continue
            for g in (cons, "all"):
                per.setdefault((W, g), []).append((s["median"], act, s["p10"], s["p90"]))
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    out = {}
    rows = []
    for (W, g), arr in sorted(per.items()):
        a = np.array(arr)
        med, act, p10, p90 = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        base_cov = np.mean((act >= p10) & (act <= p90))
        best = None
        for k in GRID:
            lo = med - k * (med - p10)
            hi = med + k * (p90 - med)
            cov = np.mean((act >= lo) & (act <= hi))
            if best is None or abs(cov - TARGET) < abs(best[1] - TARGET):
                best = (float(k), float(cov))
        k, cov = best
        k_s = round(1.0 + SHRINK * (k - 1.0), 2)
        # 收缩后重新算一次覆盖，如实报告
        lo = med - k_s * (med - p10)
        hi = med + k_s * (p90 - med)
        cov_s = float(np.mean((act >= lo) & (act <= hi)) * 100)
        out.setdefault(period, {}).setdefault(str(W), {})[g] = k_s
        rows.append((W, g, len(med), base_cov * 100, k, k_s))
        print(f"  W={W:>3} {g:<5} n={len(med):>4} 原覆盖 {base_cov*100:5.1f}% "
              f"→ k_hat={k:.2f} 收缩后 k={k_s:.2f}（本样本覆盖 {cov_s:5.1f}%，"
              f"原来的 {cov*100:5.1f}%）", flush=True)

    path = os.path.join(HERE, "..", "data", "calib.json")
    old = {}
    if os.path.exists(path):
        try:
            old = json.load(open(path, encoding="utf-8"))
        except Exception:
            old = {}
    old.update(out)
    json.dump(old, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print(f"\n已写入 {path}")
    print("（其他周期若无标定，engine 会退回 k=1.0 即原始分位）")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 500, a[1] if len(a) > 1 else "w",
        int(a[2]) if len(a) > 2 else 52,
        int(a[3]) if len(a) > 3 else 1234)
