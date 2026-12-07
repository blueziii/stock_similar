# -*- coding: utf-8 -*-
"""多窗口集成（bagging）：同一个时点用几个不同长度的模板各算一次预测，再合并。

动机：现在只用一个模板长度（周线 52 周），等于把整个预测押在"恰好是 52 周"这个选择上。
同一个时点换 44 周 / 52 周 / 64 周各匹配一次，得到三个预测，中位数比单个更稳吗？

顺带测：按各窗口的匹配质量（effN、最像那段的相关）加权合并。

用法：python scripts/bag_lab.py [模板数]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS, MAIN_H

LENS = (40, 52, 64)


def rankdata(x):
    x = np.asarray(x, dtype=float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1, dtype=float)
    xs = x[o]; i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return r


def sp(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 15:
        return float("nan")
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def report(name, p, a):
    p, a = np.array(p, dtype=float), np.array(a, dtype=float)
    print(f"  {name:<24} n={len(p):>3}  MAE {np.mean(np.abs(p-a)):5.2f}pt  "
          f"命中 {np.mean((p>0)==(a>0))*100:5.1f}%  相关 {sp(p,a):+.3f}")


def run(N=120, period="w", seed=1234):
    E = Engine(period)
    d = E.get(period)
    w = PRESETS["heavy"]
    W = MAIN_H[period]
    Lmax = max(LENS)
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    rows = []
    done, t0 = 0, time.time()
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < Lmax + 140:
            continue
        lo = int(ok[0]) + Lmax
        hi = int(ok[-1]) - 140
        if hi <= lo:
            continue
        i1 = int(rng.integers(lo, hi))
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        if not np.isfinite(act):
            continue
        got = {}
        for L in LENS:
            try:
                r = E.analog(period, code, i1 - L + 1, i1, 0.85, w=w, multi=False)
            except Exception:
                continue
            s = next((x for x in r["stats"] if x["W"] == W), None)
            if s is None:
                continue
            corr1 = r["matches"][0]["corr"] if r["matches"] else 0.0
            got[L] = (s.get("fmed", s["median"]), r.get("effN", 0), corr1)
        if len(got) < 2:
            continue
        rows.append((act, got))
        done += 1
        if done % 30 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== {len(rows)} 个模板（{period}，预测 {W} 期，窗口 {LENS}）===")
    act_all = [r[0] for r in rows]

    for L in LENS:
        sel = [(r[0], r[1][L][0]) for r in rows if L in r[1]]
        report(f"单窗口 {L} 期", [x[1] for x in sel], [x[0] for x in sel])

    # 三窗口取中位 / 均值
    med = [(r[0], np.median([v[0] for v in r[1].values()])) for r in rows if len(r[1]) == 3]
    if len(med) >= 30:
        report("三窗口中位（等权）", [x[1] for x in med], [x[0] for x in med])
        mw = [(r[0], np.mean([v[0] for v in r[1].values()])) for r in rows if len(r[1]) == 3]
        report("三窗口均值（等权）", [x[1] for x in mw], [x[0] for x in mw])

        # 按 effN 加权（独立情形越多越可信）
        ew = []
        for r in rows:
            if len(r[1]) != 3:
                continue
            ws = np.array([max(1, v[1]) for v in r[1].values()], dtype=float)
            vs = np.array([v[0] for v in r[1].values()], dtype=float)
            ew.append((r[0], float((vs * ws).sum() / ws.sum())))
        report("三窗口·effN 加权", [x[1] for x in ew], [x[0] for x in ew])

        # 按 top1 相关加权（越像权重越大）
        cw = []
        for r in rows:
            if len(r[1]) != 3:
                continue
            ws = np.array([max(1e-3, v[2] - 0.5) for v in r[1].values()], dtype=float)
            vs = np.array([v[0] for v in r[1].values()], dtype=float)
            cw.append((r[0], float((vs * ws).sum() / ws.sum())))
        report("三窗口·相关度加权", [x[1] for x in cw], [x[0] for x in cw])

        # 三个窗口方向一致的那些（集成版的"多尺度共振"）
        agr = [(r[0], np.median([v[0] for v in r[1].values()])) for r in rows
               if len(r[1]) == 3 and len({v[0] > 0 for v in r[1].values()}) == 1]
        if len(agr) >= 20:
            report(f"三窗口全同向（{len(agr)}/{len(med)}）", [x[1] for x in agr], [x[0] for x in agr])


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 120)
