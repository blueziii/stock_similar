# -*- coding: utf-8 -*-
"""条件化精度：哪一类预测特别准？

⚠️ V2.0：默认走严格口径（候选片段后续收益必须完整发生在 i1 之前）。旧口径的数字
（方向命中 87%/73%/42% 那套）是含泄漏的，不能再用。

平均 MAE 是 18~19pt，但如果某些条件下只有 10pt，那就该"只在那些条件下给信号"。
候选质量信号（全部是预测时就能算出来的，不含未来信息）：
  effN        独立情形数（去掉同一波行情后剩几个）
  top1corr    最像那一段的价格相关
  consensus   多尺度是否同向
  |pred|      预测幅度本身（预测得越极端，是否越准？）
  n           参与统计的片段数

用法：python scripts/cond_lab.py [模板数] [周期] [模板长度]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS, HZ_STD, MAIN_H, TMPL_LEN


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


def show(name, rs, key):
    if len(rs) < 15:
        print(f"  {name:<14} 样本不足")
        return
    p = np.array([r["pred"] for r in rs]); a = np.array([r["act"] for r in rs])
    print(f"  {name:<14} n={len(rs):>3}  MAE {np.mean(np.abs(p-a)):5.1f}pt  "
          f"命中 {np.mean((p>0)==(a>0))*100:5.1f}%  相关 {sp(p,a):+.3f}")


def run(N=150, period="w", L=None, seed=1234, strict=True):
    L = L or TMPL_LEN[period]
    E = Engine(period)
    d = E.get(period)
    w = PRESETS["heavy"]
    W = MAIN_H[period]
    maxw = max(HZ_STD[period])
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    R = []
    done, t0 = 0, time.time()
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < L + 2 * maxw + 30:
            continue
        lo = int(max(ok[0] + L - 1, L + maxw + 29))
        hi = int(min(ok[-1], d.T - 1)) - maxw
        if hi - lo < 10:
            continue
        i1 = int(rng.integers(lo, hi))
        try:
            r = E.analog(period, code, i1 - L + 1, i1, 0.85, w=w, multi=True,
                         as_of=(i1 if strict else None))
        except Exception:
            continue
        s = next((x for x in r["stats"] if x["W"] == W), None)
        if s is None or i1 + W >= d.T:
            continue
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        if not np.isfinite(act):
            continue
        corr1 = r["matches"][0]["corr"] if r["matches"] else float("nan")
        R.append(dict(pred=s.get("fmed", s["median"]), act=act,
                      effN=r.get("effN", 0), top1corr=corr1,
                      cons=r["consensus"], n=s["n"]))
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== {len(R)} 个模板（{period}，模板 {L} 期，主档位 {W}，"
          f"{'严格口径' if strict else '旧口径（含泄漏）'}）===")
    allp = np.array([r["pred"] for r in R]); alla = np.array([r["act"] for r in R])
    print(f"  全体           n={len(R):>3}  MAE {np.mean(np.abs(allp-alla)):5.1f}pt  "
          f"命中 {np.mean((allp>0)==(alla>0))*100:5.1f}%  相关 {sp(allp,alla):+.3f}")

    print("\n--- 按独立情形数 effN 分组 ---")
    eff = np.array([r["effN"] for r in R], dtype=float)
    q1, q2 = np.nanquantile(eff, [1/3, 2/3])
    show(f"少 (effN<={q1:.0f})", [r for r in R if r["effN"] <= q1], None)
    show(f"中", [r for r in R if q1 < r["effN"] <= q2], None)
    show(f"多 (effN>{q2:.0f})", [r for r in R if r["effN"] > q2], None)

    print("\n--- 按预测幅度 |预测中位| 分组 ---")
    ap = np.abs(allp)
    aq1, aq2 = np.quantile(ap, [1/3, 2/3])
    show(f"小 (<={aq1:.0f}%)", [r for r in R if abs(r["pred"]) <= aq1], None)
    show(f"中", [r for r in R if aq1 < abs(r["pred"]) <= aq2], None)
    show(f"大 (>{aq2:.0f}%)", [r for r in R if abs(r["pred"]) > aq2], None)

    print("\n--- 按最像那段的相关 top1corr 分组 ---")
    tc = np.array([r["top1corr"] for r in R], dtype=float)
    tq1, tq2 = np.nanquantile(tc, [1/3, 2/3])
    show(f"低 (<={tq1:.3f})", [r for r in R if r["top1corr"] <= tq1], None)
    show(f"中", [r for r in R if tq1 < r["top1corr"] <= tq2], None)
    show(f"高 (>{tq2:.3f})", [r for r in R if r["top1corr"] > tq2], None)

    print("\n--- 按多尺度一致性 ---")
    show("各尺度同向", [r for r in R if r["cons"] in ("bull", "bear")], None)
    show("尺度背离", [r for r in R if r["cons"] == "split"], None)

    print("\n--- 组合条件（同向 + effN 多于中位） ---")
    med_eff = float(np.median(eff))
    show("同向 且 effN 大", [r for r in R
                          if r["cons"] in ("bull", "bear") and r["effN"] > med_eff], None)
    show("同向 + |预测|大", [r for r in R
                          if r["cons"] in ("bull", "bear") and abs(r["pred"]) > aq2], None)


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 150,
        a[1] if len(a) > 1 else "w",
        int(a[2]) if len(a) > 2 else None,
        int(a[3]) if len(a) > 3 else 1234,
        strict=not (len(a) > 4 and a[4].lower() in ("leaky", "old", "0")))
