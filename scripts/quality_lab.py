# -*- coding: utf-8 -*-
"""实验：按「匹配质量」分组，看预测误差/区间覆盖差多少。

如果匹配质量高的那组误差明显更小，就说明可以按质量自适应收窄区间，
页面上也能给一个「这次预测可信度」的标签。

质量指标候选：
  top10corr  : 最像的 10 段的价格相关均值（匹配得有多硬）
  consensus  : 多尺度是否同向
  n_cand     : 候选池规模

用法：python scripts/quality_lab.py [模板数] [周期] [模板长度]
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
    if ok.sum() < 10:
        return float("nan")
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def tern(rows, key):
    """按 key 三分组，输出每组指标"""
    vals = np.array([r[key] for r in rows], dtype=float)
    q1, q2 = np.nanquantile(vals, [1 / 3, 2 / 3])
    out = []
    for name, sel in (("低", vals <= q1), ("中", (vals > q1) & (vals <= q2)), ("高", vals > q2)):
        rs = [r for r, s in zip(rows, sel) if s]
        if len(rs) < 20:
            continue
        p = np.array([r["pred"] for r in rs]); a = np.array([r["act"] for r in rs])
        lo = np.array([r["p10"] for r in rs]); hi = np.array([r["p90"] for r in rs])
        out.append((name, len(rs), np.mean(np.abs(p - a)),
                    np.mean((p > 0) == (a > 0)) * 100,
                    spearman(p, a),
                    np.mean((a >= lo) & (a <= hi)) * 100,
                    np.mean(hi - lo)))
    return out


def run(N=200, period="w", L=52, seed=1234):
    E = Engine(period)
    d = E.get(period)
    w = PRESETS["heavy"]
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
        if len(ok) < L + 130:
            continue
        lo, hi = int(ok[0]) + L, int(ok[-1]) - 130
        if hi <= lo:
            continue
        i1 = int(rng.integers(lo, hi))
        try:
            r = E.analog(period, code, i1 - L + 1, i1, 0.85, w=w, multi=True)
        except Exception:
            continue
        if not r["stats"] or not r["matches"]:
            continue
        s = [x for x in r["stats"] if x["W"] == r["mainW"]]
        if not s:
            continue
        s = s[0]
        W = r["mainW"]
        if i1 + W >= d.T:
            continue
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        if not np.isfinite(act):
            continue
        top10 = np.mean([m["corr"] for m in r["matches"][:10]])
        rows.append(dict(pred=s["median"], act=act, p10=s["p10"], p90=s["p90"],
                         top10=top10, total=r["total"],
                         cons=r["consensus"], nscale=r["scale_n"]))
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== 模板 {len(rows)} 个（{period}，模板 {L} 期，主档位 {W}）===")
    a = np.array([r["act"] for r in rows])
    print(f"整体：MAE {np.mean(np.abs([r['pred'] for r in rows] - a)):.1f}pt  "
          f"方向命中 {np.mean((np.array([r['pred'] for r in rows])>0)==(a>0))*100:.1f}%  "
          f"80%覆盖 {np.mean((a>=np.array([r['p10'] for r in rows]))&(a<=np.array([r['p90'] for r in rows])))*100:.1f}%")

    print("\n--- 按「最像 10 段的相关均值」分三组 ---")
    print(f"{'组':<4}{'样本':>6}{'相关阈值':>18}{'MAE':>8}{'方向命中':>10}{'相关':>8}{'80%覆盖':>10}{'区间宽度':>10}")
    for (name, n, mae, hit, cor, cov, wid) in tern(rows, "top10"):
        print(f"{name:<4}{n:>6}{'':>18}{mae:>8.1f}{hit:>9.1f}%{cor:>8.3f}{cov:>9.1f}%{wid:>10.1f}")

    print("\n--- 按「多尺度一致性」分组 ---")
    for key, label in (("bull", "各尺度同向(多)"), ("bear", "各尺度同向(空)"), ("split", "尺度背离")):
        rs = [r for r in rows if r["cons"] == key]
        if len(rs) < 20:
            continue
        p = np.array([r["pred"] for r in rs]); aa = np.array([r["act"] for r in rs])
        lo = np.array([r["p10"] for r in rs]); hi = np.array([r["p90"] for r in rs])
        print(f"{label:<14} n={len(rs):>4}  MAE {np.mean(np.abs(p-aa)):.1f}pt  "
              f"方向命中 {np.mean((p>0)==(aa>0))*100:.1f}%  80%覆盖 {np.mean((aa>=lo)&(aa<=hi))*100:.1f}%")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 200,
        a[1] if len(a) > 1 else "w",
        int(a[2]) if len(a) > 2 else 52)
