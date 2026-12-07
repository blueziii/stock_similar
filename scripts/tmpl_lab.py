# -*- coding: utf-8 -*-
"""扫模板长度：同一个预测档位下，用多长的历史窗口做形态比对最准。

之前的实验固定了模板长度（周线 52 周），只调了预测时长。
这里反过来：固定各周期的最优预测档位，扫模板长度。

用法：python scripts/tmpl_lab.py [每格模板数]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS, MAIN_H

LENGTHS = {"w": (13, 26, 52, 104), "d": (60, 120, 250), "m": (6, 12, 24, 36)}
_ENG = {}


def get(period):
    if period not in _ENG:
        _ENG[period] = Engine(period)
    return _ENG[period]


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


def test(period, L, N=80, seed=1234):
    """返回主档位下的 (n, MAE, 方向命中, 相关, 覆盖)"""
    E = get(period)
    d = E.get(period)
    w = PRESETS["heavy"]
    W = MAIN_H[period]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)
    rec = []
    done = 0
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        need = L + max(60, W) + 20
        if len(ok) < need:
            continue
        lo, hi = int(ok[0]) + L, int(ok[-1]) - max(60, W) - 10
        if hi <= lo:
            continue
        i1 = int(rng.integers(lo, hi))
        try:
            r = E.analog(period, code, i1 - L + 1, i1, 0.85, w=w, multi=False)
        except Exception:
            continue
        s = next((x for x in r["stats"] if x["W"] == W), None)
        if s is None or i1 + W >= d.T:
            continue
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        if not np.isfinite(act):
            continue
        rec.append((s.get("fmed", s["median"]), act,
                    s.get("fp10", s["p10"]), s.get("fp90", s["p90"])))
        done += 1
    if len(rec) < 30:
        return None
    a = np.array(rec)
    p, act, lo_, hi_ = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
    return (len(act), float(np.mean(np.abs(p - act))),
            float(np.mean((p > 0) == (act > 0)) * 100),
            spearman(p, act),
            float(np.mean((act >= lo_) & (act <= hi_)) * 100))


def main(N=80):
    for period in ("d", "w", "m"):
        print(f"\n=== {period} 周期（固定预测档位 {MAIN_H[period]}）===")
        print(f"{'模板长度':>8}{'样本':>6}{'MAE':>8}{'方向命中':>10}{'相关':>8}{'覆盖':>8}")
        best = None
        for L in LENGTHS[period]:
            t0 = time.time()
            r = test(period, L, N)
            if r is None:
                print(f"{L:>8}   样本不足")
                continue
            n, mae, hit, cor, cov = r
            print(f"{L:>8}{n:>6}{mae:>8.1f}{hit:>9.1f}%{cor:>8.3f}{cov:>7.1f}%"
                  f"  [{time.time()-t0:.0f}s]", flush=True)
            if best is None or cor > best[1]:
                best = (L, cor)
        if best:
            print(f"  → 相关最高的模板长度：{best[0]}（{best[1]:.3f}）")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 80)
