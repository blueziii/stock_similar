# -*- coding: utf-8 -*-
"""通道消融：六个匹配维度里，谁在帮忙、谁在拖后腿。

现状权重：price 0.60 / vol 0.14 / amp 0.05 / kdj 0.05 / macd 0.05 / mkt 0.11（heavy 预设）
之前 optimize_weights.py 随机搜过 200 组，说"全在噪声内"，但那是粗搜索。
这里做逐项消融，看每个通道单独用、以及去掉之后的影响，判断现有权重合不合理。

用法：python scripts/ablation_lab.py [模板数]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "web"))
import lab
from lab import parts_for, spearman  # noqa
from engine import Engine, PRESETS, MAIN_H, TOP_N

W_LIST = (26,)
HEAVY = PRESETS["heavy"]
CH = ("price", "vol", "amp", "kdj", "macd", "mkt")


def combine(parts, wts, n):
    num = np.zeros(n); den = np.zeros(n)
    for ch, wc in wts.items():
        if wc <= 0 or ch not in parts:
            continue
        arr = parts[ch]
        ok = np.isfinite(arr)
        num[ok] += wc * arr[ok]
        den[ok] += wc
    return np.where(den > 0, num / np.maximum(den, 1e-12), -2.0)


def run(N=150, period="w", L=52, seed=1234):
    lab.W_LIST = W_LIST
    E = Engine(period)
    d = E.get(period)
    W = MAIN_H[period]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    schemes = {"现状（heavy）": dict(HEAVY)}
    for ch in CH:
        s = {k: v for k, v in HEAVY.items() if k != ch and v > 0}
        schemes[f"去掉 {ch}"] = s
        schemes[f"只用 {ch}"] = {ch: 1.0}

    out = {k: [] for k in schemes}
    done, t0 = 0, time.time()
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < L + 160:
            continue
        lo, hi = int(ok[0]) + L, int(ok[-1]) - 160
        if hi <= lo:
            continue
        i1 = int(rng.integers(lo, hi))
        got = parts_for(d, j0, i1 - L + 1, i1, L, HEAVY)
        if got is None:
            continue
        parts, si, ci = got
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        if not np.isfinite(act):
            continue
        for nm, wts in schemes.items():
            sc = combine(parts, wts, len(ci))
            okf = (si + W) < d.T
            if okf.sum() < TOP_N * 2:
                continue
            e, j, sc2 = si[okf], ci[okf], sc[okf]
            fv = np.expm1(d.Lg[e + W, j].astype(np.float64)
                          - d.Lg[e, j].astype(np.float64)) * 100
            fin = np.isfinite(fv)
            if fin.sum() < TOP_N:
                continue
            fv, sc3 = fv[fin], sc2[fin]
            sel = np.argsort(-sc3)[:TOP_N]
            out[nm].append((float(np.median(fv[sel])), act))
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== {done} 个模板（{period}，模板 {L}，预测 {W}）===")
    print(f"{'方案':<18}{'样本':>5}{'MAE':>8}{'方向命中':>10}{'相关':>8}")
    rows = []
    for nm, arr in out.items():
        if len(arr) < 30:
            continue
        a = np.array(arr)
        p, act = a[:, 0], a[:, 1]
        rows.append((nm, len(a), np.mean(np.abs(p - act)),
                     np.mean((p > 0) == (act > 0)) * 100, spearman(p, act)))
    rows.sort(key=lambda r: r[2])
    for nm, n, mae, hit, cor in rows:
        print(f"{nm:<18}{n:>5}{mae:>8.2f}{hit:>9.1f}%{cor:>8.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 150)
