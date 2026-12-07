# -*- coding: utf-8 -*-
"""mkt 通道内部：5 个大盘状态维度，哪些真有用。

market_*.npy 的 5 维（都是全市场横截面统计）：
  0 mom   过去 20 期等权平均收益（趋势）
  1 disp  当期横截面收益标准差（分化）
  2 up    当期上涨股票占比（赚钱效应）
  3 amt   全市场量比均值（资金活跃度）
  4 above 价格在 60 期均线之上的股票占比（健康度）

mkt 现在占 30% 权重、是唯一真正重要的通道，但这 5 个维度从没被单独验证过。

用法：python scripts/mkt_lab.py [模板数]
"""
import os, sys, itertools, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "web"))
import lab
from lab import parts_for, spearman  # noqa
from engine import Engine, PRESETS, MAIN_H, TOP_N

W_LIST = (26,)
NAMES = ("mom", "disp", "up", "amt", "above")


def sim_matrix(mkt, mnow, idx, dims):
    """与 engine.mkt_sim 同口径，但只在指定维度上算距离"""
    mu = np.nanmean(mkt, axis=0)
    sd = np.nanstd(mkt, axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    dm = np.asarray(dims, dtype=int)
    a = (mkt[mnow][dm] - mu[dm]) / sd[dm]
    B = (mkt[np.asarray(idx)][:, dm] - mu[dm]) / sd[dm]
    d2 = np.nansum((B - a) ** 2, axis=1)
    s = np.exp(-np.sqrt(d2) / 2.0)
    bad = ~np.isfinite(B).all(axis=1) | ~np.isfinite(a).all()
    s = np.asarray(s, dtype=np.float32)
    s[bad] = np.nan
    return s


def combine(parts, wts, n):
    num = np.zeros(n); den = np.zeros(n)
    for ch, wc in wts.items():
        if wc <= 0 or ch not in parts:
            continue
        arr = parts[ch]; ok = np.isfinite(arr)
        num[ok] += wc * arr[ok]; den[ok] += wc
    return np.where(den > 0, num / np.maximum(den, 1e-12), -2.0)


def run(N=150, period="w", L=52, seed=1234):
    lab.W_LIST = W_LIST
    E = Engine(period)
    d = E.get(period)
    W = MAIN_H[period]
    mkt = np.load(os.path.join(HERE, "..", "data", f"market_{period}.npy")).astype(np.float64)
    print(f"market_{period}.npy: {mkt.shape}")

    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    subsets = {"全 5 维(现状)": (0, 1, 2, 3, 4)}
    for i, nm in enumerate(NAMES):
        subsets[f"只用 {nm}"] = (i,)
        subsets[f"去掉 {nm}"] = tuple(x for x in range(5) if x != i)
    for a_, b_ in itertools.combinations(range(5), 2):
        subsets[f"{NAMES[a_]}+{NAMES[b_]}"] = (a_, b_)
    BASE = dict(PRESETS["heavy"])

    out = {k: [] for k in subsets}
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
        got = parts_for(d, j0, i1 - L + 1, i1, L, BASE)
        if got is None:
            continue
        parts, si, ci = got
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        if not np.isfinite(act):
            continue
        okf = (si + W) < d.T
        if okf.sum() < TOP_N * 3:
            continue
        e, j = si[okf], ci[okf]
        fv_all = np.expm1(d.Lg[e + W, j].astype(np.float64) - d.Lg[e, j].astype(np.float64)) * 100
        fin = np.isfinite(fv_all)
        if fin.sum() < TOP_N * 3:
            continue
        fv = fv_all[fin]
        si2 = si[okf][fin]
        p2 = {k: v[okf][fin] for k, v in parts.items() if k != "mkt"}

        for nm, dims in subsets.items():
            pt = dict(p2)
            pt["mkt"] = sim_matrix(mkt, i1, si2, dims)
            sc = combine(pt, BASE, len(si2))
            sel = np.argsort(-sc)[:TOP_N]
            out[nm].append((float(np.median(fv[sel])), act))
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== {done} 个模板（{period}，模板 {L}，预测 {W}）===")
    rows = []
    for nm, arr in out.items():
        if len(arr) < 30:
            continue
        a = np.array(arr)
        p, ac = a[:, 0], a[:, 1]
        rows.append((nm, np.mean(np.abs(p - ac)),
                     np.mean((p > 0) == (ac > 0)) * 100, spearman(p, ac)))
    rows.sort(key=lambda r: r[1])
    print(f"{'维度子集':<20}{'MAE':>8}{'方向命中':>10}{'相关':>8}")
    for nm, mae, hit, cor in rows:
        print(f"{nm:<20}{mae:>8.2f}{hit:>9.1f}%{cor:>8.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 150)
