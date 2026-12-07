# -*- coding: utf-8 -*-
"""多因子原型：单因子截面 IC 扫描 + 等权组合与分层回测。

和形态匹配的区别：
- 目标是「未来 W 期超额收益」（个股收益 − 同期全市场中位），剔除大盘方向，只看相对强弱
- 特征是可解释的价量因子，不是「像不像」
- 验收只看横截面 rank IC 和分层单调性

特征全部从现有数据算，不需要新数据源：
  反转 rev1、动量 mom13/26/52、波动 vol20、量比、振幅、均线偏离 madev20/60、
  距 52 周高点回撤 dd52、KDJ 的 K、MACD 的 DIF/收盘

用法：python scripts/factor_lab.py [特征周期W] [模板数不适用] [时点数]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine

YEARS = ["2006", "2008", "2010", "2012", "2014", "2016", "2018", "2020", "2022", "2024"]
W = 13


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
    if ok.sum() < 50:
        return float("nan")
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def roll_max(x, k):
    T = x.shape[0]
    nb = T // k
    if nb == 0:
        return np.full_like(x, -np.inf)
    xr = x[:nb * k].reshape(nb, k, -1).copy()
    xr[~np.isfinite(xr)] = -np.inf
    pref = np.maximum.accumulate(xr, axis=1)
    suff = np.maximum.accumulate(xr[:, ::-1], axis=1)[:, ::-1]
    out = np.full_like(x, -np.inf)
    idx = np.arange(nb * k)
    b, o = idx // k, idx % k
    out[:nb * k] = pref[b, o]
    cross = (o <= k - 2) & (b > 0)
    if cross.any():
        tc = idx[cross]
        out[tc] = np.maximum(out[tc], suff[tc // k - 1, tc % k + 1])
    return out


def roll_mean(x, k):
    T, N = x.shape
    C1 = np.vstack([np.zeros((1, N)), np.cumsum(np.nan_to_num(x, nan=0.0), axis=0)])
    CM = np.vstack([np.zeros((1, N)), np.cumsum(np.isfinite(x).astype(float), axis=0)])
    s = C1[k:] - C1[:-k]
    n = CM[k:] - CM[:-k]
    out = np.full_like(x, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        out[k - 1:] = np.where(n > k * 0.8, s / np.maximum(n, 1e-9), np.nan)
    return out


def roll_std(x, k):
    T, N = x.shape
    z = np.nan_to_num(x, nan=0.0)
    m = np.isfinite(x).astype(float)
    C1 = np.vstack([np.zeros((1, N)), np.cumsum(z, axis=0)])
    C2 = np.vstack([np.zeros((1, N)), np.cumsum(z * z, axis=0)])
    CM = np.vstack([np.zeros((1, N)), np.cumsum(m, axis=0)])
    n = CM[k:] - CM[:-k]
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = (C1[k:] - C1[:-k]) / np.maximum(n, 1e-9)
        var = (C2[k:] - C2[:-k]) / np.maximum(n, 1e-9) - mu * mu
    out = np.full_like(x, np.nan)
    with np.errstate(invalid="ignore"):
        out[k - 1:] = np.where(n > k * 0.8, np.sqrt(np.maximum(var, 0)), np.nan)
    return out


def build_features(d):
    Lg = d.Lg.astype(np.float64)
    T, N = Lg.shape
    F = {}

    def pad(k, core):
        o = np.full((T, N), np.nan)
        o[k:] = core
        return o

    r = np.full_like(Lg, np.nan)
    r[1:] = Lg[1:] - Lg[:-1]
    F["反转1周"] = -r
    for k in (13, 26, 52):
        F[f"动量{k}"] = pad(k, Lg[k:] - Lg[:-k])
    F["波动20"] = roll_std(r, 20)
    F["均线偏离20"] = Lg - roll_mean(Lg, 20)
    F["均线偏离60"] = Lg - roll_mean(Lg, 60)
    mx = roll_max(Lg, 52)
    F["距高点回撤52"] = np.where(np.isfinite(Lg) & np.isfinite(mx), Lg - mx, np.nan)
    # feat: (N,T,4) = vol(量比) / amp(振幅) / kdj / macd
    if d.feat is not None:
        for i, name in enumerate(("量比", "振幅", "KDJ_K", "MACD")):
            F[name] = np.asarray(d.feat[:, :, i], dtype=np.float64).T
    return F


def pick_t0(d, year):
    idx = [i for i, s in enumerate(d.dates) if s.startswith(year + "W")]
    if not idx:
        return None
    t0 = idx[0] + 20
    if t0 < 260 or t0 + W >= d.T:
        return None
    return t0


def zscore_cross(v):
    ok = np.isfinite(v)
    if ok.sum() < 100:
        return np.full_like(v, np.nan)
    mu, sd = np.nanmean(v), np.nanstd(v)
    if not np.isfinite(sd) or sd < 1e-12:
        return np.full_like(v, np.nan)
    z = (v - mu) / sd
    return np.clip(z, -3, 3)


def main(n_year=None):
    E = Engine("w")
    d = E.get("w")
    T, N = d.T, d.N
    print("构建特征…", flush=True)
    t0 = time.time()
    F = build_features(d)
    print(f"  {len(F)} 个特征，用时 {time.time()-t0:.0f}s", flush=True)

    # 目标：未来 W 期超额收益（相对全市场中位）
    fwd = np.full((T, N), np.nan)
    fwd[:-W] = np.expm1(Lgdiff := (d.Lg[W:].astype(np.float64) - d.Lg[:-W].astype(np.float64))) * 100
    with np.errstate(invalid="ignore"):
        med = np.nanmedian(fwd, axis=1, keepdims=True)
    exc = fwd - med

    rows = []
    for year in (YEARS[-n_year:] if n_year else YEARS):
        t = pick_t0(d, year)
        if t is None:
            continue
        y = exc[t]
        ok = np.isfinite(y)
        if ok.sum() < 200:
            continue
        ics, score_sum, cnt = {}, np.zeros(N), np.zeros(N)
        for name, M in F.items():
            v = M[t]
            z = zscore_cross(v)
            okf = ok & np.isfinite(z)
            if okf.sum() < 200:
                continue
            ics[name] = spearman(z[okf], y[okf])
            zf = np.where(okf, z, np.nan)
            # 等权组合用「全样本统一符号」不方便，这里先按当期 IC 符号做组合（有轻微前视，仅作上限参考）
            score_sum = np.nansum([score_sum, zf * np.sign(ics[name])], axis=0)
            cnt = cnt + np.isfinite(zf)
        with np.errstate(invalid="ignore", divide="ignore"):
            comb = np.where(cnt > 3, score_sum / np.maximum(cnt, 1), np.nan)
        okc = ok & np.isfinite(comb)
        ic_comb = spearman(comb[okc], y[okc])
        q = np.quantile(comb[okc], [0.2, 0.4, 0.6, 0.8])
        grp = np.digitize(comb[okc], q)
        g = [float(np.mean(y[okc][grp == k])) for k in range(5)]
        rows.append(dict(year=year, ics=ics, ic=ic_comb, g=g, n=int(okc.sum())))
        top = sorted(ics.items(), key=lambda kv: -abs(kv[1]))[:4]
        print(f"{year}({d.dates[t]}) n={okc.sum():>4} 组合IC={ic_comb:+.3f} "
              f"分层={['%+.1f' % x for x in g]} 最强因子: "
              + " ".join(f"{k}{v:+.3f}" for k, v in top), flush=True)

    print("\n=== 单因子 IC（跨时点均值 / IR / IC>0 占比）===")
    names = [n for n in F if all(n in r["ics"] for r in rows)]
    stat = []
    for n in names:
        a = np.array([r["ics"][n] for r in rows], dtype=float)
        a = a[np.isfinite(a)]
        if len(a) < 3:
            continue
        stat.append((n, a.mean(), a.mean() / (a.std(ddof=1) + 1e-9), np.mean(np.sign(a) > 0) * 100, len(a)))
    stat.sort(key=lambda x: -abs(x[1]))
    print(f"{'因子':<12}{'IC均值':>9}{'IR':>8}{'IC>0占比':>10}{'时点':>6}")
    for n, m, ir, pos, k in stat:
        print(f"{n:<12}{m:>+9.3f}{ir:>8.2f}{pos:>9.0f}%{k:>6}")

    ic = np.array([r["ic"] for r in rows], dtype=float)
    ic = ic[np.isfinite(ic)]
    print(f"\n=== 等权组合（按当期 IC 符号，含前视，仅作上限）===")
    print(f"  IC 均值 {ic.mean():+.3f}  标准差 {ic.std(ddof=1):.3f}  IR {ic.mean()/ic.std(ddof=1):.2f}  "
          f"t 值 {ic.mean()/(ic.std(ddof=1)/np.sqrt(len(ic))):.2f}  IC>0 {np.mean(ic>0)*100:.0f}%")
    gg = np.array([r["g"] for r in rows])
    gm = gg.mean(axis=0)
    print("  五档超额收益：" + "  ".join(f"Q{i+1} {gm[i]:+.2f}pt" for i in range(5)))
    print(f"  多空 Q5-Q1 {gm[4]-gm[0]:+.2f}pt，单调时点占比 {np.mean(np.all(np.diff(gg, axis=1) > 0, axis=1))*100:.0f}%")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else None)
