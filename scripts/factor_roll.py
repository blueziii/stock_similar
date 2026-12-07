# -*- coding: utf-8 -*-
"""多因子验证（无前视 + 规模中性化）。

相比 factor_lab.py 的两点升级：
1. 权重只用「过去时点」估（rolling），没有前视
2. 做规模/流动性中性化：用成交额（复权价 × 成交量）的 52 周均值当代理，
   把打分对 log 成交额做截面回归取残差，剔除「小盘/低流动性」暴露
   另外剔除上市不足 52 周的新股

同时报告中性化前后的 IC，看清信号有多少是规模暴露带来的。

用法：python scripts/factor_roll.py [是否中性化 1/0]
"""
import os, sys
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from factor_lab import (build_features, pick_t0, zscore_cross, spearman,
                        roll_mean, YEARS, W)  # noqa
from engine import Engine

TRAIN_MIN = 3


def neutralize(sc, ctrl):
    """打分对控制变量做截面回归，取残差"""
    ok = np.isfinite(sc) & np.isfinite(ctrl)
    out = np.full_like(sc, np.nan)
    if ok.sum() < 100:
        return out
    x, y = ctrl[ok], sc[ok]
    if np.std(x) < 1e-12:
        out[ok] = y
        return out
    b1, b0 = np.polyfit(x, y, 1)
    out[ok] = y - (b0 + b1 * x)
    return out


def main(use_neu=True):
    E = Engine("w")
    d = E.get("w")
    T, N = d.T, d.N
    F = build_features(d)
    print(f"特征 {len(F)} 个", flush=True)

    vp = os.path.join(HERE, "..", "data", "vlm_w.npy")
    V = np.load(vp) if os.path.exists(vp) else None
    if V is None:
        print("缺少 vlm_w.npy，跳过中性化")
        use_neu = False
    size = age = None
    if V is not None:
        Lg = d.Lg.astype(np.float64)
        amt = np.exp(np.clip(Lg, -8, 8)) * np.where(np.isfinite(V), V, np.nan)
        amt[~np.isfinite(amt)] = np.nan
        size = np.log(np.maximum(roll_mean(amt, 52), 1.0))
        age = np.cumsum(np.isfinite(Lg).astype(np.int32), axis=0)

    fwd = np.full((T, N), np.nan)
    fwd[:-W] = np.expm1(d.Lg[W:].astype(np.float64) - d.Lg[:-W].astype(np.float64)) * 100
    with np.errstate(invalid="ignore"):
        exc = fwd - np.nanmedian(fwd, axis=1, keepdims=True)

    hist = {n: [] for n in F}
    rows = []
    for year in YEARS:
        t = pick_t0(d, year)
        if t is None:
            continue
        ok = np.isfinite(exc[t])
        if age is not None:
            ok = ok & (age[t] >= 52)
        if ok.sum() < 200:
            continue
        Z, ics = {}, {}
        for name, M in F.items():
            z = zscore_cross(M[t])
            okf = ok & np.isfinite(z)
            if okf.sum() < 200:
                continue
            Z[name] = np.where(okf, z, np.nan)
            ics[name] = spearman(z[okf], exc[t][okf])

        if len(hist.get("量比", [])) >= TRAIN_MIN and len(Z) >= 6:
            w = {n: float(np.mean(hist[n])) for n in Z if hist[n]}
            score = np.zeros(N); cnt = np.zeros(N)
            for n, wi in w.items():
                score = score + np.nan_to_num(Z[n], nan=0.0) * wi
                cnt = cnt + np.isfinite(Z[n]).astype(float)
            keep = ok & (cnt >= len(w) * 0.6)
            sc = np.where(keep, score / np.maximum(cnt, 1), np.nan)
            sc_n = neutralize(sc, zscore_cross(size[t])) if use_neu else sc
            for tag, s in (("原始", sc), ("中性化", sc_n)):
                okc = keep & np.isfinite(s)
                if okc.sum() < 200:
                    continue
                ic = spearman(s[okc], exc[t][okc])
                q = np.quantile(s[okc], [0.2, 0.4, 0.6, 0.8])
                grp = np.digitize(s[okc], q)
                g = [float(np.mean(exc[t][okc][grp == k])) for k in range(5)]
                rows.append(dict(year=year, tag=tag, ic=ic, g=g, n=int(okc.sum())))
                if tag == ("中性化" if use_neu else "原始"):
                    print(f"{year}({d.dates[t]}) n={okc.sum():>4} "
                          f"IC原={rows[-2]['ic'] if len(rows) > 1 else float('nan'):+.3f} "
                          f"IC中={ic:+.3f} 分层={['%+.1f' % x for x in g]}", flush=True)
        for n in Z:
            if np.isfinite(ics.get(n, np.nan)):
                hist[n].append(ics[n])

    for tag in ("原始", "中性化"):
        rs = [r for r in rows if r["tag"] == tag]
        if len(rs) < 3:
            continue
        ic = np.array([r["ic"] for r in rs])
        gg = np.array([r["g"] for r in rs])
        gm = gg.mean(axis=0)
        print(f"\n=== {tag}：{len(rs)} 个时点 ===")
        print(f"  IC 均值 {ic.mean():+.3f}  IR {ic.mean()/ic.std(ddof=1):.2f}  "
              f"t 值 {ic.mean()/(ic.std(ddof=1)/np.sqrt(len(ic))):.2f}  IC>0 {np.mean(ic>0)*100:.0f}%")
        print("  五档超额：" + "  ".join(f"Q{i+1} {gm[i]:+.2f}pt" for i in range(5)))
        print(f"  多空 {gm[4]-gm[0]:+.2f}pt/{W}周  单调时点 {np.mean(np.all(np.diff(gg,axis=1)>0,axis=1))*100:.0f}%")
    print("\n（Q1 = 打分最低，Q5 = 打分最高）")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(bool(int(a[0])) if a else True)
