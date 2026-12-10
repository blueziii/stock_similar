# -*- coding: utf-8 -*-
"""同样的覆盖率下，带能不能更窄？——只取决于 σ 预测得准不准。

带宽的公式是 `lo/hi = 中心 × exp(z_k · σ · √k)`：
  · z_k 由**名义覆盖率**决定（80% 就必须张到 80% 的分位，改不了）；
  · k 是期限（改不了）；
  · **唯一能压的是 σ** —— 如果 σ 的预测误差更小，同样覆盖率下带宽就更窄。

所以这里不是"调参把带捏窄"，而是**换一个更好的波动预测**，再用同一套口径验收：

    A. EWMA(λ)                     现在线上用的（λ 按周期：日 0.94 / 周 0.988 / 月 0.99）
    B. HAR 型（短/中/长已实现波动）  σ̂ = exp(b0 + b1·lnRV5 + b2·lnRV22 + b3·lnRV66)，
                                    每个 k 单独拟合，只用训练段（因果）
    C. HAR + EWMA 一起             两套一起进回归，看 EWMA 是否还有增量

评分（全部在**同一批样本外时点**上，z 都用训练段分位标定到名义 80%）：
  · 实测覆盖率（应≈80%，谁低谁就是"漏"）
  · **平均带宽**（相对起点价，%）——同样覆盖下越小越好
  · Winkler 分数（宽度 + 漏的惩罚，越小越好）

如果 B 或 C 能把"同样覆盖率下的带宽"压下来，就换它；压不下来，就说明**现有信息下
带宽已经到底了**，"更窄又不漏"不存在。

用法：
    python scripts/band_sigma_test.py --period w --H 26
    python scripts/band_sigma_test.py            # w26 / d20 / d60
"""
import os
import sys
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData  # noqa: E402
from trend.trajectory_forecast import ewma_sigma  # noqa: E402

ALPHA = 0.2          # 名义 80%


def _folds(td, H, folds=3, stride=3):
    T = td.d.T
    ud = np.unique(np.arange(80, T - H - 1))[::stride]
    if len(ud) < (folds + 2) * 5:
        return []
    cuts = np.array_split(ud, folds + 2)
    return [dict(start=int(cuts[b][0]), end=int(cuts[b + 1][0]) if b < folds + 1 else int(T))
            for b in range(2, folds + 2)]


def rv_features(Lg, t, windows=(5, 22, 66)):
    """t 时点的已实现波动（用 <= t 的收益平方均值），返回 log 值。"""
    out = []
    for w in windows:
        lo = max(1, t - w + 1)
        r = np.diff(Lg[lo - 1:t + 1], axis=0)
        v = np.nanmean(r ** 2, axis=0)
        out.append(np.log(np.maximum(v, 1e-12)))
    return out


def sigma_range(d, lam):
    """用**最高/最低价**估的逐期波动（Parkinson 与 Garman–Klass），再做 EWMA。

    同样是"已知信息"，但区间估计量的效率比收盘价-收盘价高 2~5 倍：
        Parkinson:  v = ln(H/L)² / (4·ln2)
        Garman-Klass: v = 0.5·ln(H/L)² − (2·ln2 − 1)·ln(C/O)²
    返回 (T, N) 的两个 σ 序列（σ_park, σ_gk）。
    """
    O = np.asarray(d.ohlc[:, :, 0], dtype=np.float64).T   # (T, N)
    H = np.asarray(d.ohlc[:, :, 1], dtype=np.float64).T
    L = np.asarray(d.ohlc[:, :, 2], dtype=np.float64).T
    C = np.asarray(d.ohlc[:, :, 3], dtype=np.float64).T
    T, N = O.shape
    with np.errstate(invalid="ignore", divide="ignore"):
        hl = np.log(np.maximum(H, 1e-9) / np.maximum(L, 1e-9))
        co = np.log(np.maximum(C, 1e-9) / np.maximum(O, 1e-9))
    vp = hl ** 2 / (4.0 * np.log(2.0))
    vg = 0.5 * hl ** 2 - (2.0 * np.log(2.0) - 1.0) * co ** 2
    out = []
    for v in (vp, vg):
        cur = np.zeros(N)
        n = np.zeros(N, dtype=int)
        s = np.full((T, N), np.nan)
        for t in range(T):
            vt = v[t]
            ok = np.isfinite(vt) & (vt > 0)
            cur[ok] = lam * cur[ok] + (1.0 - lam) * vt[ok]
            n[ok] += 1
            s[t] = np.where(n >= 40, np.sqrt(np.maximum(cur, 1e-14)), np.nan)
        out.append(s)
    return out


def build_samples(td, H, stride, ks):
    """(时点 i, 股票 j, k, 实际累计收益 r_k, σ_EWMA, 特征 [lnRV5, lnRV22, lnRV66])"""
    d = td.d
    Lg = np.asarray(d.Lg, dtype=np.float64)
    sig = ewma_sigma(d, td.period)
    recs = []
    for fd in _folds(td, H, stride=stride):
        for i in range(int(fd["start"]), int(min(fd["end"], d.T - H))):
            if i < 70:
                continue
            ok = np.isfinite(Lg[i]) & np.isfinite(Lg[i + H])
            if ok.sum() < 200:
                continue
            idx = np.flatnonzero(ok)
            if idx.size > 400:
                idx = idx[:: max(1, idx.size // 400)][:400]
            s = sig[i, idx]
            good = np.isfinite(s) & (s > 1e-6)
            idx, s = idx[good], s[good]
            if idx.size < 100:
                continue
            f5, f22, f66 = rv_features(Lg, i)
            f5, f22, f66 = f5[idx], f22[idx], f66[idx]
            okf = np.isfinite(f5) & np.isfinite(f22) & np.isfinite(f66)
            idx, s = idx[okf], s[okf]
            f5, f22, f66 = f5[okf], f22[okf], f66[okf]
            if idx.size < 100:
                continue
            for k in ks:
                if i + k >= d.T:
                    continue
                r = Lg[i + k, idx] - Lg[i, idx]
                okk = np.isfinite(r)
                if okk.sum() < 100:
                    continue
                recs.append(dict(i=int(i), k=int(k), r=r[okk], s=s[okk], idx=idx[okk],
                                 X=np.column_stack([np.ones(int(okk.sum())),
                                                    f5[okk], f22[okk], f66[okk],
                                                    np.log(s[okk])])))
    return recs


def fit_har(X, r, k):
    """拟合 ln(σ̂_k) = b·[1, lnRV5, lnRV22, lnRV66, lnσ_ewma]；目标 = ln(|r_k|/√k)。"""
    y = np.log(np.maximum(np.abs(r) / np.sqrt(k), 1e-9))
    # 只用切片里的列（对 C 档去掉 lnσ）
    b, *_ = np.linalg.lstsq(X, y, rcond=None)
    return b


def apply_beta(Xs, b):
    return np.exp(Xs @ b)


def run(period, H, stride=None):
    stride = stride or (3 if period != "d" else 10)
    td = TrendData(period)
    ks = [1, 2, 4, 8, 13, 20, 26]
    from trend.trajectory_forecast import EWMA_LAM
    sp, sg = sigma_range(td.d, EWMA_LAM.get(period, 0.94))
    recs = build_samples(td, H, stride, ks)
    for rec in recs:                       # 把 OHLC 口径的 σ 挂到每条样本上
        rec["sp"] = sp[rec["i"]][rec["idx"]]
        rec["sg"] = sg[rec["i"]][rec["idx"]]
    if not recs:
        print("%s H=%d 样本不足" % (period, H))
        return None
    by_k = {}
    for rec in recs:
        by_k.setdefault(rec["k"], []).append(rec)
    rows = []
    for k in ks:
        items = by_k.get(k) or []
        if sum(x["r"].size for x in items) < 3000:
            continue
        rr = np.concatenate([x["r"] for x in items])
        ss = np.concatenate([x["s"] for x in items])
        spp = np.concatenate([x["sp"] for x in items])
        sgg = np.concatenate([x["sg"] for x in items])
        XX = np.vstack([x["X"] for x in items])
        dd = np.concatenate([[x["i"]] * x["r"].size for x in items])
        ok = np.isfinite(rr) & np.isfinite(ss) & np.isfinite(XX).all(axis=1)
        rr, ss, XX, dd, spp, sgg = rr[ok], ss[ok], XX[ok], dd[ok], spp[ok], sgg[ok]
        uu = np.unique(dd)
        cut = uu[int(len(uu) * 0.6)]
        tr, te = dd < cut, dd >= cut
        if tr.sum() < 3000 or te.sum() < 1000:
            continue

        # A. EWMA
        sA_tr, sA_te = ss[tr], ss[te]
        # B. HAR（不含 lnσ）
        bB = fit_har(XX[tr][:, :4], rr[tr], k)
        sB_tr, sB_te = apply_beta(XX[tr][:, :4], bB), apply_beta(XX[te][:, :4], bB)
        # C. HAR + EWMA
        bC = fit_har(XX[tr], rr[tr], k)
        sC_tr, sC_te = apply_beta(XX[tr], bC), apply_beta(XX[te], bC)

        rec = {"k": k}
        for tag, (st, se) in (("A_EWMA", (sA_tr, sA_te)), ("B_HAR", (sB_tr, sB_te)),
                              ("C_HAR+EWMA", (sC_tr, sC_te)),
                              ("D_Parkinson", (spp[tr], spp[te])),
                              ("E_GarmanKlass", (sgg[tr], sgg[te]))):
            # u = r/(σ√k)，z 用训练段分位，域外按同一口径评
            u_tr = rr[tr] / (st * np.sqrt(k))
            u_te = rr[te] / (se * np.sqrt(k))
            zlo, zhi = np.quantile(u_tr, [ALPHA / 2, 1 - ALPHA / 2])
            cov = float(np.mean((u_te >= zlo) & (u_te <= zhi)))
            # 带宽换算成"相对起点价"，便于三个 σ 之间比较
            p0 = np.exp(np.zeros(1))  # 相对量：σ·√k·(zhi-zlo)
            width = float(np.mean(se * np.sqrt(k) * (zhi - zlo)) * 100)
            over = np.maximum(u_te - zhi, 0) + np.maximum(zlo - u_te, 0)
            wink = float(np.mean((zhi - zlo) + 2.0 / (1 - ALPHA) * over))
            # σ 的预测误差（对 ln|r_k|/√k 的 MAE，越低说明 σ 越准）
            mae = float(np.mean(np.abs(np.log(np.maximum(se * np.sqrt(k), 1e-9))
                                       - np.log(np.maximum(np.abs(rr[te]) / np.sqrt(k), 1e-9)))))
            rec[tag] = dict(cov=round(cov * 100, 1), width=round(width, 2),
                            winkler=round(wink, 3), sigma_mae=round(mae, 3))
        rows.append(rec)

    if not rows:
        print("%s H=%d 各 k 样本不足" % (period, H))
        return None
    print("\n=== %s H=%d（名义 80%%，训练段前 60%% 标定 z，后 40%% 检验）===" % (period, H))
    print("  %-3s %-11s %8s %9s %9s %8s" % ("k", "σ 口径", "覆盖率", "平均带宽%", "Winkler", "σ误差"))
    for r in rows:
        for tag in ("A_EWMA", "B_HAR", "C_HAR+EWMA", "D_Parkinson", "E_GarmanKlass"):
            v = r[tag]
            print("  %-3d %-11s %7.1f%% %8.2f %9.3f %8.3f" % (
                r["k"], tag, v["cov"], v["width"], v["winkler"], v["sigma_mae"]))
    for tag in ("A_EWMA", "B_HAR", "C_HAR+EWMA", "D_Parkinson", "E_GarmanKlass"):
        cov = np.mean([r[tag]["cov"] for r in rows])
        wid = np.mean([r[tag]["width"] for r in rows])
        wink = np.mean([r[tag]["winkler"] for r in rows])
        print("  合计 %-11s 覆盖 %.1f%%　平均带宽 %.2f%%　Winkler %.3f" % (tag, cov, wid, wink))
    return dict(period=period, H=H, rows=rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default=None)
    ap.add_argument("--H", type=int, default=None)
    a = ap.parse_args()
    cfgs = [(a.period, a.H)] if a.period else [("w", 26), ("d", 20), ("d", 60)]
    for p, H in cfgs:
        run(p, H)


