# -*- coding: utf-8 -*-
"""市场基准怎么构造最好：等权均值 / 成交额加权 / 横截面中位。

base_at 决定预测里「大盘那一段」（fmed = bmed + emed），现在用的是等权横截面均值。
A 股等权指数和小盘股高度相关，市值/成交额加权会更接近「主流指数」的走势，两者差别很大。

用法：python scripts/market_lab.py [模板数] [周期]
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
DATA = os.path.join(HERE, "..", "data")


def bases(d, W):
    """三种口径的「第 t 期之后 W 期」市场收益（对数）"""
    Lg = d.Lg.astype(np.float64)
    a = np.full_like(Lg, np.nan)
    a[:-W] = Lg[W:] - Lg[:-W]
    fin = np.isfinite(a)
    with np.errstate(invalid="ignore"):
        eq = np.nanmean(a, axis=1)
        med = np.nanmedian(a, axis=1)
    # 成交额加权：量 × 复权价
    amt = np.full(Lg.shape, np.nan)
    vp = os.path.join(DATA, "vlm_w.npy")
    if os.path.exists(vp):
        V = np.load(vp)
        if V.shape == Lg.shape:
            with np.errstate(invalid="ignore"):
                amt = np.exp(Lg) * np.where(np.isfinite(V) & (V > 0), V, np.nan)
    wsum = np.nansum(np.where(fin, amt, 0.0), axis=1)
    num = np.nansum(np.where(fin, a * amt, 0.0), axis=1)
    aw = np.where(wsum > 0, num / np.maximum(wsum, 1e-30), np.nan)
    return {"等权均值": eq, "中位数": med, "成交额加权": aw}


def run(N=150, period="w", L=52, seed=1234):
    lab.W_LIST = W_LIST
    E = Engine(period)
    d = E.get(period)
    W = MAIN_H[period]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    B = bases(d, W)
    print("大盘基准的口径差异（全样本标准差 / 与等权的相关）：")
    for k, v in B.items():
        ok = np.isfinite(v) & np.isfinite(B["等权均值"])
        cor = np.corrcoef(v[ok], B["等权均值"][ok])[0, 1] if ok.sum() > 100 else float("nan")
        print(f"  {k:<8} 标准差 {np.nanstd(v)*100:5.2f}pt　与等权相关 {cor:+.4f}")

    per = {k: [] for k in list(B) + ["合成_等权", "合成_成交额", "合成_中位"]}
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
        got = parts_for(d, j0, i1 - L + 1, i1, L, PRESETS["heavy"])
        if got is None:
            continue
        parts, si, ci = got
        sc = np.zeros(len(ci))
        num = np.zeros(len(ci)); den = np.zeros(len(ci))
        for ch, wc in PRESETS["heavy"].items():
            if wc <= 0 or ch not in parts:
                continue
            arr = parts[ch]; o = np.isfinite(arr)
            num[o] += wc * arr[o]; den[o] += wc
        sc = np.where(den > 0, num / np.maximum(den, 1e-12), -2.0)
        okf = (si + W) < d.T
        if okf.sum() < TOP_N * 3:
            continue
        e, j = si[okf], ci[okf]
        fv = np.expm1(d.Lg[e + W, j].astype(np.float64) - d.Lg[e, j].astype(np.float64)) * 100
        fin = np.isfinite(fv)
        if fin.sum() < TOP_N * 3:
            continue
        fv = fv[fin]
        si2 = si[okf][fin]
        sc2 = sc[okf][fin]
        sel = np.argsort(-sc2)[:TOP_N]
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        if not np.isfinite(act):
            continue
        rr = fv[sel]
        # 各口径的大盘基准（候选片段结束点之后）与超额
        for k, arr in B.items():
            bb = np.expm1(arr[si2[sel]]) * 100
            m = np.isfinite(bb)
            if m.sum() < 5:
                continue
            bm = float(np.median(bb[m]))
            ex = rr[m] - bb[m]
            em = float(np.median(ex))
            per[k].append((bm, act))                 # 只预测大盘
            tag = "等权" if k == "等权均值" else ("成交额" if k == "成交额加权" else "中位")
            per[f"合成_{tag}"].append((bm + em, act))  # 大盘 + 超额
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== {done} 个模板（{period}，模板 {L}，预测 {W}）===")
    print(f"{'口径':<22}{'MAE':>8}{'方向命中':>10}{'相关':>8}")
    for k in ("等权均值", "中位数", "成交额加权", "合成_等权", "合成_中位", "合成_成交额"):
        arr = per.get(k) or []
        if len(arr) < 30:
            continue
        a = np.array(arr)
        p, ac = a[:, 0], a[:, 1]
        print(f"{k:<22}{np.mean(np.abs(p-ac)):>8.2f}"
              f"{np.mean((p>0)==(ac>0))*100:>9.1f}%{spearman(p, ac):>8.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 150,
        a[1] if len(a) > 1 else "w")
