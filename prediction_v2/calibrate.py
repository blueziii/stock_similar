# -*- coding: utf-8 -*-
"""V2.2 校准引擎：点预测收缩 + 区间宽度 + 概率校准 + 最大回撤对照。

V2.1 的验收结论是「点预测没有方向能力、概率过度自信、区间宽度不对档位」。
V2.2 不去改相似度或分解（那已经被证明没信息），只做四件**统计校准**的事：

1. **点预测收缩**：`R̂ ← k·R̂`，k 在 [0, 1.2] 上按 MAE 网格搜索。
   V2.0 已经看到多数档位最优 k≈0，这里把它量化成系数。
2. **区间宽度**：`[k·R̂ + f·(p10 − R̂), k·R̂ + f·(p90 − R̂)]`，
   f 按「实际覆盖率 = 80%」网格搜索（f<1 收窄、f>1 放宽）。
3. **概率校准**：`p ← 0.5 + λ·(p − 0.5)`，λ 按 Brier 最小化；
   同时给出「恒为基础概率」的 Brier 作为必须打败的下限。
4. **最大回撤**：候选片段在同期内的最深回撤分布 vs 实际回撤，看 p10~p90 是否覆盖。

**所有系数都在「前段时点」上拟合，在「后段时点」上验收**（时间顺序切分，不是随机切分），
否则调系数这件事本身就会变成过拟合。

用法：
    python -m prediction_v2.calibrate            # 扫 data/predictions 下所有快照
    python -m prediction_v2.calibrate 0.6        # 指定拟合比例
"""
import os
import sys
import json
import glob

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from prediction_v2.schema import read_jsonl  # noqa: E402

PRED_DIR = os.path.join(ROOT, "data", "predictions")
CAL_PATH = os.path.join(ROOT, "data", "calibration_v2.json")
TARGET_COV = 0.80


# ---------- 基础指标 ----------
def mae(p, a):
    ok = np.isfinite(p) & np.isfinite(a)
    return float(np.mean(np.abs(p[ok] - a[ok]))) if ok.any() else float("nan")


def coverage(lo, hi, a):
    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(a)
    if not ok.any():
        return float("nan")
    return float(np.mean((a[ok] >= lo[ok]) & (a[ok] <= hi[ok])))


def brier(p, y):
    ok = np.isfinite(p) & np.isfinite(y)
    return float(np.mean((p[ok] - y[ok]) ** 2)) if ok.any() else float("nan")


def hit(p, a):
    ok = np.isfinite(p) & np.isfinite(a)
    return float(np.mean((p[ok] > 0) == (a[ok] > 0)))


# ---------- 拟合 ----------
def fit_k(pred, act, grid=np.arange(0.0, 1.21, 0.05)):
    best = (1.0, mae(pred, act))
    for k in grid:
        m = mae(k * pred, act)
        if m < best[1]:
            best = (float(k), m)
    return best


def fit_f(pred, lo, hi, act, k, grid=np.arange(0.4, 3.01, 0.05)):
    c = k * pred
    best, bd = 1.0, 9.9
    for f in grid:
        cov = coverage(c + f * (lo - pred), c + f * (hi - pred), act)
        if np.isfinite(cov) and abs(cov - TARGET_COV) < bd:
            best, bd = float(f), abs(cov - TARGET_COV)
    return best


def fit_lam(p, y, grid=np.arange(0.0, 1.01, 0.02)):
    best = (1.0, brier(p, y))
    for lam in grid:
        b = brier(0.5 + lam * (p - 0.5), y)
        if b < best[1]:
            best = (float(lam), b)
    return best


# ---------- 主流程 ----------
def _f(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load_series(path):
    recs = read_jsonl(path)
    if not recs:
        return None
    dates = sorted({r.as_of for r in recs})
    act, pred, lo, hi, up, mdd_p50, mdd_p10, mdd_p90, act_mdd, vz = ([] for _ in range(10))
    for r in recs:
        if r.actual_return is None:
            continue
        act.append(_f(r.actual_return))
        pred.append(_f(r.predicted_return))
        lo.append(_f(r.quantiles.get("p10")))
        hi.append(_f(r.quantiles.get("p90")))
        up.append(_f(r.up_probability))
        mdd_p50.append(_f(r.mdd_quantiles.get("p50")))
        mdd_p10.append(_f(r.mdd_quantiles.get("p10")))
        mdd_p90.append(_f(r.mdd_quantiles.get("p90")))
        act_mdd.append(_f(r.actual_mdd))
        vz.append(_f(r.vol_state.get("z")) if r.vol_state else np.nan)
    n = len(act)
    if n < 60:
        return None
    d = np.array(dates)
    out = dict(path=os.path.basename(path), n=n, dates=dates,
               W=int(getattr(recs[0], "horizon", 0) or 0),
               act=np.array(act), pred=np.array(pred),
               lo=np.array(lo), hi=np.array(hi), up=np.array(up),
               mdd50=np.array(mdd_p50), mdd10=np.array(mdd_p10),
               mdd90=np.array(mdd_p90), amdd=np.array(act_mdd),
               # 缺失的波动状态保持 NaN，不要当 z=0：0 的含义是"与自身历史中位一致"，不是"未知"。
               # 原来 `nan_to_num(nan=0)` 会把历史不足的股票当成"中等波动"参与分档标定。
               vz=np.array(vz, dtype=float),
               rdates=np.array([r.as_of for r in recs if r.actual_return is not None]))
    return out


def split_by_time(s, frac=0.6, purge=0):
    """按时间先后切分：前 frac 的时点拟合，后面的时点验收。

    `purge`（单位=唯一时点个数，应传预测档位 W）：拟合段最后 purge 个时点的**标签**
    会伸进验收段，必须剔掉。`rollcal.py` 早就按"标签已成熟"截断（`idx + W <= cut`），
    这里是同一份数据的同一个切分、原来却漏了 —— 验收段的覆盖率/BSS 因此偏乐观
    （实测同一份 w_26 快照：无 purge 的 n_fit=918，purged 版训练段 683 条，
    差 235 条 = 25.6% 的训练记录标签跨过了切点）。
    """
    dates = sorted(set(s["rdates"].tolist()))
    k = max(3, int(round(len(dates) * frac)))
    k = min(k, len(dates) - 2)
    di = {x: i for i, x in enumerate(dates)}
    # purge 的单位是"唯一时点个数"，只有在**连续**采样时才等于档位 W。
    # 验收快照往往只取 6~8 个时点（相隔几个月），此时按 W=26 去 purge 会把拟合段吃空
    # （实测 w_26：n_fit=0 → 所有系数回落 1.0，覆盖率就那么停在 67%）。
    # 折中：至少保留 3 个拟合时点，并在真的被降级时说出来。
    p_eff = int(max(0, min(int(purge), k - 3)))
    if int(purge) > 0 and p_eff < int(purge):
        print(f"  [split] 采样时点只有 {len(dates)} 个，purge 由 {int(purge)} 降为 {p_eff}"
              f"（否则拟合段为空）", flush=True)
    fit = np.array([(di[x] + p_eff <= k - 1) for x in s["rdates"]])
    hold = np.array([(di[x] >= k) for x in s["rdates"]])
    fit_d = set(dates[:k])
    hold_d = set(dates[k:])
    return fit, hold, fit_d, hold_d


def fit_mdd_g(cen, lo, hi, act_mdd, grid=np.arange(0.5, 4.01, 0.05)):
    """回撤区间宽度系数：把 (p10, p90) 相对中位拉开/收窄，使覆盖率接近 80%。

    回撤是负数，lo 更深、hi 更浅。乘法只改宽度不改中心。
    """
    ok = np.isfinite(cen) & np.isfinite(lo) & np.isfinite(hi) & np.isfinite(act_mdd)
    if ok.sum() < 50:
        return 1.0
    best, bd = 1.0, 9.9
    for g in grid:
        cov = coverage(cen[ok] + g * (lo[ok] - cen[ok]),
                       cen[ok] + g * (hi[ok] - cen[ok]), act_mdd[ok])
        if np.isfinite(cov) and abs(cov - TARGET_COV) < bd:
            best, bd = float(g), abs(cov - TARGET_COV)
    return best


def fit_f_by_vol(pred, lo, hi, act, k, vz, ngrp=3,
                 grid=np.arange(0.4, 3.01, 0.05)):
    """按个股波动状态分组标定区间宽度：低波 / 中波 / 高波各自的 f。

    V2.2 用一个统一的 f，样本外段 13 周和日线仍然只有 71~75% —— 说明宽度问题
    不是"整体缩放没调好"，而是不同波动状态下的宽度需求不一样。
    分组边界用拟合段的分位数定，再原样套到验收段上（避免用验收段的信息）。
    """
    ok = np.isfinite(pred) & np.isfinite(lo) & np.isfinite(hi) & np.isfinite(act)
    # 波动状态可能整段缺失（历史不够、或该档位的快照里 vol_state 为 null）：
    # 这时 `qs` 为空 → `edges` 只有 [-inf, +inf] → `edges[g+1]` 越界直接 IndexError，
    # 整个 calibrate 中断（实测 m_3 的快照就是这样）。缺就不分组，全部回落 1.0。
    n_fin = int(np.isfinite(vz[ok]).sum()) if ok.any() else 0
    if n_fin < 40 * ngrp:
        return [1.0] * ngrp, []
    qs = np.nanquantile(vz[ok], np.linspace(0, 1, ngrp + 1)[1:-1])
    edges = [-np.inf] + list(qs) + [np.inf]
    out = []
    for g in range(ngrp):
        sel = ok & (vz >= edges[g]) & (vz < edges[g + 1])
        if sel.sum() < 40:
            out.append(1.0)
            continue
        out.append(fit_f(pred[sel], lo[sel], hi[sel], act[sel], k, grid))
    return out, [float(e) for e in edges[1:-1]]


def vol_group_of(vz, edges):
    g = np.zeros(len(vz), dtype=int)
    for i, e in enumerate(edges):
        g = g + (vz >= e).astype(int)
    return np.where(np.isfinite(vz), g, -1)      # -1 = 波动状态未知（系数回落到 1.0，不缩放）


def interval_score(lo, hi, a, alpha=0.2):
    """Winkler / interval score（越低越好）：宽度 + 落在区间外的惩罚。

    IS = (hi−lo) + (2/α)·max(lo−y, 0) + (2/α)·max(y−hi, 0)，α=0.2 对应 80% 区间。
    只看覆盖率会奖励"把区间拉到很宽"，这个指标把宽度也罚进去。
    """
    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(a)
    if not ok.any():
        return float("nan")
    lo, hi, a = lo[ok], hi[ok], a[ok]
    return float(np.mean((hi - lo) + (2 / alpha) * np.maximum(lo - a, 0)
                         + (2 / alpha) * np.maximum(a - hi, 0)))


def fit_f_cont(pred, lo, hi, act, k, vz, target=TARGET_COV):
    """**连续**的波动条件化区间宽度：f(z) = c · exp(b·z)。

    做法：先看"实际偏离 / 预测半宽"这个比值随波动状态 z 怎么变（对数线性回归取 b），
    再用拟合段的整体覆盖率标定尺度 c（使 80% 覆盖）。分档会浪费样本，连续函数只用两个参数。
    """
    ok = (np.isfinite(pred) & np.isfinite(lo) & np.isfinite(hi) & np.isfinite(act)
          & np.isfinite(vz))
    if ok.sum() < 100:
        return 1.0, 0.0
    cen = k * pred[ok]
    half = (hi[ok] - lo[ok]) / 2.0
    y = act[ok]
    z = vz[ok]
    good = half > 1e-6
    ratio = np.abs(y[good] - cen[good]) / half[good]
    ratio = np.clip(ratio, 0.05, 20.0)
    X = np.column_stack([np.ones(good.sum()), z[good]])
    try:
        coef, *_ = np.linalg.lstsq(X, np.log(ratio), rcond=None)
    except np.linalg.LinAlgError:
        coef = np.array([np.log(1.0), 0.0])
    a0, b = float(coef[0]), float(np.clip(coef[1], -0.8, 0.8))
    # 用尺度 c 把覆盖率打到 80%（b 固定）
    best, bd = np.exp(a0), 9.9
    for c in np.exp(a0) * np.arange(0.5, 3.01, 0.05):
        f_i = np.clip(c * np.exp(b * vz), 0.4, 4.0)
        cov = coverage(k * pred + f_i * (lo - pred), k * pred + f_i * (hi - pred), act)
        if np.isfinite(cov) and abs(cov - target) < bd:
            best, bd = float(c), abs(cov - target)
    return float(best), b


def brier_skill(p, y, dates, n_boot=200):
    """Brier Skill Score + 按「时点区块」bootstrap 的置信区间。

    注：同一时点的股票共享同一次大盘涨跌，重抽样必须以**时点**为单位，
    否则置信区间会被严重低估（这也是 V2.0 那条教训在统计上的延续）。
    """
    ok = np.isfinite(p) & np.isfinite(y)
    if ok.sum() < 50:
        return {}
    p, y, dd = p[ok], y[ok], np.array(dates)[ok]
    base = float(np.mean(y))

    def bs(sel):
        return float(np.mean((p[sel] - y[sel]) ** 2)), float(np.mean((base - y[sel]) ** 2))

    b_m, b_0 = bs(np.ones(len(y), dtype=bool))
    uni = np.unique(dd)
    rng = np.random.default_rng(7)
    vals, vals_raw = [], []
    for _ in range(n_boot):
        pick = rng.choice(uni, len(uni), replace=True)
        idx = np.concatenate([np.where(dd == u)[0] for u in pick])
        bm, b0 = bs(idx)
        vals.append(1 - bm / b0 if b0 > 0 else np.nan)
        vals_raw.append(bm)
    vals = np.array(vals, dtype=float)
    vals = vals[np.isfinite(vals)]
    return {"brier": b_m, "brier_base": b_0, "bss": 1 - b_m / b_0 if b_0 else np.nan,
            "bss_lo": float(np.percentile(vals, 2.5)) if len(vals) else np.nan,
            "bss_hi": float(np.percentile(vals, 97.5)) if len(vals) else np.nan,
            "n_dates": int(len(uni))}


def calibrate_one(s, frac=0.6, verbose=True, purge=None):
    # purge 默认取该快照的预测档位（标签成熟期），避免训练段的标签跨进验收段
    if purge is None:
        purge = int(s.get("W") or 0) if isinstance(s, dict) else 0
    fit, hold, fd, hd = split_by_time(s, frac, purge=int(purge))
    act, pred = s["act"], s["pred"]
    lo, hi, up = s["lo"], s["hi"], s["up"]
    y = (act > 0).astype(float)

    k, k_mae = fit_k(pred[fit], act[fit])
    f = fit_f(pred[fit], lo[fit], hi[fit], act[fit], k)
    lam, lam_brier = fit_lam(up[fit], y[fit])
    # 波动分组的区间宽度（V2.2 用一个统一 f 时，样本外 13 周/日线只有 71~75%）
    f_grp, f_edges = fit_f_by_vol(pred[fit], lo[fit], hi[fit], act[fit], k, s["vz"][fit])
    vg = vol_group_of(s["vz"], f_edges)
    # V2.4：连续的波动条件化宽度 f(z) = c·exp(b·z)
    c_cont, b_cont = fit_f_cont(pred[fit], lo[fit], hi[fit], act[fit], k, s["vz"][fit])

    res = dict(n=s["n"], n_fit=int(fit.sum()), n_hold=int(hold.sum()),
               fit_dates=sorted(fd), hold_dates=sorted(hd),
               k=k, f=f, lam=lam, f_by_vol=f_grp, vol_edges=f_edges,
               f_cont={"c": c_cont, "b": b_cont},
               fit_mae=k_mae, fit_brier=lam_brier)

    # ---- 验收：前半段（拟合）与后半段（样本外）分开报 ----
    def row(mask, label):
        p_raw = pred[mask]
        p_cal = k * p_raw
        lo_c = k * p_raw + f * (lo[mask] - p_raw)
        hi_c = k * p_raw + f * (hi[mask] - p_raw)
        # 波动分组版
        fg = np.array([(f_grp[g] if 0 <= g < len(f_grp) else 1.0) for g in vg[mask]], dtype=float)
        lo_g = p_cal + fg * (lo[mask] - p_raw)
        hi_g = p_cal + fg * (hi[mask] - p_raw)
        # 连续波动条件化版（波动状态未知的行不缩放）
        f_i = np.clip(c_cont * np.exp(b_cont * s["vz"][mask]), 0.4, 4.0)
        f_i = np.where(np.isfinite(f_i), f_i, 1.0)
        lo_ct = p_cal + f_i * (lo[mask] - p_raw)
        hi_ct = p_cal + f_i * (hi[mask] - p_raw)
        p_up = 0.5 + lam * (up[mask] - 0.5)
        base_brier = float(np.mean((y[mask].mean() - y[mask]) ** 2))
        return dict(
            label=label, n=int(mask.sum()),
            mae_raw=mae(p_raw, act[mask]), mae_cal=mae(p_cal, act[mask]),
            hit_raw=hit(p_raw, act[mask]), hit_cal=hit(p_cal, act[mask]),
            cov_raw=coverage(lo[mask], hi[mask], act[mask]),
            cov_cal=coverage(lo_c, hi_c, act[mask]),
            cov_vol=coverage(lo_g, hi_g, act[mask]),
            cov_cont=coverage(lo_ct, hi_ct, act[mask]),
            is_raw=interval_score(lo[mask], hi[mask], act[mask]),
            is_cal=interval_score(lo_c, hi_c, act[mask]),
            is_cont=interval_score(lo_ct, hi_ct, act[mask]),
            width_raw=float(np.nanmean(hi[mask] - lo[mask])),
            width_cal=float(np.nanmean(hi_c - lo_c)),
            width_cont=float(np.nanmean(hi_ct - lo_ct)),
            cov_vol_groups=[coverage(lo_g[vg[mask] == g], hi_g[vg[mask] == g], act[mask][vg[mask] == g])
                            for g in range(len(f_grp))],
            brier_raw=brier(up[mask], y[mask]),
            brier_cal=brier(p_up, y[mask]),
            brier_base=base_brier,
            bss=brier_skill(p_up, y[mask], s["rdates"][mask]),
            up_mean_raw=float(np.nanmean(up[mask])),
            up_mean_cal=float(np.nanmean(p_up)),
            up_actual=float(y[mask].mean()),
        )

    res["fit"] = row(fit, "拟合段")
    res["hold"] = row(hold, "样本外段")

    # ---- 最大回撤（只在有实际回撤的记录上）----
    okm = np.isfinite(s["amdd"]) & np.isfinite(s["mdd50"])
    if okm.sum() >= 30:
        g = fit_mdd_g(s["mdd50"][fit & okm], s["mdd10"][fit & okm],
                      s["mdd90"][fit & okm], s["amdd"][fit & okm])
        lo_g = s["mdd50"] + g * (s["mdd10"] - s["mdd50"])
        hi_g = s["mdd50"] + g * (s["mdd90"] - s["mdd50"])
        res["mdd"] = dict(
            n=int(okm.sum()), g=g,
            pred_p50=float(np.nanmean(s["mdd50"][okm])),
            actual=float(np.nanmean(s["amdd"][okm])),
            mae=mae(s["mdd50"][okm], s["amdd"][okm]),
            zero_mae=float(np.nanmean(np.abs(s["amdd"][okm]))),
            cov_10_90=coverage(s["mdd10"][okm], s["mdd90"][okm], s["amdd"][okm]),
            cov_fit=coverage(lo_g[fit & okm], hi_g[fit & okm], s["amdd"][fit & okm]),
            cov_hold=coverage(lo_g[hold & okm], hi_g[hold & okm], s["amdd"][hold & okm]),
            width_raw=float(np.nanmean(s["mdd90"][okm] - s["mdd10"][okm])),
            width_cal=float(np.nanmean(hi_g[okm] - lo_g[okm])),
        )

    if verbose:
        print(f"\n=== {s['path']} （n={s['n']}，拟合 {res['n_fit']} / 验收 {res['n_hold']}）===")
        print(f"拟合系数：k={k:.2f}（收缩点预测）  f={f:.2f}（区间宽度）  λ={lam:.2f}（概率收缩）"
              f"  连续波动 f(z)={c_cont:.2f}·exp({b_cont:+.2f}·z)")
        print(f"{'段':<8}{'n':>5}{'MAE原':>8}{'MAE校准':>8}{'覆盖原':>8}{'覆盖f':>8}"
              f"{'覆盖f(z)':>9}{'宽度原':>8}{'宽度f':>8}{'宽度f(z)':>9}"
              f"{'IS原':>8}{'IS f':>8}{'IS f(z)':>9}")
        for r in (res["fit"], res["hold"]):
            print(f"{r['label']:<8}{r['n']:>5}{r['mae_raw']:>8.1f}{r['mae_cal']:>8.1f}"
                  f"{r['cov_raw']*100:>7.1f}%{r['cov_cal']*100:>7.1f}%{r['cov_cont']*100:>8.1f}%"
                  f"{r['width_raw']:>8.1f}{r['width_cal']:>8.1f}{r['width_cont']:>9.1f}"
                  f"{r['is_raw']:>8.1f}{r['is_cal']:>8.1f}{r['is_cont']:>9.1f}")
        it = res["hold"]
        print(f"  命中 {it['hit_raw']*100:.1f}% → {it['hit_cal']*100:.1f}%（收缩不改变符号，命中不变）")
        print(f"  概率：均值 {it['up_mean_raw']*100:.1f}% → 校准 {it['up_mean_cal']*100:.1f}%，"
              f"实际 {it['up_actual']*100:.1f}%")
        for r in (res["fit"], res["hold"]):
            bs = r.get("bss") or {}
            print(f"{r['label']:<8}Brier {r['brier_raw']:.4f} → {r['brier_cal']:.4f}"
                  f"（基础 {r['brier_base']:.4f}）"
                  + (f"　BSS {bs['bss']:+.4f} [95% CI {bs['bss_lo']:+.4f}, {bs['bss_hi']:+.4f}]"
                     f"，{bs['n_dates']} 个时点区块" if bs else ""))
        print(f"{'Brier':<8}{'模型原':>8}{'校准后':>8}{'基础概率':>9}   "
              f"（概率均值 原 {res['hold']['up_mean_raw']*100:.1f}% → 校准 "
              f"{res['hold']['up_mean_cal']*100:.1f}%，实际 {res['hold']['up_actual']*100:.1f}%）")
        if "mdd" in res:
            m = res["mdd"]
            print(f"最大回撤：预测中位 {m['pred_p50']:+.1f}% vs 实际 {m['actual']:+.1f}%，"
                  f"MAE {m['mae']:.1f}（猜 0 的 MAE {m['zero_mae']:.1f}）；"
                  f"区间覆盖 原始 {m['cov_10_90']*100:.1f}% → 校准 g={m['g']:.2f} 后"
                  f" 拟合段 {m['cov_fit']*100:.1f}% / 样本外 {m['cov_hold']*100:.1f}%"
                  f"（宽 {m['width_raw']:.1f}→{m['width_cal']:.1f}pt）")
    return res


def main(frac=0.6):
    files = sorted(glob.glob(os.path.join(PRED_DIR, "pred_*.jsonl")))
    if not files:
        print("没有快照文件，先跑 python -m prediction_v2.validate")
        return
    out = {}
    for fp in files:
        s = load_series(fp)
        if s is None:
            print(f"{os.path.basename(fp)}：记录不足 60 条或未回填 actual，跳过")
            continue
        key = os.path.basename(fp).replace("pred_", "").replace(".jsonl", "")
        out[key] = calibrate_one(s, frac)
    os.makedirs(os.path.dirname(CAL_PATH), exist_ok=True)
    with open(CAL_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n校准系数已写入 {CAL_PATH}")


def apply_calibration(rec, cal):
    """把一条快照按标定系数换算成「可展示」的数字。"""
    k = cal.get("k", 1.0)
    fp = cal.get("f", 1.0)
    lam = cal.get("lam", 1.0)
    p = rec.predicted_return
    cen = k * p
    out = dict(predicted=round(cen, 2),
               p10=round(cen + fp * (rec.quantiles.get("p10", cen) - p), 2),
               p90=round(cen + fp * (rec.quantiles.get("p90", cen) - p), 2),
               up=round(0.5 + lam * (rec.up_probability - 0.5), 3),
               mdd_p50=rec.mdd_quantiles.get("p50"),
               mdd_p10=rec.mdd_quantiles.get("p10"))
    return out


if __name__ == "__main__":
    a = sys.argv[1:]
    main(float(a[0]) if a else 0.6)
