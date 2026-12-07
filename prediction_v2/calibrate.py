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
    act, pred, lo, hi, up, mdd_p50, mdd_p10, mdd_p90, act_mdd = ([] for _ in range(9))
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
    n = len(act)
    if n < 60:
        return None
    d = np.array(dates)
    out = dict(path=os.path.basename(path), n=n, dates=dates,
               act=np.array(act), pred=np.array(pred),
               lo=np.array(lo), hi=np.array(hi), up=np.array(up),
               mdd50=np.array(mdd_p50), mdd10=np.array(mdd_p10),
               mdd90=np.array(mdd_p90), amdd=np.array(act_mdd),
               rdates=np.array([r.as_of for r in recs if r.actual_return is not None]))
    return out


def split_by_time(s, frac=0.6):
    """按时间先后切分：前 frac 的时点拟合，后面的时点验收。"""
    dates = sorted(set(s["rdates"].tolist()))
    k = max(3, int(round(len(dates) * frac)))
    k = min(k, len(dates) - 2)
    fit_d, hold_d = set(dates[:k]), set(dates[k:])
    fit = np.isin(s["rdates"], list(fit_d))
    hold = np.isin(s["rdates"], list(hold_d))
    return fit, hold, fit_d, hold_d


def calibrate_one(s, frac=0.6, verbose=True):
    fit, hold, fd, hd = split_by_time(s, frac)
    act, pred = s["act"], s["pred"]
    lo, hi, up = s["lo"], s["hi"], s["up"]
    y = (act > 0).astype(float)

    k, k_mae = fit_k(pred[fit], act[fit])
    f = fit_f(pred[fit], lo[fit], hi[fit], act[fit], k)
    lam, lam_brier = fit_lam(up[fit], y[fit])

    res = dict(n=s["n"], n_fit=int(fit.sum()), n_hold=int(hold.sum()),
               fit_dates=sorted(fd), hold_dates=sorted(hd),
               k=k, f=f, lam=lam,
               fit_mae=k_mae, fit_brier=lam_brier)

    # ---- 验收：前半段（拟合）与后半段（样本外）分开报 ----
    def row(mask, label):
        p_raw = pred[mask]
        p_cal = k * p_raw
        lo_c = k * p_raw + f * (lo[mask] - p_raw)
        hi_c = k * p_raw + f * (hi[mask] - p_raw)
        p_up = 0.5 + lam * (up[mask] - 0.5)
        base_brier = float(np.mean((y[mask].mean() - y[mask]) ** 2))
        return dict(
            label=label, n=int(mask.sum()),
            mae_raw=mae(p_raw, act[mask]), mae_cal=mae(p_cal, act[mask]),
            hit_raw=hit(p_raw, act[mask]), hit_cal=hit(p_cal, act[mask]),
            cov_raw=coverage(lo[mask], hi[mask], act[mask]),
            cov_cal=coverage(lo_c, hi_c, act[mask]),
            width_raw=float(np.nanmean(hi[mask] - lo[mask])),
            width_cal=float(np.nanmean(hi_c - lo_c)),
            brier_raw=brier(up[mask], y[mask]),
            brier_cal=brier(p_up, y[mask]),
            brier_base=base_brier,
            up_mean_raw=float(np.nanmean(up[mask])),
            up_mean_cal=float(np.nanmean(p_up)),
            up_actual=float(y[mask].mean()),
        )

    res["fit"] = row(fit, "拟合段")
    res["hold"] = row(hold, "样本外段")

    # ---- 最大回撤（只在有实际回撤的记录上）----
    okm = np.isfinite(s["amdd"]) & np.isfinite(s["mdd50"])
    if okm.sum() >= 30:
        res["mdd"] = dict(
            n=int(okm.sum()),
            pred_p50=float(np.nanmean(s["mdd50"][okm])),
            actual=float(np.nanmean(s["amdd"][okm])),
            mae=mae(s["mdd50"][okm], s["amdd"][okm]),
            zero_mae=float(np.nanmean(np.abs(s["amdd"][okm]))),
            cov_10_90=coverage(s["mdd10"][okm], s["mdd90"][okm], s["amdd"][okm]),
        )

    if verbose:
        print(f"\n=== {s['path']} （n={s['n']}，拟合 {res['n_fit']} / 验收 {res['n_hold']}）===")
        print(f"拟合系数：k={k:.2f}（收缩点预测）  f={f:.2f}（区间宽度）  λ={lam:.2f}（概率收缩）")
        print(f"{'段':<8}{'n':>5}{'MAE原':>8}{'MAE校准':>8}{'命中原':>8}{'命中校准':>8}"
              f"{'覆盖原':>8}{'覆盖校准':>9}{'宽度原':>8}{'宽度校准':>9}")
        for r in (res["fit"], res["hold"]):
            print(f"{r['label']:<8}{r['n']:>5}{r['mae_raw']:>8.1f}{r['mae_cal']:>8.1f}"
                  f"{r['hit_raw']*100:>7.1f}%{r['hit_cal']*100:>7.1f}%"
                  f"{r['cov_raw']*100:>7.1f}%{r['cov_cal']*100:>8.1f}%"
                  f"{r['width_raw']:>8.1f}{r['width_cal']:>9.1f}")
        print(f"{'Brier':<8}{'模型原':>8}{'校准后':>8}{'基础概率':>9}   "
              f"（概率均值 原 {res['hold']['up_mean_raw']*100:.1f}% → 校准 "
              f"{res['hold']['up_mean_cal']*100:.1f}%，实际 {res['hold']['up_actual']*100:.1f}%）")
        for r in (res["fit"], res["hold"]):
            print(f"{r['label']:<8}{r['brier_raw']:>8.4f}{r['brier_cal']:>8.4f}{r['brier_base']:>9.4f}")
        if "mdd" in res:
            m = res["mdd"]
            print(f"最大回撤：预测中位 {m['pred_p50']:+.1f}% vs 实际 {m['actual']:+.1f}%，"
                  f"MAE {m['mae']:.1f}（猜 0 的 MAE {m['zero_mae']:.1f}），"
                  f"p10~p90 覆盖 {m['cov_10_90']*100:.1f}%")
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
