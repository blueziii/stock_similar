# -*- coding: utf-8 -*-
"""V2.4 风险引擎：未来波动 + 两种最大回撤，和历史相似案例 vs 基准模型对照。

三个预测对象（都只用 as_of 之前的信息）：

| 对象 | 定义 | 主要用途 |
|---|---|---|
| `vol` | 未来 W 期已实现波动 = 单期收益标准差 × √W（%） | 波动状态判断 |
| `mdd1` | **起点→期内最低点**的最大不利幅度（%） | "买了之后最多先亏多少" |
| `mdd2` | **期内最高→其后的最低点**（峰谷回撤，%） | 回撤风险/风控口径 |

四个预测值，同一批样本上比：

| 名称 | 来源 |
|---|---|
| `analog` | 历史相似片段在同期的实际波动 / 回撤的中位（本系统的核心方法） |
| `own` | 该股自身过去 N 个不重叠窗口的中位（同股票历史基准） |
| `ewma` | RiskMetrics EWMA(λ=0.94) 波动率折算到 W 期（只对 vol 有意义） |
| `zero` | 恒为 0（"完全不预测"的下限） |

验收用 `Skill = 1 − MAE_模型 / MAE_基准`，并分「前段 / 后段」时点各算一遍
（时间顺序切分，不是随机切分）。**只有当 analog 在两个时间段都稳定赢过 own 和 ewma，
才能说"历史相似走势带来了额外信息"。**

用法：
    python -m prediction_v2.risk
"""
import os
import sys
import glob
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from prediction_v2.schema import read_jsonl  # noqa: E402

PRED_DIR = os.path.join(ROOT, "data", "predictions")
OUT_PATH = os.path.join(ROOT, "data", "risk_v2.json")

TARGETS = ("vol", "mdd1", "mdd2")
# 真值字段名（mdd2 = 峰谷回撤，存在 actual_mdd 里）
ACT_FIELD = {"vol": "actual_vol", "mdd1": "actual_mdd1", "mdd2": "actual_mdd"}


def _f(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load(path):
    recs = [r for r in read_jsonl(path) if r.actual_return is not None]
    if len(recs) < 100:
        return None
    o = dict(dates=np.array([r.as_of for r in recs]), n=len(recs),
             path=os.path.basename(path))
    o["act"] = {t: np.array([_f(getattr(r, ACT_FIELD[t], None)) for r in recs]) for t in TARGETS}
    o["analog"] = {
        "vol": np.array([_f(r.vol_quantiles.get("p50")) for r in recs]),
        "mdd1": np.array([_f(r.mdd1_quantiles.get("p50")) for r in recs]),
        "mdd2": np.array([_f(r.mdd_quantiles.get("p50")) for r in recs]),
    }
    o["own"] = {
        "vol": np.array([_f(r.base_risk.get("own_vol")) for r in recs]),
        "mdd1": np.array([_f(r.base_risk.get("own_mdd1")) for r in recs]),
        "mdd2": np.array([_f(r.base_risk.get("own_mdd2")) for r in recs]),
    }
    o["ewma"] = {"vol": np.array([_f(r.base_risk.get("ewma_vol")) for r in recs])}
    return o


def mae(p, a):
    ok = np.isfinite(p) & np.isfinite(a)
    return float(np.mean(np.abs(p[ok] - a[ok]))) if ok.sum() >= 20 else float("nan")


def corr(p, a):
    ok = np.isfinite(p) & np.isfinite(a)
    if ok.sum() < 20 or np.std(p[ok]) < 1e-12 or np.std(a[ok]) < 1e-12:
        return float("nan")
    return float(np.corrcoef(p[ok], a[ok])[0, 1])


def run_file(path, verbose=True):
    o = load(path)
    if o is None:
        return None
    dates = sorted(set(o["dates"].tolist()))
    k = max(3, int(round(len(dates) * 0.6)))
    k = min(k, len(dates) - 2)
    fit_d = set(dates[:k])
    hold_d = set(dates[k:])
    fit = np.isin(o["dates"], list(fit_d))
    hold = np.isin(o["dates"], list(hold_d))
    if verbose:
        print(f"\n=== {o['path']}  (n={o['n']}, 前段 {fit.sum()} / 后段 {hold.sum()}) ===")
    res = {"n": o["n"], "fit_dates": sorted(fit_d), "hold_dates": sorted(hold_d)}
    for t in TARGETS:
        act = o["act"][t]
        preds = {"analog": o["analog"][t], "own": o["own"][t]}
        if t in ("vol",):
            preds["ewma"] = o["ewma"]["vol"]
        preds["zero"] = np.zeros_like(act)
        if verbose:
            print(f"\n[{t}]  实际均值 {np.nanmean(act):+.1f}   样本 {np.isfinite(act).sum()}")
            print(f"{'预测':<8}{'MAE全':>8}{'MAE前':>8}{'MAE后':>8}"
                  f"{'Skill_own后':>12}{'Skill_ewma后':>13}{'相关全':>8}")
        rows = {}
        for name, p in preds.items():
            rows[name] = dict(mae_all=mae(p, act), mae_fit=mae(p[fit], act[fit]),
                             mae_hold=mae(p[hold], act[hold]), corr=corr(p, act))
        base_own = rows["own"]["mae_hold"]
        base_ewma = rows.get("ewma", {}).get("mae_hold", np.nan)
        for name, r in rows.items():
            r["skill_vs_own_hold"] = (1 - r["mae_hold"] / base_own
                                      if base_own and np.isfinite(base_own) else np.nan)
            r["skill_vs_ewma_hold"] = (1 - r["mae_hold"] / base_ewma
                                       if np.isfinite(base_ewma) and base_ewma else np.nan)
            if verbose:
                s1 = ("%11.1f%%" % (r["skill_vs_own_hold"] * 100)
                      if np.isfinite(r["skill_vs_own_hold"]) else "%12s" % "—")
                s2 = ("%12.1f%%" % (r["skill_vs_ewma_hold"] * 100)
                      if np.isfinite(r["skill_vs_ewma_hold"]) else "%13s" % "—")
                print(f"{name:<8}{r['mae_all']:>8.1f}{r['mae_fit']:>8.1f}{r['mae_hold']:>8.1f}"
                      f"{s1}{s2}{r['corr']:>8.3f}")
        res[t] = rows
    return res


def main():
    files = sorted(glob.glob(os.path.join(PRED_DIR, "pred_*.jsonl")))
    if not files:
        print("没有快照，先跑 python -m prediction_v2.validate")
        return
    out = {}
    for fp in files:
        r = run_file(fp)
        if r:
            out[os.path.basename(fp)] = r
    with open(OUT_PATH, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n风险对照结果已写入 {OUT_PATH}")


if __name__ == "__main__":
    main()
