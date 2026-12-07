# -*- coding: utf-8 -*-
"""V2.5 基础风险估计（正式使用的部分）：EWMA 波动 + 个股自身历史分布。

为什么单独一个模块：V2.4 的验收结论是
  - 波动预测：历史相似案例（MAE 11.1/8.7/7.3）**不如**个股自身历史（9.3/7.3/6.3）和 EWMA（9.7/8.3/7.7）；
  - 回撤幅度：相似案例与个股自身历史基本打平（26 周 +2~+3%，13 周/日线输 9~15%）。
所以正式产品里风险估计只用这两样，**相似案例只做案例展示**。

给出的是分布而不只是中位：
  - `vol`：EWMA(λ=0.94) 折算到 W 期，外加该股历史窗口波动分布的 p10/p90（作为区间）；
  - `mdd1` / `mdd2`：个股过去 n_win 个不重叠窗口的经验分位（p10/p50/p90）。

全部只用 `<= as_of` 的数据；窗口不重叠。
"""
import numpy as np


def _win_stats(d, j, i, W, n_win=20):
    """过去 n_win 个不重叠窗口的波动与两种回撤。"""
    vols, m1, m2 = [], [], []
    t = i
    while t - W >= 0 and len(vols) < n_win:
        seg = d.Lg[t - W:t + 1, j].astype(np.float64)
        if np.isfinite(seg).all() and seg.size >= 4:
            r = np.diff(seg)
            vols.append(float(np.std(r) * np.sqrt(W) * 100.0))
            px = np.exp(seg)
            m1.append(float(np.min(px / px[0] - 1.0) * 100.0))
            peak = np.maximum.accumulate(px)
            m2.append(float(np.min(px / peak - 1.0) * 100.0))
        t -= W
    return np.array(vols), np.array(m1), np.array(m2)


def ewma_vol(d, j, i, W, lam=0.94, look=250):
    """RiskMetrics EWMA 波动率（单期），折算到 W 期尺度（%）。"""
    seg = d.Lg[max(0, i - look):i + 1, j].astype(np.float64)
    r = np.diff(seg)
    r = r[np.isfinite(r)]
    if len(r) < 30:
        return np.nan
    var = float(np.var(r[:20]))
    for x in r[20:]:
        var = lam * var + (1 - lam) * float(x) ** 2
    return float(np.sqrt(var) * np.sqrt(W) * 100.0)


def _q(a, p):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    return float(np.percentile(a, p)) if len(a) else np.nan


def risk_baseline(d, j, i, W, n_win=20):
    """正式的「基础风险估计」。返回 dict（全部为 %）。

    vol      : EWMA 单点估计 + 该股历史波动分布的分位（当作 vol 的参考区间）
    mdd1/mdd2: 个股历史不重叠窗口的经验分位
    """
    vols, m1, m2 = _win_stats(d, j, i, W, n_win)
    ev = ewma_vol(d, j, i, W)
    out = {
        "vol": round(ev, 2) if np.isfinite(ev) else None,
        "vol_p10": round(_q(vols, 10), 2),
        "vol_p50": round(_q(vols, 50), 2),
        "vol_p90": round(_q(vols, 90), 2),
        "mdd1_p10": round(_q(m1, 10), 2),
        "mdd1_p50": round(_q(m1, 50), 2),
        "mdd1_p90": round(_q(m1, 90), 2),
        "mdd2_p10": round(_q(m2, 10), 2),
        "mdd2_p50": round(_q(m2, 50), 2),
        "mdd2_p90": round(_q(m2, 90), 2),
        "n_windows": int(len(vols)),
    }
    # 历史上涨频率（只作描述，不是概率预测）
    rets = []
    t = i
    while t - W >= 0 and len(rets) < n_win:
        a, b = d.Lg[t, j], d.Lg[t - W, j]
        if np.isfinite(a) and np.isfinite(b):
            rets.append(float(np.expm1(a - b) * 100))
        t -= W
    if rets:
        out["up_freq"] = round(float(np.mean([r > 0 for r in rets])), 3)
        out["ret_p10"] = round(_q(rets, 10), 2)
        out["ret_p50"] = round(_q(rets, 50), 2)
        out["ret_p90"] = round(_q(rets, 90), 2)
        out["n_ret"] = len(rets)
    return out
