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

# EWMA 衰减系数**按周期给**：0.94 是 RiskMetrics 的**日频**口径（半衰期约 11 个交易日）。
# 直接沿用到周线/月线，等于记忆 16 个周期（周线 = 16 周、月线 = 16 个月），与"波动聚集的
# 时间尺度"不匹配。实测（周线 W=26、400 组随机 (股票,时点)，对未来 26 期已实现波动）：
#   λ=0.94 → MAE 10.79；λ=0.97 → 9.90；λ=0.98 → 9.61；λ=0.988 → **9.44**（最好）
#   而"按交易日数换算"的 0.94^5=0.734 → 12.10（更差）→ 所以正解是按周期重估，不是照抄。
# 月线没有实测样本（一共只有 96 个月），取 0.99 作为外推，**属于未验证的取值**。
LAM_BY_PERIOD = {"d": 0.94, "w": 0.988, "m": 0.99}


def _lam(d, lam=None):
    if lam is not None:
        return float(lam)
    return float(LAM_BY_PERIOD.get(getattr(d, "period", "d"), 0.94))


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


def ewma_vol(d, j, i, W, lam=None, look=250):
    """RiskMetrics EWMA 波动率（单期），折算到 W 期尺度（%）。

    `lam=None` 时按周期取 `LAM_BY_PERIOD`（周线 0.988 / 月线 0.99 / 日线 0.94）。
    `look` 只是"回看多少根"，不参与衰减；因为 λ 很接近 1 时尾部权重才不可忽略，
    所以这里保留 250 根（月线 250 个月也够）。
    """
    lam = _lam(d, lam)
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


def risk_baseline(d, j, i, W, n_win=20, min_win=5):
    """正式的「基础风险估计」。返回 dict（全部为 %）。

    vol      : EWMA 单点估计 + 该股历史波动分布的分位（当作 vol 的参考区间）
    mdd1/mdd2: 个股历史不重叠窗口的经验分位

    `min_win`：窗口数不足时**不给分位数**（返回 None），而不是拿 1~2 个样本当分布。
    原来 `_q` 只在空数组时返回 nan，于是只有 1 个窗口的次新股会输出
    `mdd1_p10 = mdd1_p50 = mdd1_p90`，页面渲染成「-28.32% ~ -28.32%」——
    把单点当成了一个零宽的"区间"（实测全市场 23 只 n=1、56 只 n<3、138 只 n<5）。
    """
    vols, m1, m2 = _win_stats(d, j, i, W, n_win)
    ev = ewma_vol(d, j, i, W)
    enough = int(len(vols)) >= int(min_win)
    out = {
        "vol": round(ev, 2) if np.isfinite(ev) else None,
        "vol_p10": round(_q(vols, 10), 2) if enough else None,
        "vol_p50": round(_q(vols, 50), 2) if enough else None,
        "vol_p90": round(_q(vols, 90), 2) if enough else None,
        "mdd1_p10": round(_q(m1, 10), 2) if enough else None,
        "mdd1_p50": round(_q(m1, 50), 2) if enough else None,
        "mdd1_p90": round(_q(m1, 90), 2) if enough else None,
        "mdd2_p10": round(_q(m2, 10), 2) if enough else None,
        "mdd2_p50": round(_q(m2, 50), 2) if enough else None,
        "mdd2_p90": round(_q(m2, 90), 2) if enough else None,
        "n_windows": int(len(vols)),
        "min_windows": int(min_win),
        "enough": bool(enough),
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
