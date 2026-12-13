# -*- coding: utf-8 -*-
"""带子用的波动率估计：**close EWMA 与 Garman-Klass EWMA 的几何平均**。

为什么换（V5.2 实测，`scripts/eval_band_width_v52.py`）：
区间覆盖率固定在 80% 的前提下，带半宽 = ½(z_hi−z_lo)·σ·√k 只取决于 σ 准不准。
用日内高低价（GK）与收盘价两条 σ 的几何平均，比只用收盘价**窄 2%~12%**
（五档位 × 三折 15/15 都更窄，覆盖率仍 80%）。原因：GK 用到了日内振幅，
对"波动水平"的估计效率比收盘价高（收盘价漏掉日内信息）。

Garman-Klass：σ²_gk = 0.5·ln(H/L)² − (2ln2 − 1)·ln(C/O)²
几何平均：σ_blend = √(σ_close · σ_gk)（两者量级一致，几何平均比算术平均更稳）

全部**因果**：t 时刻的值只用 t 及之前的 bar。缺失 OHLC 时退回收盘价 σ。
"""
import numpy as np

LN2 = np.log(2.0)
LAM_BY_PERIOD = {"d": 0.94, "w": 0.988, "m": 0.99}


def _ewma_sigma(var, lam):
    """(T,N) 的"每根 bar 方差" → EWMA σ。首个有效值直接取该值，之后按 λ 更新。"""
    T, N = var.shape
    out = np.full((T, N), np.nan)
    cur = np.full(N, np.nan)
    for t in range(T):
        x = var[t]
        ok = np.isfinite(x)
        cur = np.where(~np.isfinite(cur) & ok, x, cur)
        cur = np.where(ok & np.isfinite(cur), lam * cur + (1.0 - lam) * x, cur)
        out[t] = np.sqrt(np.maximum(cur, 0.0))
    return out


def close_var(d):
    """收盘价口径的每-bar 方差（T,N）。"""
    Lg = np.asarray(d.Lg, dtype=np.float64)
    v = np.full(Lg.shape, np.nan)
    r = np.diff(Lg, axis=0)
    v[1:] = r ** 2
    return v


def gk_var(d):
    """Garman-Klass 每-bar 方差（T,N）；OHLC 不合法处给 NaN。"""
    Lg = np.asarray(d.Lg, dtype=np.float64)
    T, N = Lg.shape
    v = np.full((T, N), np.nan)
    o = getattr(d, "ohlc", None)
    if o is None:
        return v
    o = np.asarray(o, dtype=np.float64)
    if o.ndim != 3 or o.shape[0] != N:
        return v
    op, hi, lo, cl = o[:, :, 0].T, o[:, :, 1].T, o[:, :, 2].T, o[:, :, 3].T
    ok = (hi > 0) & (lo > 0) & (op > 0) & (cl > 0) & (hi >= lo)
    with np.errstate(divide="ignore", invalid="ignore"):
        hl = np.where(ok, np.log(np.where(ok, hi / np.maximum(lo, 1e-12), 1.0)) ** 2, np.nan)
        co = np.where(ok, np.log(np.where(ok, cl / np.maximum(op, 1e-12), 1.0)) ** 2, np.nan)
    g = 0.5 * hl - (2.0 * LN2 - 1.0) * co
    v = np.where(np.isfinite(g) & (g > 0), g, np.nan)
    return v


def blend_sigma(d, period=None, lam=None):
    """(T,N) 混合 σ：√(σ_close·σ_gk)；GK 缺失处退回 σ_close。"""
    per = period or getattr(d, "period", "d")
    lam = float(lam if lam is not None else LAM_BY_PERIOD.get(per, 0.94))
    s_c = _ewma_sigma(close_var(d), lam)
    s_g = _ewma_sigma(gk_var(d), lam)
    out = s_c.copy()
    ok = np.isfinite(s_c) & np.isfinite(s_g) & (s_c > 0) & (s_g > 0)
    out[ok] = np.sqrt(s_c[ok] * s_g[ok])
    return out


def blend_sigma_col(d, j, period=None, lam=None):
    """单只股票（第 j 列）的混合 σ 序列 (T,)。给 API 路径用，避免算全矩阵。"""
    per = period or getattr(d, "period", "d")
    lam = float(lam if lam is not None else LAM_BY_PERIOD.get(per, 0.94))
    Lg = np.asarray(d.Lg, dtype=np.float64)
    T = Lg.shape[0]
    r = np.diff(Lg[:, j])
    v_c = np.full((T, 1), np.nan)
    v_c[1:, 0] = r ** 2
    s_c = _ewma_sigma(v_c, lam)[:, 0]
    o = getattr(d, "ohlc", None)
    if o is None:
        return s_c
    o = np.asarray(o, dtype=np.float64)
    if o.ndim != 3 or o.shape[1] != T:
        return s_c
    op, hi, lo, cl = o[j, :, 0], o[j, :, 1], o[j, :, 2], o[j, :, 3]
    ok = (hi > 0) & (lo > 0) & (op > 0) & (cl > 0) & (hi >= lo)
    with np.errstate(divide="ignore", invalid="ignore"):
        hl = np.where(ok, np.log(np.where(ok, hi / np.maximum(lo, 1e-12), 1.0)) ** 2, np.nan)
        co = np.where(ok, np.log(np.where(ok, cl / np.maximum(op, 1e-12), 1.0)) ** 2, np.nan)
    g = 0.5 * hl - (2.0 * LN2 - 1.0) * co
    v_g = np.where(np.isfinite(g) & (g > 0), g, np.nan)
    s_g = _ewma_sigma(v_g[:, None], lam)[:, 0]
    out = s_c.copy()
    m = np.isfinite(s_c) & np.isfinite(s_g) & (s_c > 0) & (s_g > 0)
    out[m] = np.sqrt(s_c[m] * s_g[m])
    return out
