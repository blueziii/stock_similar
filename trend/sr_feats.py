# -*- coding: utf-8 -*-
"""支撑/压力位特征（SR，12 维）——严格区别于现有的 42 基础特征与 20 个结构特征。

和 `structure.py` 的差别：
  · `st_hh/hl/lh/ll` 只说"高点在抬高还是降低"（方向），这里给的是**到最近那个枢轴点还有多远**（距离）；
  · `st_pos120` 是"在 120 期最高最低之间的位置"，这里是"在**最近一对枢轴**围成的箱体里的位置"；
  · `st_fbrk` 是"破了前高又跌回"，这里数的是**这个压力位被触碰过几次**、离现在多久；
  · 基础特征里的 `dd_from_high` 是到窗口最高点的距离，不是到**最近上方枢轴**的距离。

12 维（全部只用 <= i 的数据，逐行可复核）：

| 特征 | 含义 |
|---|---|
| `sr_dhi` | 现价到最近上方枢轴高点的对数距离（没有则用窗口最高） |
| `sr_dlo` | 现价到最近下方枢轴低点的对数距离 |
| `sr_dhi_z` / `sr_lo_z` | 同上，除以该股自身单期波动（跨股票可比） |
| `sr_hi_touch` / `sr_lo_touch` | 该价位在窗口内被"碰到"（±0.5σ 内）的次数 |
| `sr_hi_age` / `sr_lo_age` | 距该枢轴形成已过多少期（归一化到 0~1） |
| `sr_span` | 上下枢轴围成的箱体宽度（对数） |
| `sr_pos` | 现价在箱体里的位置（0=贴下沿，1=贴上沿） |
| `sr_npiv` | 窗口内枢轴点密度（结构性 vs 单边行情） |
| `sr_asym` | 上下空间不对称度 = d_hi /(d_hi + d_lo) |

用法（看一眼某天某只票的值）：
    python -m trend.sr_feats --period w --code sz300979
"""
import numpy as np

SR_NAMES = [
    "sr_dhi", "sr_dlo", "sr_dhi_z", "sr_lo_z",
    "sr_hi_touch", "sr_lo_touch", "sr_hi_age", "sr_lo_age",
    "sr_span", "sr_pos", "sr_npiv", "sr_asym",
]

LOOK = 250      # 回看窗口（周线约 5 年，日线约 1 年）
KPIV = 5        # 枢轴点半宽：前后各 5 根内是极值才算
INF = 1e9


def _shift_extreme(W, k, take_max=True):
    """含前后 k 根的滚动极值（边缘用可用部分）。"""
    L = W.shape[0]
    fill = -np.inf if take_max else np.inf
    out = np.full(W.shape, fill, dtype=np.float32)
    op = np.maximum if take_max else np.minimum
    for s in range(-k, k + 1):
        if s >= 0:
            src, dst = W[s:, :], out[:L - s, :]
        else:
            src, dst = W[:L + s, :], out[-s:, :]
        op(dst, src, out=dst)
    return out


def sr_feats(d, i, idx=None):
    """返回 (N, 12)：i 时点、全部（或指定）股票的压力支撑特征。"""
    Lg = d.Lg
    T, N = Lg.shape
    if idx is None:
        cols = np.arange(N)
    else:
        cols = np.asarray(idx, dtype=int)
    F = len(SR_NAMES)
    out = np.full((len(cols), F), np.nan, dtype=np.float32)
    if i < KPIV * 3 + 5:
        return out
    look = min(LOOK, i + 1)
    W = np.asarray(Lg[i - look + 1:i + 1, cols], dtype=np.float32)   # (look, n)
    ok_col = np.isfinite(W[-1])
    if not ok_col.any():
        return out
    lp = W[-1]                                                       # (n,)

    # 该股自身单期波动（窗口内对数收益 std），用作容差与标准化
    dif = np.diff(W, axis=0)
    with np.errstate(invalid="ignore", all="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            sig = np.nanstd(dif, axis=0)
    sig = np.where(np.isfinite(sig) & (sig > 1e-6), sig, np.nan)

    # 枢轴点：本根是前后 k 根里的极值；最后 k 根尚未确认，不算
    mx = _shift_extreme(W, KPIV, True)
    mn = _shift_extreme(W, KPIV, False)
    piv_hi = (W >= mx - 1e-12) & np.isfinite(W)
    piv_lo = (W <= mn + 1e-12) & np.isfinite(W)
    piv_hi[-KPIV:] = False
    piv_lo[-KPIV:] = False

    col_i = np.arange(len(cols))
    # 最近上方枢轴（没有就用窗口最高）
    above = np.where(piv_hi & (W > lp), W, INF)
    j_hi = np.argmin(above, axis=0)
    d_hi = above[j_hi, col_i] - lp
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        wmax = np.nanmax(W, axis=0)
        wmin = np.nanmin(W, axis=0)
    none_hi = ~np.isfinite(d_hi) | (d_hi >= INF / 2)
    d_hi = np.where(none_hi, wmax - lp, d_hi)
    p_hi = lp + d_hi
    age_hi = np.where(none_hi, 1.0, (look - 1 - j_hi) / float(look))

    # 最近下方枢轴
    below = np.where(piv_lo & (W < lp), W, -INF)
    j_lo = np.argmax(below, axis=0)
    d_lo = lp - below[j_lo, col_i]
    none_lo = ~np.isfinite(d_lo) | (d_lo >= INF / 2)
    d_lo = np.where(none_lo, lp - wmin, d_lo)
    p_lo = lp - d_lo
    age_lo = np.where(none_lo, 1.0, (look - 1 - j_lo) / float(look))

    # 触碰次数：窗口内落在该价位 ±0.5σ（至少 1%）的根数
    tol = np.maximum(0.01, 0.5 * np.nan_to_num(sig, nan=0.01))
    touch_hi = (np.abs(W - p_hi) <= tol).sum(axis=0)
    touch_lo = (np.abs(W - p_lo) <= tol).sum(axis=0)

    span = np.maximum(p_hi - p_lo, 1e-6)
    pos = np.clip((lp - p_lo) / span, 0.0, 1.0)
    npiv = ((piv_hi | piv_lo).sum(axis=0)) / float(look)
    asym = d_hi / np.maximum(d_hi + d_lo, 1e-6)
    safe_sig = np.where(np.isfinite(sig), sig, 1e-6)

    val = np.column_stack([
        d_hi, d_lo, d_hi / safe_sig, d_lo / safe_sig,
        touch_hi.astype(np.float32), touch_lo.astype(np.float32),
        age_hi, age_lo, span, pos, npiv, asym,
    ]).astype(np.float32)
    val[~ok_col] = np.nan
    out[:] = val
    return out


def main():
    import argparse
    import sys
    import os
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from trend.data import TrendData

    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--code", default="sz300979")
    ap.add_argument("--i", type=int, default=-1)
    a = ap.parse_args()
    td = TrendData(a.period)
    d = td.d
    i = d.T - 1 if a.i < 0 else a.i
    col = np.array([int(d.idx[a.code])])
    v = sr_feats(d, i, col)[0]
    print(f"{a.code} @ {d.dates[i]}（第 {i} 根）现价 {np.exp(d.Lg[i, col[0]]):.2f}")
    for nm, x in zip(SR_NAMES, v):
        print(f"  {nm:12s} {x: .4f}")


if __name__ == "__main__":
    main()
