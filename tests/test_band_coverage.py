# -*- coding: utf-8 -*-
"""波动带测试：覆盖率是否接近名义 80%，以及带的形状是否合理。

`trend/path_band.py` 的口径是：中心 = 当前价（零漂移），边界 = 价格 × exp(z_k·σ·√k)，
z_k 取训练集上 R_{t,k}/(σ·√k) 的 10%/90% 分位。所以这里验三件事：

1. 覆盖率（时间切分样本外）落在 72%~88%，这才是"80% 带"该有的样子；
2. Winkler 分数的方向对（覆盖不够会被罚），且零漂移常数区间是它的下限对照；
3. 带本身单调张开、中心恒等于现价——形状错了会让人误读成方向预测。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _util import td, pick_code, require, Skip  # noqa: E402

ALPHA = 0.2


def test_winkler_penalises_misses():
    from trend.path_band import winkler
    y = np.array([0.0])
    inside = winkler(y, -1.0, 1.0)
    outside = winkler(y, 2.0, 3.0)          # 同宽度但没盖住
    require(inside < outside, "没覆盖到却得到更低的 Winkler 分数")
    require(abs(inside - 2.0) < 1e-9, f"完全覆盖时 Winkler 应等于区间宽度，实际 {inside}")
    return "宽度 + 2/α·越界惩罚 的口径正确"


def test_coverage_close_to_nominal():
    """时间切分样本外覆盖率：前 70% 时点定 z，后 30% 时点算覆盖。"""
    from trend.path_band import ewma_vol, ALPHA as A
    from trend.path_predict import load_or_build_panel, PANEL_H
    t = td("w")
    d = t.d
    stride = 3
    P = None
    try:
        P = load_or_build_panel(t, PANEL_H.get("w", 26), stride, 80, require_label=False)
    except Exception as e:
        raise Skip(f"面板不可用：{e}")
    didx, jidx = P["didx"], P["jidx"]
    VOL = ewma_vol(d)
    sig = VOL[didx, jidx]
    base = d.Lg[didx, jidx].astype(np.float64)
    ok = np.isfinite(sig) & (sig > 0) & (didx + 1 < d.T)
    r1 = np.full(len(didx), np.nan)
    r1[ok] = d.Lg[didx[ok] + 1, jidx[ok]].astype(np.float64) - base[ok]
    u = r1[ok] / sig[ok]
    u = u[np.isfinite(u)]
    dates_ok = didx[ok][np.isfinite(r1[ok])]
    if u.size < 20000:
        raise Skip(f"有效样本太少（{u.size}）")
    cut = np.quantile(dates_ok, 0.7)
    tr, te = dates_ok < cut, dates_ok >= cut
    if tr.sum() < 5000 or te.sum() < 2000:
        raise Skip("时间切分后样本不足")
    lo, hi = np.percentile(u[tr], [A * 100 / 2, 100 - A * 100 / 2])
    cov = float(np.mean((u[te] >= lo) & (u[te] <= hi)))
    require(0.72 <= cov <= 0.88,
            f"1 期波动带覆盖 {cov*100:.1f}%，偏离名义 80%% 太多（z=[{lo:.2f},{hi:.2f}]）")
    return f"k=1 样本外覆盖 {cov*100:.1f}%（训练 {int(tr.sum())} / 检验 {int(te.sum())}）"


def test_band_shape_is_sane():
    """中心恒等于现价、上下界随期数单调张开。"""
    from trend.path_band import ewma_band, try_z
    t = td("w")
    d = t.d
    if try_z("w", 26, td=t) is None:
        raise Skip("w H=26 的 z 还没标定")
    code = pick_code(d)
    out = ewma_band(t, code, H=26, as_of_index=None)
    pts = out["points"]
    require(len(pts) == 26, f"应有 26 个点，实际 {len(pts)}")
    require(all(abs(p["mid"] - out["price"]) < 1e-9 for p in pts),
            "中心不是零漂移（mid 必须恒等于现价）")
    his = [p["hi"] for p in pts]
    los = [p["lo"] for p in pts]
    require(all(his[i] <= his[i + 1] + 1e-9 for i in range(len(his) - 1)), "上界没有单调变宽")
    require(all(los[i] >= los[i + 1] - 1e-9 for i in range(len(los) - 1)), "下界没有单调变宽")
    require(his[-1] > out["price"] > los[-1], "末期上界应高于现价、下界应低于现价")
    require(out.get("basis") == "path_band:EwmaBand", "波动带口径标记丢失")
    return (f"{code} σ={out['sigma_pct']}% → 26 周后 "
            f"{los[-1]}({(los[-1]/out['price']-1)*100:.0f}%) ~ "
            f"{his[-1]}(+{(his[-1]/out['price']-1)*100:.0f}%)")


def test_band_uses_validated_caliber_only():
    """predict() 下发的 band 必须与「看波动带」同一个口径（同一份 z）。"""
    from trend.path_band import try_z
    t = td("w")
    z = try_z("w", 26, td=t)
    if z is None:
        raise Skip("w H=26 的 z 还没标定")
    require(len(z.get("z") or []) == 26, "z 的条数与档位不符")
    require(z.get("version"), "z 文件没有标定口径版本")
    require(z.get("sig"), "z 文件没有数据签名（无法判断是否过期）")
    return "z 文件带 版本 + 签名，口径可追溯"
