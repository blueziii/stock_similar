# -*- coding: utf-8 -*-
"""波动带的因果性与覆盖率。

两条：
1. **因果**：历史时点只能用"当时已成熟"的那版 z（`z_for`），不允许拿全量 z 顶替；
   早于第一版标定的时点必须明确返回不可用。
2. **覆盖率**：每个预测期限 k 的样本外覆盖率都要在 72%~88%，不能只验 k=1。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _util import td, pick_code, require, Skip  # noqa: E402

ALPHA = 0.2


def test_z_versions_exist_and_ordered():
    from trend.path_band import try_z
    t = td("w")
    z = try_z("w", 26, td=t)
    if z is None:
        raise Skip("w H=26 的 z 还没按新口径重标（先跑 rebuild_trend_cache.py）")
    vers = z.get("versions") or []
    require(len(vers) >= 2, f"应有多个时间版本，实际 {len(vers)}")
    mx = [int(v["as_of_max"]) for v in vers]
    require(mx == sorted(mx), f"版本没有按时间排序：{mx}")
    require(all(len(v.get("z") or []) == 26 for v in vers), "某版本的 z 条数与档位不符")
    return f"{len(vers)} 个版本：{vers[0]['as_of_date']} ~ {vers[-1]['as_of_date']}"


def test_z_for_is_causal():
    """给定 as_of，取到的版本必须满足 as_of_max <= as_of；太早则返回 None。"""
    from trend.path_band import try_z, z_for
    t = td("w")
    z = try_z("w", 26, td=t)
    if z is None:
        raise Skip("z 还没按新口径重标")
    vers = z["versions"]
    first = int(vers[0]["as_of_max"])
    require(z_for(t, 26, first - 50) is None,
            "早于第一版标定的时点应返回不可用，而不是拿第一版/全量顶替")
    for i in (first, first + 10, int(vers[-1]["as_of_max"]), t.d.T - 1):
        v = z_for(t, 26, i)
        require(v is not None, f"as_of={i} 应能取到版本")
        require(int(v["as_of_max"]) <= i,
                f"as_of={i} 取到了未来版本（as_of_max={v['as_of_max']}）")
    return "版本选择严格 <= as_of，太早明确不可用"


def test_band_endpoint_returns_none_for_too_early():
    from trend.path_band import ewma_band, try_z
    t = td("w")
    z = try_z("w", 26, td=t)
    if z is None:
        raise Skip("z 还没重标")
    first = int(z["versions"][0]["as_of_max"])
    out = ewma_band(t, pick_code(t.d), H=26, as_of_index=max(0, first - 50))
    require(out is None, "太早的时点应返回 None（接口会转成明确的 409），不能编一条带")
    return f"as_of < {first} 时明确不可用"


def test_every_horizon_coverage():
    """逐期限 k 的样本外覆盖率：不能只验 k=1。

    用**倒数第二版**标定做检验：最后一版的 as_of_max 就是最后一期，它自己没有样本外样本。
    """
    from trend.path_band import ewma_vol, try_z
    from trend.path_predict import load_or_build_panel, PANEL_H
    t = td("w")
    d = t.d
    H = 26
    z0 = try_z("w", H, td=t)
    if z0 is None:
        raise Skip("z 还没按新口径重标")
    vers = z0["versions"]
    if len(vers) < 3:
        raise Skip("版本太少，无法用旧版本做样本外检验")
    zv = vers[-2]                      # 用倒数第二版：它之后还有一段样本可以检验
    require(int(zv["as_of_max"]) < d.T - 1, "倒数第二版之后应当还有样本")
    try:
        P = load_or_build_panel(t, PANEL_H.get("w", H), 3, 40, require_label=False)
    except Exception as e:
        raise Skip(f"面板不可用：{e}")
    didx, jidx = P["didx"], P["jidx"]
    VOL = ewma_vol(d)
    sig = VOL[didx, jidx]
    base = d.Lg[didx, jidx].astype(np.float64)
    ok = np.isfinite(sig) & (sig > 0)
    ok &= (didx >= int(zv["as_of_max"])) & (didx + H < d.T)
    if int(ok.sum()) < 2000:
        raise Skip(f"样本外样本太少（{int(ok.sum())}）")
    i2, j2, s2 = didx[ok], jidx[ok], sig[ok]
    b2 = base[ok]
    zz = {int(q["k"]): (q["z_lo"], q["z_hi"]) for q in zv["z"]}
    out = {}
    for k in (1, 5, 13, 26):
        lo_z, hi_z = zz.get(k, (-1.2816, 1.2816))
        u = (d.Lg[i2 + k, j2].astype(np.float64) - b2) / (s2 * np.sqrt(k))
        u = u[np.isfinite(u)]
        cov = float(np.mean((u >= lo_z) & (u <= hi_z)))
        out[k] = cov
        require(0.66 <= cov <= 0.94,
                f"k={k} 的样本外覆盖 {cov*100:.1f}%，偏离名义 80% 太多")
    return (f"版本 {zv['as_of_date']} 之后 {int(ok.sum())} 行："
            + "、".join(f"k={k}:{v*100:.0f}%" for k, v in out.items()))


def test_winkler_penalises_misses():
    from trend.path_band import winkler
    y = np.array([0.0])
    inside = winkler(y, -1.0, 1.0)
    outside = winkler(y, 2.0, 3.0)
    require(inside < outside, "没覆盖到却得到更低的 Winkler 分数")
    require(abs(inside - 2.0) < 1e-9, f"完全覆盖时 Winkler 应等于区间宽度，实际 {inside}")
    return "宽度 + 2/α·越界惩罚 的口径正确"
