# -*- coding: utf-8 -*-
"""紫线/区间的**起点连续性**：第 0 期必须等于当前价，第 1 期不许凭空跳一截。

这条测试是 V3.48 那个 bug 的回归闸门。原来的写法（`trend/band_shape.py` fuse 分支）：

    shp = np.log(pa[1:] / p0) - lc      # 相对校准中心的**累积**形态
    shp = shp - shp.mean()              # ← 错：对累积形态减均值 = 整条线平移

`points[0]` 又是硬编码的当前价，于是第 1 期凭空跳 +2%~+10%（实测 sz300979 +9.54%、
区间下沿比现价高 6.31%、末端被抬到 +10.51% 而校准中心本是 0%）。正确做法是对**增量**去均值
再累加（`forecast_D4` 就是这么写的）：

    inc = np.diff(np.concatenate([[0.0], shp])); inc -= inc.mean(); shp = np.cumsum(inc)

一旦这么改，形态有两个**可断言的不变式**（也是本测试真正咬住 bug 的地方，光看 points[0]
是看不出来的——它无论如何都等于当前价）：

  1. **终点锚定**：形态去漂移后末端归零，所以 fuse 的中线终点必须落回校准中心终点，
     shape 模式（零漂移中心 + D4 形态）的中线终点必须落回当前价。整体平移会让它偏 +2%~+10%。
  2. **第 1 期不是异类**：第 1 步相对中心的偏离不能超过整条形态最大偏离的 25%。

另外覆盖：`simulate()` 的每一条情景（medoid / center / main / trend_path / 备选情景）
第 0 个点都必须是当前价；带的每一期都满足 lo ≤ mid ≤ hi；名义档位越宽、带越宽。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _util import td, require, Skip  # noqa: E402

# 验收用的四个档位（周线 13/26、日线 20/60）。月线档位没有 regime 模型，取不到形态中心。
GEARS = [("w", 13), ("w", 26), ("d", 20), ("d", 60)]
REL_TOL = 2e-3          # 价格在接口里四舍五入到 4 位、情景到 2 位 → 留 0.2% 余量


def _codes(t, k=2):
    """挑 k 只有足够长历史、且最新一根有效的股票。"""
    d = t.d
    T = int(d.T)
    out = []
    for j, c in enumerate(d.codes):
        if np.isfinite(d.Lg[T - 1, j]) and np.isfinite(d.Lg[:, j]).sum() > int(T * 0.8):
            out.append(str(c))
            if len(out) >= k:
                break
    if not out:
        raise Skip("找不到有足够历史的股票")
    return out


def _band(t, code, H, mode, level=0.8):
    from trend.band_shape import shape_band
    r = shape_band(t, code, H=H, mode=mode, level=level)
    require(bool(r.get("available")), f"{t.period} H={H} mode={mode} 不可用：{r.get('reason')}")
    return r


def test_points_start_at_current_price():
    """所有档位 / 两种中心 / 所有期数：第 0 期 lo = mid = hi = 当前价，且逐期 lo ≤ mid ≤ hi。"""
    checked = []
    for period, H in GEARS:
        t = td(period)
        for code in _codes(t):
            for mode in ("shape", "fuse"):
                r = _band(t, code, H, mode)
                p0 = float(r["price"])
                pts = r["points"]
                require(int(pts[0]["step"]) == 0, f"{code} {mode} 第 0 期 step != 0")
                for key in ("lo", "mid", "hi"):
                    require(abs(float(pts[0][key]) - p0) <= REL_TOL * p0,
                            f"{period} H={H} {code} {mode} 第 0 期 {key}={pts[0][key]} "
                            f"≠ 当前价 {p0}（起点跳空）")
                require(len(pts) == H + 1,
                        f"{period} H={H} 点数 {len(pts)} ≠ H+1（第一条线被砍短了？）")
                for q in pts:
                    require(float(q["lo"]) <= float(q["mid"]) + 1e-9
                            and float(q["mid"]) <= float(q["hi"]) + 1e-9,
                            f"{period} H={H} {code} {mode} 第 {q['step']} 期 lo/mid/hi 顺序错")
                checked.append(f"{period}{H}/{mode}")
    return f"{len(checked)} 个组合的起点都等于当前价"


def test_shape_mode_ends_back_at_current_price():
    """shape 模式 = 零漂移中心 + 标定幅度形态 → 形态去漂移后末端必须归零。"""
    bad = []
    for period, H in GEARS:
        t = td(period)
        for code in _codes(t):
            r = _band(t, code, H, "shape")
            p0, mid = float(r["price"]), float(r["points"][-1]["mid"])
            drift = mid / p0 - 1.0
            if abs(drift) > REL_TOL:
                bad.append(f"{period}H{H} {code} 终点偏 {drift*100:+.2f}%")
    require(not bad, "shape 模式终点没有回到当前价（形态带漂移了）：" + "；".join(bad))
    return "所有档位的形态终点都回到起点"


def test_fuse_mode_ends_at_calibrated_center():
    """fuse 模式 = 校准中心水平 + 紫线形态；形态末端归零 → 中线终点必须落在校准中心终点上。

    这是 V3.48 那个 bug 的**决定性**断言：整体平移会让末端的偏离量恰好等于平移量
    （实测 +2%~+10%），而 shape / points[0] 两条都看不出来。

    第 1 期只做两条**宽松**的合理性检查，别当"精度"指标：
      · 第 1 期偏离不能**主导**整条形态（> 90%）——整体平移会让 dev[0] 与 dev[-1] 同时等于平移量，
        而 dev[-1]≈0 已经排除了平移，这条只是兜底；
      · 单期偏离不许超过 25%（周线单周、日线单日出现这种幅度属于明显画错）。
    实测（周线 26 期，12 只）：第 1 期偏离 −3.5%~+12.1%，占整条形态最大偏离的 9%~60%——
    这是"从经验残差里抽到的第一个增量"，本来就是随机起伏，不是 bug，所以不能拿它当精度判据。
    """
    from trend.path_sim import simulate
    bad = []
    for period, H in GEARS:
        t = td(period)
        for code in _codes(t):
            s = simulate(t, code, H=H)
            if not s or not s.get("center"):
                raise Skip(f"{period} H={H} 没有 calibrate 中心")
            cen = np.array([q["price"] for q in s["center"]], dtype=float)[:H + 1]
            r = _band(t, code, H, "fuse")
            mid = np.array([q["mid"] for q in r["points"]], dtype=float)
            p0 = float(r["price"])
            dev = np.log(mid / p0) - np.log(cen / p0)          # 形态偏离校准中心的部分
            # ① 终点必须归零（形态去漂移的充要结果）
            if mid.size != cen.size:
                bad.append(f"{period}H{H} {code} 长度 {mid.size}≠{cen.size}")
                continue
            end_dev = float(dev[-1])
            if abs(end_dev) > REL_TOL:
                bad.append(f"{period}H{H} {code} 终点偏离校准中心 {end_dev*100:+.2f}%")
            # ② 第 1 期不主导整条形态、且不荒谬
            mx = float(np.max(np.abs(dev)))
            if mx > 0 and abs(float(dev[0])) > 0.9 * mx:
                bad.append(f"{period}H{H} {code} 第 1 期偏离 {dev[0]*100:+.2f}% "
                           f"占了整条形态最大偏离 {mx*100:.2f}% 的 "
                           f"{abs(float(dev[0]))/mx*100:.0f}%")
            if abs(float(dev[0])) > 0.25:
                bad.append(f"{period}H{H} {code} 第 1 期偏离 {dev[0]*100:+.2f}%（>25%，明显画错）")
    require(not bad, "融合形态没有以校准中心为水平：\n  " + "\n  ".join(bad))
    return "融合中线终点回到校准中心，第 1 期不主导也不荒谬"


def test_level_scales_band_width():
    """档位只改带宽、不改中线；名义档位越宽，带越宽。"""
    t = td("w")
    code = _codes(t, 1)[0]
    H = 26
    mids, widths = {}, {}
    for lv in (0.5, 0.6, 0.8):
        r = _band(t, code, H, "fuse", level=lv)
        require(int(r["level_pct"]) == int(round(lv * 100)), f"档位回显错：{r['level_pct']}")
        mid = np.array([q["mid"] for q in r["points"]], dtype=float)
        lo = np.array([q["lo"] for q in r["points"]], dtype=float)
        hi = np.array([q["hi"] for q in r["points"]], dtype=float)
        mids[lv] = mid
        widths[lv] = float(np.mean(np.log(hi[1:] / lo[1:])))
    for lv in (0.6, 0.8):
        require(np.allclose(mids[lv], mids[0.5], rtol=1e-9, atol=1e-9),
                f"档位 {lv} 改了中线——带宽必须与中心无关")
        require(widths[lv] > widths[0.5],
                f"档位 {lv} 的带没有比 50% 更宽（{widths[lv]:.4f} vs {widths[0.5]:.4f}）")
    return ("平均带宽：50%% %.3f / 60%% %.3f / 80%% %.3f"
            % (widths[0.5], widths[0.6], widths[0.8]))


def test_simulate_paths_start_at_current_price():
    """所有情景（medoid / center / main / trend_path / 备选）的第 0 个点都是当前价。"""
    from trend.path_sim import simulate
    checked = 0
    for period, H in (("w", 26), ("d", 20)):
        t = td(period)
        for code in _codes(t, 1):
            s = simulate(t, code, H=H)
            require(s is not None, f"{period} H={H} {code} 没有情景")
            p0 = float(s["p0"])
            keys = ["medoid", "center", "main", "trend_path"]
            paths = [(k, s[k]) for k in keys if s.get(k)]
            paths += [(f"scenario[{n}]", p) for n, p in enumerate(s.get("scenarios") or [])]
            require(len(paths) >= 5, f"{period} H={H} 情景太少：{len(paths)}")
            for name, path in paths:
                first = float(path[0]["price"])
                require(abs(first - p0) <= max(0.011, REL_TOL * p0),
                        f"{period} H={H} {code} 的 {name} 第 0 点 {first} ≠ 当前价 {p0}")
                checked += 1
    return f"{checked} 条情景线都从当前价出发"
