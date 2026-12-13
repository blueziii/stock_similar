# -*- coding: utf-8 -*-
"""区间预测（画法②）：**有起伏的中心** + 跟着起伏的 80% 带。

两种画法的区别只在一个地方：中心。

    画法①（`path_band.ewma_band`）  中心 = 零漂移（一条横线）      —— 不装作知道水平
    画法②（本模块）                 中心 = 零漂移 + **标定幅度的形态** —— 有回踩/反弹，
                                     但中心那条线**不携带方向信息**（V3.31/V3.34 的 D4）

带的算法两边完全相同：`lo/hi = 中心 × exp(z_k · σ · √k)`，其中
  · σ 是该股自己的 EWMA 波动（λ 按周期，见 `trajectory_forecast.EWMA_LAM`）；
  · z_k 取 `path_band` 的 **production_z**（按时间分版本标定，历史时点不会用未来样本）。

为什么中心允许有起伏、却不允许有斜率（V3.31 §4、V3.34 §1）：
  · 斜率＝方向，五个独立验收全部否决（V3.18 / V3.29 / V3.31 / V3.33 / V3.34）；
  · 起伏＝幅度与形态，可以标定：把形态去漂移后，按 `|MDD| = k·σ·√H` 反解缩放系数，
    k 只用训练段中位（V3.20/V3.21：MDD 校准后 P80 覆盖 78.8~80.1%）。
所以这条线的正确读法是"**会晃多宽、最坏跌多深**"，不是"会到多少钱"。

因果：本模块只允许 `as_of >= cutoff`（cutoff = T−1−H，即"所有标签已成熟"的最后一根）。
更早时点的形态检索池会用到 as_of 之后的成熟片段 → 直接返回 available=False，由前端退回画法①。
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from trend.regime_model import load_regime  # noqa: E402
from trend.trajectory_forecast import (PathPool, forecast_C, forecast_D4,  # noqa: E402
                                      ewma_sigma, mdd_ratio_train)

# 进程内缓存：模型 / 检索池 / 幅度常数 / 单只股票的结果
_CACHE = {}
_Z_CACHE = {}


_LEVEL_CACHE = {}

# 名义覆盖率 → z 的缩放比（由 scripts/calib_band_levels.py 实测：
# 60% 带宽 ≈ 80% 的 0.62、50% ≈ 0.49）。各档位的精确比值存在 band_levels.json 里。
LEVEL_FALLBACK = {0.8: 1.0, 0.6: 0.62, 0.5: 0.49}


def _level_ratio(period, H, level):
    """取该档位"名义 level" 的 z 缩放比与实测覆盖率。"""
    key = (period, H)
    if key not in _LEVEL_CACHE:
        fp = os.path.join(ROOT, "data", "trend", "regime", "band_levels.json")
        try:
            _LEVEL_CACHE[key] = json.load(open(fp, encoding="utf-8"))
        except Exception:
            _LEVEL_CACHE[key] = {}
    store = _LEVEL_CACHE[key] or {}
    tag = "%s_%d" % (period, H)
    res = store.get(tag) or {}
    pct = int(round(level * 100))
    covs = [res[k][str(pct)]["cov"] for k in res if str(pct) in res[k]]
    ratio = (store.get("_ratio") or {}).get(tag, {}).get(str(pct))
    if ratio is None:
        ratio = LEVEL_FALLBACK.get(level, 1.0)
    return float(ratio), (float(np.mean(covs)) if covs else None)


def _cov_note(period, H, cov):
    """给页面的实测覆盖率说明（C 方案：不把"名义 80%"当成"80% 可靠"）。"""
    if cov is None:
        return ("该档位还没有样本外覆盖率实测（跑 `scripts/measure_band_coverage.py` 补上），"
                "名义 80% 只是标称值，不能当可靠性")
    dev = float(cov) - 80.0
    tail = "（已按实测差额放大带宽，见 cov_scale）" if abs(dev) < 3.0 and period == "m" else ""
    return "该档位样本外实测覆盖率 %.1f%%（名义 80%%，偏差 %+.1fpt）%s" % (float(cov), dev, tail)


def _z_arrays(period, H, level=0.8):
    """取该档位的 production_z（z_lo/z_hi 按 k），带磁盘缓存。"""
    key = (period, H)
    if key in _Z_CACHE:
        return _Z_CACHE[key]
    fp = os.path.join(ROOT, "data", "trend", "path_band_%s_H%d.json" % (period, H))
    if not os.path.exists(fp):
        return None
    b = json.load(open(fp, encoding="utf-8"))
    pz = b.get("production_z") or {}
    zz = pz.get("z") or []
    if not zz:
        return None
    ks = np.array([q["k"] for q in zz], dtype=float)
    zlo = np.array([q["z_lo"] for q in zz], dtype=float)
    zhi = np.array([q["z_hi"] for q in zz], dtype=float)
    # 带宽放大系数（A 方案：覆盖率优先）。只有月线带这个系数——实测 76.9/74.8/73.7/70.1/65.3%
    # 全部低于名义 80%（月线只有 96 个时点、标定样本太少），系数 s(H)=1.099+0.0198·H 由
    # m_1/3/6/12 拟合、m_24 留出验证（65.3%→80.9%）。日线/周线不做放大（实测 ±2.1pt 内）。
    try:
        cs = float(b.get("cov_scale") or 1.0)
    except (TypeError, ValueError):
        cs = 1.0
    if abs(cs - 1.0) > 1e-9:
        zlo = zlo * cs
        zhi = zhi * cs
    # 实测覆盖率：`scripts/measure_band_coverage.py` 写在 verdict.mean_cov_C
    cov = (b.get("verdict") or {}).get("mean_cov_C")
    if cov is None:
        cov = pz.get("measured_cov_pct")
    out = dict(ks=ks, zlo=zlo, zhi=zhi,
               measured_cov_pct=(float(cov) if cov is not None else None),
               cov_scale=cs, version=pz.get("version"))
    _Z_CACHE[key] = out
    return out


def _lead_fill(a):
    """每列**开头**的 NaN 用该列第一个有效值回填（处理 EWMA 预热期）。

    月线 EWMA(λ=0.99) 预热很长，前 48 期一个有效波动都没有；而 H=24 的幅度标定样本
    必然落在 i ≤ cutoff−H = 47 这一段里 → 不回填就一个样本都算不出来、kmdd=None，
    月线的「形态中心」永远不可用。回填只用**同一列自己**的第一个有效值，且这些时点
    全部在训练段内，不跨 as_of，不构成未来信息。
    """
    out = np.array(a, dtype=float, copy=True)
    fin = np.isfinite(out)
    has = fin.any(axis=0)
    first = np.argmax(fin, axis=0)
    for j in np.flatnonzero(has):
        k = int(first[j])
        if k > 0:
            out[:k, j] = out[k, j]
    return out


def _engine_objects(td, period, H):
    """状态模型 + 检索池 + 幅度常数（一次性构建、进程内复用）。"""
    d = td.d
    T = int(d.T)
    key = (period, H, T)
    if key in _CACHE:
        return _CACHE[key]
    cutoff = T - 1 - H
    m, _, _ = load_regime(period, "rule", H=H, cutoff=cutoff, verbose=False)
    sig = ewma_sigma(d, period)          # 必须与 calibrate_z 的 ewma_vol 同口径
    # 月线：EWMA(λ=0.99) 预热很长，前 48 期没有有效波动 —— 幅度标定（kmdd）与
    # "挑哪只股票算标定"都得用**预热回填版**，否则 H=24 的标定样本一个都凑不出。
    sig_use = _lead_fill(sig) if period == "m" else sig
    pool = PathPool(m, d, H, sig=sig)
    # 幅度常数用训练段尾部 120 个时点（与 eval 脚本同口径）。
    # 起点下限**按周期给**：原来写死 80，是日线的量级；月线只有 96 根，
    # H=12 时 `cutoff−H = 71 < 80` → 一个样本都取不到 → kmdd=None →
    # 月线的「形态中心」永远不可用（页面只能退零漂移带）。月线改成 24 根起。
    _min_hist = {"d": 80, "w": 60, "m": 24}.get(period, 80)
    _step = 1 if period == "m" else 2
    idx = []
    i = max(_min_hist, cutoff - H - 240)
    while i <= cutoff - H and len(idx) < 120:
        if np.isfinite(d.Lg[i]).any():
            # 选股票时**必须同时要求波动估计有效**：只要求 `Lg[i]`/`Lg[i+H]` 有值时，
            # 早期时点会挑到"刚上市、还没有 EWMA 波动"的股票 → kmdd 一个有效样本都凑不出
            # （月线 H=24 就是这么全被跳掉的：24 个候选 24 个 sig 无效）。
            ok = (np.isfinite(d.Lg[i]) & np.isfinite(d.Lg[min(i + H, T - 1)])
                  & np.isfinite(sig_use[i]) & (sig_use[i] > 0))
            cand = np.flatnonzero(ok)
            if cand.size:
                idx.append((int(i), int(cand[0])))
        i += _step
    kmdd = mdd_ratio_train(pool, H, idx, min_n=10 if period == "m" else 20,
                           sig_override=sig_use if period == "m" else None)
    obj = dict(model=m, pool=pool, sig=sig, kmdd=kmdd, cutoff=cutoff)
    _CACHE[key] = obj
    return obj


def shape_band(td, code, H=26, as_of_index=None, mode="shape", level=0.8):
    """返回 dict(points=[{step,k,lo,mid,hi}], ...)；不可用时 available=False 并给原因。

    mode:
        "fuse"   中心 = **生产校准中心 + 现有紫线的形态**，形态幅度按 |MDD| 重新标定
                 （V3.36 F1）——**页面默认**（用户选择；数值上 V3.49 的重测显示它在四个档位
                 都比 A 与 D4 更差，见 README 版本表）
        "shape"  中心 = 零漂移 + 标定幅度的**状态检索**形态（V3.31 D4）——页面取不到 F1 时的回退
    """
    d = td.d
    period = td.period
    T = int(d.T)
    if code not in d.idx:
        return dict(available=False, reason="没有这只股票")
    j = int(d.idx[code])
    i = int(as_of_index) if as_of_index is not None else T - 1
    i = min(max(i, 0), T - 1)
    obj = _engine_objects(td, period, H)
    if i < obj["cutoff"] or obj["kmdd"] is None:
        return dict(available=False,
                    reason="历史时点的形态检索池会用到 as_of 之后的片段，"
                           "本档位只在最近 %d 根内提供形态中心（更早请用零漂移中心）"
                           % max(0, T - 1 - obj["cutoff"]))
    z = _z_arrays(period, H)
    if z is None:
        return dict(available=False, reason="这一档的波动带还没标定")
    ratio, meas_cov = _level_ratio(period, H, level)
    p0 = float(np.exp(np.asarray(d.Lg[i, j], dtype=float)))
    if not np.isfinite(p0) or p0 <= 0:
        return dict(available=False, reason="当前价无效")
    sig = float(obj["sig"][i, j])
    if not np.isfinite(sig) or sig <= 0:
        return dict(available=False, reason="波动估计无效")
    # 按波动状态的 σ 调整（V5.0：d60 低波状态带宽偏窄，三折同向；折1+2 拟合、折3 留出验证）
    vol_s = 1.0
    try:
        from trend.path_band import vol_scale_for
        vol_s = float(np.atleast_1d(vol_scale_for(td, H, i, [j]))[0])
        if np.isfinite(vol_s) and abs(vol_s - 1.0) > 1e-9:
            sig = sig * vol_s
        else:
            vol_s = 1.0
    except Exception:  # noqa: BLE001  取不到就按 1.0，绝不让带子算错
        vol_s = 1.0

    meta = {}
    if mode == "fuse":
        # 融合版：紫线的水平（校准中心）+ 紫线的形态（medoid 残差），幅度重新标定
        from trend.path_sim import simulate
        s = simulate(td, code, as_of_index=i, H=H)
        if not s or not s.get("main") or not s.get("center"):
            return dict(available=False, reason="紫线这一档没有可用情景")
        pa = np.array([q["price"] for q in s["main"]], dtype=float)[:H + 1]
        pc = np.array([q["price"] for q in s["center"]], dtype=float)[:H + 1]
        if pa.size < H + 1 or pc.size < H + 1 or not (np.isfinite(pa).all() and np.isfinite(pc).all()):
            return dict(available=False, reason="紫线路径长度不足")
        lc = np.log(pc[1:] / p0)
        shp = np.log(pa[1:] / p0) - lc
        # 去漂移必须对**增量**做，再重新累加；直接对累积形态减均值等于把整条线整体平移，
        # 会让第 1 期就凭空跳一截（实测每只股票偏 +2%~+10% 或 −9% 不等），
        # 看起来像"紫线的起点被抬起来了"，末端也会被抬高同样的幅度。
        # （`forecast_D4` 就是这么写的，所以那边的评估数字不受影响。）
        inc = np.diff(np.concatenate([[0.0], shp]))
        inc = inc - inc.mean()
        shp = np.cumsum(inc)
        target = float(obj["kmdd"]) * sig * np.sqrt(H)
        best, bs = np.inf, 0.0
        for sc in np.linspace(0.1, 3.0, 30):
            got = abs(_mdd(p0 * np.exp(np.concatenate([[0.0], lc + sc * shp]))))
            if abs(got - target) < best:
                best, bs = abs(got - target), float(sc)
        lg = lc + bs * shp
        meta = dict(shape_scale=round(bs, 3))
    else:
        pc_path, info = forecast_C(obj["model"], i, j, H)
        cand = obj["pool"].candidates(i, j, info["map_seq"], H)
        p4, m4 = forecast_D4(obj["model"], obj["pool"], i, j, H, obj["kmdd"], cand=cand)
        if "fallback" in m4:
            return dict(available=False, reason="没有找到足够相似的历史片段")
        lg = np.log(np.asarray(p4[1:], dtype=float) / p0)
        meta = dict(n_cand=int(m4.get("n_cand") or 0))

    ks = np.arange(1, H + 1, dtype=float)
    zlo = np.interp(ks, z["ks"], z["zlo"]) * ratio
    zhi = np.interp(ks, z["ks"], z["zhi"]) * ratio
    lo = p0 * np.exp(lg + zlo * sig * np.sqrt(ks))
    hi = p0 * np.exp(lg + zhi * sig * np.sqrt(ks))
    mid = p0 * np.exp(lg)
    pts = [dict(step=0, k=0, lo=round(p0, 4), mid=round(p0, 4), hi=round(p0, 4))]
    for n, k in enumerate(ks):
        pts.append(dict(step=int(k), k=int(k),
                        lo=round(float(lo[n]), 4), mid=round(float(mid[n]), 4),
                        hi=round(float(hi[n]), 4)))
    note = ("中心=校准中心＋现有紫线的形态，形态幅度按 |MDD|≈%.2f·σ·√H 重新标定（不含方向信息）"
            % float(obj["kmdd"])) if mode == "fuse" else \
           ("中心=零漂移＋标定幅度的状态检索形态（不含方向信息）")
    return dict(available=True, mode=mode, period=period, horizon=int(H),
                code=code, as_of=str(d.dates[i]), as_of_index=i, price=round(p0, 4),
                sigma_pct=round(sig * 100, 2), k_mdd=round(float(obj["kmdd"]), 3),
                level=float(level), level_pct=int(round(level * 100)),
                level_measured_cov_pct=(round(meas_cov, 1) if meas_cov is not None else None),
                nominal_cov=80,
                measured_cov_pct=z.get("measured_cov_pct"),
                coverage_note=_cov_note(period, H, z.get("measured_cov_pct")),
                cov_scale=z.get("cov_scale"),
                cov_vol_scale=round(float(vol_s), 4),
                band_version=z.get("version"),
                points=pts, note=note + "；带=σ·√k 标定，标称 80%", **meta)


def _mdd(prices):
    p = np.asarray(prices, dtype=float)
    p = p[np.isfinite(p)]
    if p.size < 2:
        return 0.0
    peak = np.maximum.accumulate(p)
    return float(np.min(p / peak - 1.0))
