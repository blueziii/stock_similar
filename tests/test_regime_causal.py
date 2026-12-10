# -*- coding: utf-8 -*-
"""走势状态与轨迹预测的**因果闸门**：截断未来行情，`as_of` 之前的一切必须逐点不变。

守三件事（对应 trend/regime_model.py、regime_transition.py、trajectory_forecast.py）：

1. **状态标签**：t 时点的状态只用 <= t 的行情。把 t 之后的 K 线全删掉，状态序列
   在 t 之前必须一字不差。
2. **状态定义（阈值 / 混合质心）**：只用训练段（t <= cutoff）的行拟合。删掉 cutoff
   之后的行情，阈值与质心必须不变；否则"分位点"就偷看了未来。
3. **路径生成**：`forecast_C` / `forecast_D`（含历史片段检索池 `PathPool`）在同一个
   as_of 上，前后两次必须给出同一串价格——检索池里绝不能出现"窗口还没走完"的片段。

这组测试用**合成行情**（固定 seed 的随机游走），不依赖任何缓存，因此可以在任何机器上跑。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from _util import require  # noqa: E402


class _D:
    """最小数据视图：趋势引擎里只被 `Lg` 用到的那部分。"""
    pass


def _fake(T=300, N=80, seed=0):
    rng = np.random.default_rng(seed)
    # 让不同股票有不同的漂移与波动，状态才会分化
    mu = rng.normal(0.0006, 0.0010, size=N)
    sd = rng.normal(0.030, 0.006, size=N)
    r = mu[None, :] + sd[None, :] * rng.standard_normal((T, N))
    Lg = np.cumsum(r, axis=0)
    d = _D()
    d.Lg = Lg.astype(np.float32)
    d.T, d.N = T, N
    d.dates = np.array(["d%03d" % i for i in range(T)], dtype=object)
    d.codes = ["s%02d" % j for j in range(N)]
    d.mkt = None
    d.feat = None
    return d


def _model(d, cutoff, H=13):
    from trend.regime_model import RegimeModel, state_features
    feats = state_features(d, "w")
    return RegimeModel("w", kind="rule").fit(d, feats, cutoff, H)


def test_state_labels_ignore_future_bars():
    """删掉 as_of 之后的 K 线，状态序列在 as_of 之前必须一模一样。"""
    full = _fake()
    cut = 180
    trunc = _fake()
    trunc.Lg = full.Lg[:cut + 1].copy()
    trunc.T = cut + 1
    trunc.dates = full.dates[:cut + 1]
    a = _model(full, cut)
    b = _model(trunc, cut)
    n = cut + 1
    require(np.array_equal(a.states[:n], b.states[:n]),
            "状态标签受未来行情影响：前 %d 期有 %d 处不同" % (
                n, int((a.states[:n] != b.states[:n]).sum())))
    require(a.spec.params == b.spec.params,
            "状态阈值随未来行情变化：%r vs %r" % (a.spec.params, b.spec.params))


def test_state_thresholds_only_see_training_rows():
    """状态定义（分位点）只用训练段：训练段之后的分布怎么变都不该影响阈值。"""
    a = _fake(seed=0)
    b = _fake(seed=0)
    cut = 180
    # 把训练段之后的价格整体翻倍抬升 —— 若阈值偷看未来，参数一定变
    b.Lg[cut + 1:] = b.Lg[cut + 1:] + 1.5
    ma = _model(a, cut)
    mb = _model(b, cut)
    require(ma.spec.params == mb.spec.params,
            "分位点阈值的拟合用了训练段之后的数据")


def test_forward_and_path_ignore_future_bars():
    """状态演变（半马尔可夫）与 C/D 路径：同一个 as_of，删掉未来后逐点相同。"""
    from trend.trajectory_forecast import PathPool, forecast_C, forecast_D, fit_blend
    full = _fake()
    cut = 180
    H = 13
    trunc = _fake()
    trunc.Lg = full.Lg[:cut + 1].copy()
    trunc.T = cut + 1
    trunc.dates = full.dates[:cut + 1]

    mf = _model(full, cut, H)
    mt = _model(trunc, cut, H)
    i, j = cut, 3

    pf, _ = forecast_C(mf, i, j, H)
    pt, _ = forecast_C(mt, i, j, H)
    require(np.allclose(pf, pt, rtol=0, atol=1e-12), "C 路径受未来行情影响")

    # 检索池：池子右端由 cutoff 决定，且每个片段的窗口必须已走完
    pool = PathPool(mf, full, H, period="w")
    require(int(pool.last) <= cut,
            "检索池越过了 cutoff：last=%d > cutoff=%d" % (pool.last, cut))
    cal = (1.0, 0.0)
    df, ef = forecast_D(mf, pool, i, j, H, cal=cal)
    pool_t = PathPool(mt, trunc, H, period="w")
    dt_, et = forecast_D(mt, pool_t, i, j, H, cal=cal)
    require(np.allclose(df, dt_, rtol=0, atol=1e-12),
            "D 路径受未来行情影响（检索池拿到未成熟片段？）")
    require(("n_cand" in ef) == ("n_cand" in et), "D 的候选集构成不一致")


def test_pool_rejects_immature_segments():
    """检索池里任何一个候选片段都必须满足 t' + H <= cutoff（否则就是"用了未来的后续"）。"""
    from trend.trajectory_forecast import PathPool
    d = _fake()
    cut = 170
    H = 13
    m = _model(d, cut, H)
    pool = PathPool(m, d, H, period="w")
    require(pool.last + H <= cut, "检索池右端 + H 仍越过 cutoff")
    t = int(pool.last)
    fut = d.Lg[t + 1:t + 1 + H]
    require(np.isfinite(fut).any(), "检索池右端的片段窗口根本没有行情，说明边界算错了")


def test_semimarkov_probabilities_are_normalized():
    """前向递推每一步的状态分布必须和为 1（漏归一化会让"概率"变成任意数）。"""
    from trend.regime_transition import SemiMarkov
    d = _fake()
    m = _model(d, 200, 13)
    sm = SemiMarkov(m.stats)
    for s0 in range(4):
        P, _ = sm.forward(s0, 1, 10)
        require(np.allclose(P.sum(axis=1), 1.0, atol=1e-9),
                "状态 %d 的前向分布没有归一化" % s0)

