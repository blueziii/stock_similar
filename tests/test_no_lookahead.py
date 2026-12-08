# -*- coding: utf-8 -*-
"""未来信息测试：**改 as_of 之后的行情，不能改变 as_of 之前的预测。**

这是整个趋势引擎最重要的一条不变式。2026-12 之前它是破的：
`path_sim.simulate()` 拿整池残差（含 as_of 之后的样本）造形状，
所以"2025-06 的回放"里混进了 2025-07 之后才发生的波动，
`trend/replay.py` 和 `trend/path_roll*.py` 的结论全部受污染。

修法见 trend/path_sim.py 的模块头：残差池带 `pool_didx` 按成熟度隔离 +
walk-forward 分折模型按 as_of 选。这里的测试就是那道闸门。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _util import td, pick_code, require, Skip  # noqa: E402


def _sim_cache(period, H):
    from trend.path_sim import _load_cache, cache_ok
    t = td(period)
    b = _load_cache(t, H)
    ok, why = cache_ok(b, t, H)
    if not ok:
        raise Skip(f"{period} H={H} 的 path_sim 缓存不可用（{why}），先跑 "
                   f"scripts/rebuild_trend_cache.py --period {period} --horizon {H}")
    return t, b


def test_simulate_ignores_future_bars():
    """篡改 as_of 之后的所有价格，同一时点的紫线必须一模一样。"""
    from trend.path_sim import simulate
    t, b = _sim_cache("w", 26)
    d = t.d
    code = pick_code(d)
    j = int(d.idx[code])
    last = int(np.where(np.isfinite(d.Lg[:, j]))[0][-1])
    # 取一个落在"折模型"区间的 as_of：这样最终模型（训练到最新）不会被用到，
    # 才有意义——as_of 太靠近末尾时会走最终模型，那条路径本来就该随新数据变化。
    i = int(b.get("reg_causal_from") or 0) - 6
    if i < b["blocks"][0]["start"] + 5:
        i = last - 8
    a = simulate(t, code, as_of_index=i, H=26)
    require(a is not None, f"as_of_index={i} 竟然没有可用模型，回放功能会缺口")

    Lg_orig = d.Lg
    Lg_new = Lg_orig.copy()
    rng = np.random.default_rng(12345)
    n_future = Lg_new[i + 1:].shape
    Lg_new[i + 1:] = (Lg_new[i + 1:] +
                      rng.normal(0.0, 0.5, size=n_future).astype(np.float32))
    try:
        d.Lg = Lg_new
        b2 = simulate(t, code, as_of_index=i, H=26)
    finally:
        d.Lg = Lg_orig
    require(b2 is not None, "篡改未来数据后 simulate 忽然返回 None")
    pa = [q["price"] for q in a["medoid"]]
    pb = [q["price"] for q in b2["medoid"]]
    require(pa == pb,
            "紫线用到了 as_of 之后的数据：篡改未来后路径变了\n  原 %s\n  改 %s" % (pa[:6], pb[:6]))
    require([q["price"] for q in a["trend_path"]] == [q["price"] for q in b2["trend_path"]],
            "骨架路径用到了 as_of 之后的数据")
    return f"as_of={a['as_of']} 模型={a['model_used']} 路径 {len(pa)} 点完全一致"


def test_simulate_pool_is_matured_only():
    """残差池里被用到的样本必须全部在 as_of 之前走完预测窗口。"""
    from trend.path_sim import simulate
    t, b = _sim_cache("w", 26)
    d = t.d
    code = pick_code(d)
    i = int(b.get("reg_causal_from") or d.T - 1) - 6
    out = simulate(t, code, as_of_index=i, H=26)
    require(out is not None, "没有可用情景")
    H = int(out["H"])
    require(out["pool_matured"] <= out["pool_total"],
            "成熟残差数不该超过池总数")
    pool_didx = np.asarray(b["pool_didx"])
    n_matured = int((pool_didx + H <= i).sum())
    require(out["pool_matured"] == n_matured,
            "pool_matured(%d) 与按成熟度筛出来的行数(%d)不一致"
            % (out["pool_matured"], n_matured))
    return f"as_of 时可用残差 {n_matured} / 池内 {len(pool_didx)}"


def test_models_for_is_causal():
    """as_of 落在折内 → 用该折模型；早于第一折 → 明确拒绝（不伪造）。"""
    from trend.path_sim import _models_for
    t, b = _sim_cache("w", 26)
    start0 = int(b["blocks"][0]["start"])
    mid = int(b["blocks"][0]["start"]) + 5
    reg, label = _models_for(b, start0 - 1)
    require(reg is None, "as_of 早于第一折时应该拒绝出图，而不是拿未来模型凑一条线")
    require("因果" in label or "早于" in label, "拒绝原因没说清楚：%s" % label)
    reg2, label2 = _models_for(b, mid)
    require(reg2 is not None and "折" in label2,
            "折内 as_of 应该用该折模型，实际：%s" % label2)
    live = int(b.get("reg_causal_from") or 0)
    if live:
        reg3, label3 = _models_for(b, live)
        require(reg3 is not None and "最终" in label3,
                "as_of 不早于最终模型因果边界时应走最终模型，实际：%s" % label3)
    return "折内/太早/实盘三种情形都符合因果约定"


def test_features_row_ignores_future():
    """特征行本身也不能读未来：篡改未来后特征向量必须完全相同。"""
    from trend.path_predict import features_row
    t = td("w")
    d = t.d
    code = pick_code(d)
    i = d.T - 10
    a = features_row(t, i, code).copy()
    Lg_orig = d.Lg
    Lg_new = Lg_orig.copy()
    Lg_new[i + 1:] += np.float32(0.7)
    try:
        d.Lg = Lg_new
        b = features_row(t, i, code)
    finally:
        d.Lg = Lg_orig
    require(np.array_equal(np.nan_to_num(a), np.nan_to_num(b)),
            "特征行用到了 as_of 之后的数据")
    return "42 维特征全部与未来数据无关"
