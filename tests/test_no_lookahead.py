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

H = 26          # 这套测试统一用周线主档（与 scripts/rebuild_trend_cache.py 的默认重建档一致）


def _sim_cache(period, H):
    from trend.path_sim import _load_cache, cache_ok
    t = td(period)
    b = _load_cache(t, H)
    ok, why = cache_ok(b, t, H)
    if not ok:
        raise Skip(f"{period} H={H} 的 path_sim 缓存不可用（{why}），先跑 "
                   f"scripts/rebuild_trend_cache.py --period {period} --horizon {H}")
    return t, b


def test_pool_residuals_are_not_pre_centered():
    """**缓存里的残差必须是未去偏的**（v3.3 的漏洞在 build 阶段就已经把未来揉进去了）。

    v3.3：`build()` 里 `eps_bias = eps.mean(axis=0)` 对**全部** OOF 残差求均值、减掉、落盘，
    于是缓存里的残差逐期均值≈0 —— 这个"0"里含着 as_of 之后那些折的偏差，之后再怎么按
    成熟度筛都筛不掉。这条测试直接盯缓存内容：行均值必须**明显不为 0**（那才是模型真实的
    样本外偏差），且必须声明 `bias_scope="per_asof"`。
    """
    from trend.path_sim import _load_cache, cache_ok
    t = td("w")
    b = _load_cache(t, H)
    ok, why = cache_ok(b, t, H)
    if not ok:
        raise Skip(f"path_sim 缓存不可用（{why}）")
    require(b.get("bias_scope") == "per_asof",
            "缓存没有 bias_scope=per_asof —— 口径不是'按 as_of 现算偏差'")
    require(b.get("eps_raw") is not None, "缓存里没有 eps_raw（未去偏残差）")
    eps = np.asarray(b["eps_raw"], dtype=np.float64)
    row_mean = np.nanmean(eps, axis=0)
    mx = float(np.nanmax(np.abs(row_mean)))
    require(mx > 1e-5,
            "缓存残差的逐期均值几乎为 0（%.2e）：说明在 build 阶段就对全池做了去偏，"
            "历史 as_of 会用到它之后的折（未来信息）" % mx)
    # 只用"as_of 时已成熟"的那批算均值，必须与全池均值不同 —— 相同就说明偏差是全局常量
    pool_didx = np.asarray(b["pool_didx"], dtype=np.int64)
    i = int(b.get("reg_causal_from") or t.T - 1) - 6
    early = eps[(pool_didx + H <= i)]
    if early.size:
        em = np.nanmean(early, axis=0)
        require(not np.allclose(em, row_mean, atol=1e-12),
                "早期成熟样本的均值与全池均值完全一致，偏差实际上还是'全局'的")
    return (f"缓存残差逐期均值最大 {mx*100:.3f}%（未去偏），"
            f"全池 {row_mean[0]*100:+.3f}% vs 早期 {np.nanmean(early, axis=0)[0]*100:+.3f}%")


def test_simulate_bias_is_per_asof():
    """**这条盯的是 V3.7 修的 P0**：残差去偏量必须只用 as_of 当时已成熟的残差。

    v3.3 的做法是在 `build()` 里对**全部** OOF 残差求一次均值、减掉、落盘
    （`eps_bias`），而 `simulate()` 的成熟度筛选发生在中心化**之后** ——
    历史 as_of 的去偏量里因此混进了它之后那些折的残差，等于未来信息进了校准。

    测法：把"as_of 时还没走完预测窗口"的那些残差行替换成量级大得多的垃圾值。
    成熟行一个没动，所以：
      · 修好后 → 紫线与骨架都必须**逐点相同**；
      · v3.3 那种全局去偏 → 偏差被垃圾值拉走，紫线一定变。
    注意**改 `d.Lg` 是测不出这个漏洞的**（残差来自缓存，不在 `Lg` 里），
    上面那条 `test_simulate_ignores_future_bars` 只能覆盖进程内的数据结构。
    """
    from trend.path_sim import simulate
    t, b = _sim_cache("w", 26)
    d = t.d
    code = pick_code(d)
    i = int(b.get("reg_causal_from") or d.T - 1) - 6
    a = simulate(t, code, as_of_index=i, H=26)
    require(a is not None, f"as_of_index={i} 没有可用情景，测试无法进行")
    H = int(a["H"])
    require(a.get("bias_scope") == "per_asof",
            "simulate 没有声明 bias_scope=per_asof（缓存可能还是旧的全局去偏口径，重建一次）")
    pool_didx = np.asarray(b["pool_didx"], dtype=np.int64)
    immature = (pool_didx + H > i) & (pool_didx + 1 < d.T)
    require(int(immature.sum()) > 0,
            "残差池里没有'as_of 时未成熟'的行，这条测试失去意义（换个更早的 as_of）")
    eps0 = b["eps"]
    eps_bad = eps0.copy()
    rng = np.random.default_rng(7)
    eps_bad[immature] = rng.normal(0.0, 3.0, size=eps_bad[immature].shape).astype(eps0.dtype)
    eps_raw0 = b.get("eps_raw")
    try:
        b["eps"] = eps_bad
        b["eps_raw"] = eps_bad
        c = simulate(t, code, as_of_index=i, H=26)
    finally:
        b["eps"] = eps0
        if eps_raw0 is not None:
            b["eps_raw"] = eps_raw0
    require(c is not None, "替换未成熟残差后 simulate 忽然返回 None")
    pa = [q["price"] for q in a["medoid"]]
    pc = [q["price"] for q in c["medoid"]]
    require(pa == pc,
            "把 as_of 之后才成熟的残差换成垃圾值后，历史紫线变了 → 去偏或抽样用到了未来残差\n"
            "  原 %s\n  改 %s" % (pa[:6], pc[:6]))
    require([q["price"] for q in a["trend_path"]] == [q["price"] for q in c["trend_path"]],
            "骨架路径受未成熟残差影响")
    return (f"as_of={a['as_of']}：篡改 {int(immature.sum())} 行未成熟残差，"
            f"紫线/骨架逐点不变（去偏量 {a.get('bias_sum_pct')}%）")


def test_bias_estimate_differs_by_asof():
    """两个不同 as_of 的去偏量应当不同 —— 若恒等于同一个常数，说明又是"全局偏差"。"""
    from trend.path_sim import simulate
    t, b = _sim_cache("w", 26)
    d = t.d
    code = pick_code(d)
    live = int(b.get("reg_causal_from") or d.T - 1)
    outs = []
    for delta in (6, 26):
        i = live - delta
        o = simulate(t, code, as_of_index=i, H=26)
        if o is not None:
            outs.append((o["as_of"], o.get("bias_sum_pct")))
    require(len(outs) >= 2, "两个 as_of 至少要有一次能出图才谈得上比较")
    g = b.get("eps_bias_global")
    if g:
        gsum = round(float(np.sum(g)) * 100, 3)
        require(any(v != gsum for _, v in outs),
                "每个 as_of 的去偏量都等于全局均值 %s → 还是全局去偏" % gsum)
    return "；".join(f"{a}: {v}%" for a, v in outs)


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
