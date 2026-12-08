# -*- coding: utf-8 -*-
"""回测口径测试：按日期切分不能把同一天拆到两边；脏样本必须被剔掉。

这两条都是 2026-12 复查时补上的：
  · 原来按"样本条数"切，同一天 8 只股票会被切到拟合段和检验段两边 → 横截面泄漏；
  · 原来不检查价格合理性，`sh603248` 复权价趋零（|ln 误差| = 23.96）把均值从 0.165 拉到 0.703。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _util import require, Skip  # noqa: E402


def test_split_never_breaks_a_day():
    from trend.path_roll import split_by_date
    # 3 个日期，每个 4 只股票
    samples = [{"i": i} for i in (100, 101, 102) for _ in range(4)]
    fit, test = split_by_date(samples, 2.0 / 3.0)
    fi = {s["i"] for s in fit}
    ti = {s["i"] for s in test}
    require(fi & ti == set(), f"同一天同时出现在拟合段和检验段：{fi & ti}")
    require(fi | ti == {100, 101, 102}, "日期被漏掉了")
    require(min(ti) > max(fi), f"检验段起点不晚于拟合段终点：fit={sorted(fi)} test={sorted(ti)}")
    return f"拟合 {sorted(fi)} / 检验 {sorted(ti)}，同一日期未拆开"


def test_split_edge_cases():
    from trend.path_roll import split_by_date
    require(split_by_date([], 2 / 3) == ([], []), "空输入应返回两个空列表")
    one = [{"i": 5}, {"i": 5}]
    f, t = split_by_date(one, 2 / 3)
    require(len(f) == 2 and len(t) == 2, "只有一天时不能切（返回同一批）")
    return "空输入/单日期都能安全退化"


def test_sane_rejects_dirty_prices():
    from trend.path_roll import _sane
    require(_sane(10.0, {1: 10.2, 2: 10.5}), "正常样本被判为脏")
    require(not _sane(10.0, {1: 0.001, 2: 0.002}), "复权价趋零的样本必须剔除")
    require(not _sane(0.2, {1: 0.2}), "起点价低于 0.5 元应剔除")
    require(not _sane(10.0, {1: 10.0, 2: 900.0}), "窗口内 90 倍价差应剔除（极端复权/换板）")
    require(not _sane(10.0, {}), "没有真实价格应剔除")
    return "趋零价/极端价差/空价格都被挡住"


def test_mature_start_respects_pool():
    """mature_start 给出的时点，必须真的能用上足够多的成熟残差。"""
    from trend.path_roll import mature_start
    from trend.path_sim import _load_cache, cache_ok
    from _util import td
    t = td("w")
    b = _load_cache(t, 26)
    ok, why = cache_ok(b, t, 26)
    if not ok:
        raise Skip(f"path_sim 缓存不可用（{why}）")
    ms = mature_start(b, 26)
    require(ms is not None, "应能算出回测起点")
    pd_ = b["pool_didx"]
    n = int((pd_ + 26 <= ms).sum())
    require(n >= int(len(pd_) * 0.2) - 200,
            f"起点 {ms} 处只有 {n} 条成熟残差，不到池子 20%")
    return f"起点 idx={ms}（{t.d.dates[ms]}），此刻成熟残差 {n}/{len(pd_)}"
