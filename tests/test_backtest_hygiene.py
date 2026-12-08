# -*- coding: utf-8 -*-
"""回测口径测试：按日期切分不能把同一天拆到两边；purge 必须生效；脏样本必须剔掉。

这几条都是 2026-12 复查时补上的：
  · 原来按"样本条数"切，同一天 8 只股票会被切到拟合段和检验段两边 → 横截面泄漏；
  · 原来没有 purge，拟合段最后一条的真实结果（H 期后）落在检验段里 → 时间泄漏；
  · 唯一日期不足时原来返回"同一批数据当两段" → 自评；
  · 原来不检查价格合理性，`sh603248` 复权价趋零（|ln 误差| = 23.96）把均值从 0.165 拉到 0.703。
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _util import require, Skip  # noqa: E402


def _mk(dates, per=5):
    return [{"i": d} for d in dates for _ in range(per)]


def test_split_never_breaks_a_day():
    from trend.path_roll import split_by_date
    samples = _mk([100, 101, 102, 103, 104])          # 5 天 × 5 只 = 25 条
    fit, test = split_by_date(samples, 2.0 / 3.0, purge=0)
    require(fit and test, f"应当切得出来，实际 fit={fit} test={test}")
    fi = {s["i"] for s in fit}
    ti = {s["i"] for s in test}
    require(fi & ti == set(), f"同一天同时出现在拟合段和检验段：{fi & ti}")
    require(fi | ti == {100, 101, 102, 103, 104}, "日期被漏掉了")
    require(min(ti) > max(fi), f"检验段起点不晚于拟合段终点：fit={sorted(fi)} test={sorted(ti)}")
    return f"拟合 {sorted(fi)} / 检验 {sorted(ti)}，同一日期未拆开"


def test_split_applies_purge():
    """拟合段的 i + purge 必须严格小于检验段起点（预测窗口不能跨过切点）。"""
    from trend.path_roll import split_by_date
    samples = _mk(list(range(100, 120)))              # 20 天
    H = 5
    fit, test = split_by_date(samples, 2.0 / 3.0, purge=H)
    require(fit and test, "应当切得出来")
    cut = min(s["i"] for s in test)
    bad = [s["i"] for s in fit if s["i"] + H >= cut]
    require(not bad, f"这些拟合样本的真实结果落进了检验段（i+H >= {cut}）：{sorted(set(bad))}")
    return f"purge={H}：拟合段最晚 {max(s['i'] for s in fit)}，检验段从 {cut} 起"


def test_split_refuses_when_too_small():
    from trend.path_roll import split_by_date
    require(split_by_date([], 2 / 3) == (None, None), "空输入应明确拒绝")
    one = _mk([5])
    require(split_by_date(one, 2 / 3) == (None, None), "只有一天时必须拒绝，不能自评")
    two = _mk([5, 6])
    require(split_by_date(two, 2 / 3) == (None, None), "两天也必须拒绝（切完某段为空）")
    tiny = _mk([10, 11, 12, 13, 14], per=1)          # 5 条 < min_each
    require(split_by_date(tiny, 2 / 3) == (None, None), "样本太少必须拒绝")
    return "空/单日/两日/样本不足 都返回 (None, None)"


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
