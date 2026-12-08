# -*- coding: utf-8 -*-
"""路径测试：紫线的逐日误差 / 终点误差 / 方向命中，以及与零漂移基准的对照。

口径都在 `trend/path_eval.py`（一处定义，replay / 测试共用）。
这里用构造出来的序列做"已知答案"校验，防止口径被改坏：
  · 预测 == 实际 → 误差 0、方向命中；
  · 预测 == 零漂移 → skill 恰好为 0；
  · 长度不等 → 只比重叠部分。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _util import require  # noqa: E402


def test_exact_match_scores_zero():
    from trend.path_eval import compare
    act = np.array([10.0, 10.5, 9.8, 11.2, 12.0])
    r = compare(act, act)
    require(r["ok"], "完全相同的两条路径居然算失败")
    require(r["mae_pt"] < 1e-9, f"MAE 应为 0，实际 {r['mae_pt']}")
    require(r["end_err_pct"] < 1e-9, f"终点误差应为 0，实际 {r['end_err_pct']}")
    require(r["dir_ok"], "涨幅一致时方向应判对")
    require(abs(r["mae_skill"] - 1.0) < 1e-6, "MAE skill 应为 1（误差 0）")
    return "MAE/终点误差/方向 三条口径都对齐"


def test_zero_drift_baseline_has_zero_skill():
    """把"紫线"换成一条横线，skill 必须正好是 0——这正是零漂移基准的定义。"""
    from trend.path_eval import compare, zero_drift_path
    act = np.array([10.0, 10.4, 9.6, 10.9, 11.5])
    zd = zero_drift_path(act[0], act.size)
    r = compare(zd, act)
    require(abs(r["mae_pt"] - r["zd_mae_pt"]) < 1e-9, "横线自己的 MAE 应等于零漂移 MAE")
    require(abs(r["mae_skill"]) < 1e-9, f"零漂移的 skill 应为 0，实际 {r['mae_skill']}")
    return "skill 定义与零漂移基准自洽"


def test_better_than_zero_drift_is_positive_skill():
    from trend.path_eval import compare
    act = np.array([10.0, 10.5, 11.0, 11.8, 12.5])
    good = act * 1.0 + np.array([0, 0.05, -0.05, 0.02, 0.0])   # 贴着真实走
    r = compare(good, act)
    require(r["mae_skill"] > 0.5, f"贴着真实的路径 skill 应该很高，实际 {r['mae_skill']}")
    return f"贴真实路径的 skill = {r['mae_skill']}"


def test_direction_flag():
    from trend.path_eval import compare
    up = np.array([10.0, 10.2, 10.6])
    down = np.array([10.0, 9.8, 9.4])
    r = compare(up, down)
    require(not r["dir_ok"], "预测涨、实际跌，方向应判错")
    return "方向判定不依赖幅度"


def test_length_mismatch_uses_overlap():
    from trend.path_eval import compare
    pv = np.array([10.0, 10.5, 11.0, 11.5, 12.0])
    av = np.array([10.0, 10.4, 10.9])       # 后面还没发生
    r = compare(pv, av)
    require(r["ok"] and r["n"] == 3, f"应只比重叠的 3 个点，实际 {r.get('n')}")
    return "重叠部分计算"


def test_too_short_is_rejected():
    from trend.path_eval import compare
    r = compare(np.array([10.0, 10.1]), np.array([10.0, 10.2]))
    require(not r["ok"], "少于 3 个点应明确拒绝，而不是给出噪声指标")
    return r["reason"]


def test_aggregate_median_and_hit():
    from trend.path_eval import compare, aggregate
    act1 = np.array([10.0, 10.5, 11.0])
    act2 = np.array([20.0, 19.0, 18.0])
    rows = [compare(act1, act1), compare(act2 * 1.02, act2)]
    agg = aggregate(rows)
    require(agg["n"] == 2, "样本数统计错")
    require(agg["dir_hit"] == 100.0, f"两条都该命中方向，实际 {agg['dir_hit']}")
    return "汇总口径可用"
