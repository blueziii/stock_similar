# -*- coding: utf-8 -*-
"""测试公用小工具：仓库根路径、Skip 异常、数据视图缓存。"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, os.path.join(ROOT, "web")):
    if _p not in sys.path:
        sys.path.insert(0, _p)


class Skip(Exception):
    """条件不满足（缓存没建、数据缺失）时跳过，不算失败。"""


_TD = {}


def td(period="w"):
    """共享的 TrendData（构建一次，多个测试复用；一个 DataSet 几百 MB，别反复建）。"""
    if period not in _TD:
        from trend.data import TrendData
        _TD[period] = TrendData(period)
    return _TD[period]


def pick_code(d, prefer="sz300979"):
    """挑一只有足够历史的股票。"""
    import numpy as np
    if prefer in d.idx:
        j = int(d.idx[prefer])
        if np.isfinite(d.Lg[:, j]).sum() > 200:
            return prefer
    for j, c in enumerate(d.codes):
        if np.isfinite(d.Lg[:, j]).sum() > int(d.T * 0.8):
            return c
    raise Skip("找不到有足够历史的股票")


def require(cond, msg):
    if not cond:
        raise AssertionError(msg)
