# -*- coding: utf-8 -*-
"""相似度引擎：只负责「找出可参考的历史片段」，不产出任何预测。

复用旧版 `web/engine.py` 的匹配算法（形态 + 量能 + 振幅 + KDJ + MACD + 市场环境六维加权），
但强制 `as_of`（候选片段的后续收益必须完整早于预测时点）——V2.0 修好的时间边界，
这一层是它的唯一入口。
"""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "web"))

from engine import PRESETS, TMPL_LEN  # noqa: E402


def template_window(d, code, as_of, tmpl_len=None):
    """默认模板 = as_of 往前 tmpl_len 期（与页面默认一致）。"""
    L = int(tmpl_len or TMPL_LEN.get(d.period, 52))
    i1 = int(as_of)
    i0 = i1 - L + 1
    if i0 < 0:
        raise ValueError("历史不足以构成模板")
    if code not in d.idx:
        raise ValueError("该周期下没有这只股票")
    return i0, i1, L


def find_analogs(E, period, code, as_of, tmpl_len=None, top=30,
                 thr=0.85, wmode="heavy", w=None):
    """返回 (engine 结果, 候选片段列表[dict])。

    候选片段列表来自 engine 的 `cands`（按综合相似度降序的前 top 段，未做展示去重），
    每项含 code / end / si / ci / corr。
    """
    d = E.get(period)
    i0, i1, L = template_window(d, code, as_of, tmpl_len)
    w = w or PRESETS.get(wmode, PRESETS["heavy"])
    r = E.analog(period, code, i0, i1, thr, w=w, multi=False,
                 as_of=int(as_of), raw=int(top))
    cands = r.get("cands") or []
    return r, cands
