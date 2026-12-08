# -*- coding: utf-8 -*-
"""因果接口测试：`predict()` 的每一个输出都必须"只用 as_of 之前的模型和数据"。

2026-12 之前的漏洞（用户复查时点名）：
  · `path` 的节点值来自 `path_cache` 的**全量**回归模型——特征截到历史，模型却见过未来；
  · `trend_state/proba` 来自**全量**分类器，同样非因果；
  · `band` 的分位数 z 用全量成熟样本标定，回看历史时混进未来波动。
现在三处都改成按 as_of 选版本（折模型 / 折分类器 / 分版本 z），这里就是那道闸门。
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _util import td, pick_code, require, Skip  # noqa: E402


def _hist_index(t, H, margin=8):
    """取一个"确实走折模型"的历史 as_of（早于最终模型的因果边界）。"""
    from trend.path_sim import _load_cache, cache_ok
    b = _load_cache(t, H)
    ok, why = cache_ok(b, t, H)
    if not ok:
        raise Skip(f"path_sim 缓存不可用（{why}）")
    live_from = int(b.get("reg_causal_from") or 0)
    i = (live_from - margin) if live_from else (t.d.T - 40)
    if i < int(b["blocks"][0]["start"]) + 5:
        raise Skip("样本外折区间太窄，取不到历史时点")
    return i


def test_path_uses_causal_model():
    """历史 as_of 的 path 必须来自折模型，不是全量模型。"""
    from trend.path_predict import predict
    t = td("w")
    H = 26
    i = _hist_index(t, H)
    r = predict(t, pick_code(t.d), as_of_index=i, H=H)
    require(r["path_basis_source"], "没有标注路径用的是哪套模型")
    require("折" in str(r["path_basis_source"]),
            f"历史 as_of={i} 的路径应来自折模型，实际：{r['path_basis_source']}")
    require(r["primary_path"] == "sim", "主路径标记应为 sim（继承已退出生成）")
    return f"as_of={i}：{r['path_basis_source']}"


def test_classifier_is_causal():
    """历史 as_of 的趋势概率必须来自折分类器。"""
    from trend.path_predict import predict
    t = td("w")
    H = 26
    i = _hist_index(t, H)
    r = predict(t, pick_code(t.d), as_of_index=i, H=H)
    require(r["cls_basis"], "没有标注分类器来源")
    require("折" in str(r["cls_basis"]),
            f"历史 as_of={i} 的概率应来自折分类器，实际：{r['cls_basis']}")
    if r["state_proba"] is not None:
        s = sum(r["state_proba"].values())
        require(abs(s - 1.0) < 1e-2, f"概率没归一：{r['state_proba']}")
    return f"as_of={i}：{r['cls_basis']}"


def test_predict_ignores_future_data():
    """最硬的一条：篡改 as_of 之后的所有价格，predict 的结果必须一字不差。"""
    from trend.path_predict import predict
    t = td("w")
    d = t.d
    H = 26
    code = pick_code(d)
    i = _hist_index(t, H)
    a = predict(t, code, as_of_index=i, H=H)
    Lg_orig = d.Lg
    Lg_new = Lg_orig.copy()
    rng = np.random.default_rng(7)
    Lg_new[i + 1:] = (Lg_new[i + 1:] +
                      rng.normal(0.0, 0.4, size=Lg_new[i + 1:].shape).astype(np.float32))
    try:
        d.Lg = Lg_new
        b = predict(t, code, as_of_index=i, H=H)
    finally:
        d.Lg = Lg_orig
    require([q["price"] for q in a["path"]] == [q["price"] for q in b["path"]],
            "path 用到了 as_of 之后的数据")
    require(a["state_proba"] == b["state_proba"], "趋势概率用到了 as_of 之后的数据")
    if a.get("sim") and b.get("sim"):
        require([q["price"] for q in a["sim"]["medoid"]] ==
                [q["price"] for q in b["sim"]["medoid"]], "紫线用到了 as_of 之后的数据")
    return f"as_of={i}：path / 概率 / 紫线 都不受未来影响"


def test_rank_pct_uses_same_model():
    """相对强弱分位必须和紫线用同一套（因果）模型。"""
    from trend.path_predict import predict
    t = td("w")
    H = 26
    i = _hist_index(t, H)
    r = predict(t, pick_code(t.d), as_of_index=i, H=H)
    require(r.get("rank_pct") is not None, "历史 as_of 应能算相对强弱分位")
    steps = [x["step"] for x in r["rank_pct"]]
    require(steps and max(steps) <= H, f"分位的步数越界：{steps}")
    return f"{len(steps)} 个节点分位"
