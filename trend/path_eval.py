# -*- coding: utf-8 -*-
"""路径评分：把"紫线准不准"这件事拆成可对照、可回归的固定口径。

只有三个量，量纲都是"百分点"：

    mae_pt     逐期平均绝对偏差（pt = 百分点，|预测价 − 实际价| / **起点价** × 100）
    end_err    终点绝对相对误差（|预测终点 − 实际终点| / **实际终点** × 100）
    dir_ok     方向是否一致（起点→终点的符号是否相同；**任一为 0 视为不中**）

注意两条误差的分母不同（起点价 / 实际终点），所以 `mae_skill` 与 `end_skill` 不能相加、也不能互相比较。

对照基准固定是**零漂移**（假设价格不动：每期都等于起点价）。这是唯一有意义的基线——
中心路径没有可预测性时（见 docs/experiments.md 的 P1 探针），零漂移就是天花板，
不跟它比就不知道"模型到底有没有用"。

约定：pred / act 都是**价格序列**，第 0 个元素是起点；长度不一致时只比重叠部分。
"""
import numpy as np


def _arr(x):
    return np.asarray(x, dtype=float).ravel()


def mdd(prices):
    """峰谷最大回撤（负数，%）。"""
    p = _arr(prices)
    p = p[np.isfinite(p)]
    if p.size < 2:
        return 0.0
    peak = np.maximum.accumulate(p)
    return float(np.min(p / peak - 1.0) * 100)


def zero_drift_path(p0, n):
    """零漂移基准：n 个点全部等于 p0（n 含起点）。"""
    return np.full(int(n), float(p0), dtype=float)


def compare(pred_prices, act_prices, p0=None):
    """pred vs act 的逐期/终点/方向三条指标，外加与零漂移基准的对照。

    返回 dict；样本不足时返回 {"ok": False, "reason": ...}。
    """
    pv, av = _arr(pred_prices), _arr(act_prices)
    m = min(pv.size, av.size)
    if m < 3:
        return {"ok": False, "reason": "重叠点不足（%d < 3）" % m}
    pv, av = pv[:m], av[:m]
    p0_raw = float(pv[0]) if p0 is None else float(p0)   # 掩码**之前**的起点
    ok = np.isfinite(pv) & np.isfinite(av)
    if ok.sum() < 3:
        return {"ok": False, "reason": "有效点不足"}
    pv, av = pv[ok], av[ok]
    # 起点必须显式给、或取"掩码之前"的第 0 个元素。原来取的是掩码**之后**的 pv[0]，
    # 前一两个点缺数据时起点会滑到第 1/2 期，p0 与零漂移基准一起错位，
    # 极端情况下 mae 与 zd_mae 同时缩小、skill 变成 1.0（"预测完全等于实际"的假象）。
    if not np.isfinite(p0_raw) or p0_raw <= 0:
        return {"ok": False, "reason": "起点价不合法（第 0 个元素缺失，请显式传 p0）"}
    if not np.isclose(pv[0], p0_raw, rtol=1e-6):
        # 起点被掩掉了：误差口径会与"从起点算"不同，明确拒绝而不是给出一个可疑的数
        return {"ok": False, "reason": "起点缺失（第 0 个元素无效），无法按起点价算误差"}
    p0 = p0_raw
    if not np.isfinite(p0) or p0 <= 0:
        return {"ok": False, "reason": "起点价不合法"}
    mae = float(np.mean(np.abs(pv - av)) / p0 * 100)
    # 终点误差的分母是**实际终点**（与 mae 的"起点价"分母不同，所以两个 skill 不可相加）。
    # 头注原来写"全部以起点价为分母"，与实现不符，已改。
    end_err = float(abs(pv[-1] - av[-1]) / av[-1] * 100) if av[-1] else np.nan
    pred_ret = pv[-1] / p0 - 1.0
    act_ret = av[-1] / p0 - 1.0
    zd = zero_drift_path(p0, av.size)
    zd_mae = float(np.mean(np.abs(zd - av)) / p0 * 100)
    zd_end = float(abs(zd[-1] - av[-1]) / av[-1] * 100) if av[-1] else np.nan
    # 方向：任一端点为 0 视为"不中"（与头注一致）。原来 np.sign(0)==np.sign(0) 会让
    # "两边都不动"算作命中，把 dir_hit 轻微抬高。
    dir_ok = bool(np.sign(pred_ret) != 0 and np.sign(act_ret) != 0
                  and np.sign(pred_ret) == np.sign(act_ret))
    return {
        "ok": True, "n": int(av.size), "p0": round(p0, 4),
        "mae_pt": round(mae, 3),
        "end_err_pct": round(end_err, 3),
        "pred_ret_pct": round(float(pred_ret) * 100, 2),
        "act_ret_pct": round(float(act_ret) * 100, 2),
        "dir_ok": dir_ok,
        "mdd_pred_pct": round(mdd(pv), 2),
        "mdd_actual_pct": round(mdd(av), 2),
        # ---- 与零漂移基准对照（skill > 0 才说明"比假设不动更准"）----
        "zd_mae_pt": round(zd_mae, 3),
        "zd_end_err_pct": round(zd_end, 3),
        "mae_skill": round(1.0 - mae / zd_mae, 4) if zd_mae > 1e-9 else None,
        "end_skill": round(1.0 - end_err / zd_end, 4) if zd_end and zd_end > 1e-9 else None,
    }


def aggregate(rows, prefix=""):
    """把多条 compare() 结果汇总成中位数 / 命中率。"""
    g = [r for r in rows if r and r.get("ok")]
    if not g:
        return {}
    keys = ("mae_pt", "end_err_pct", "zd_mae_pt", "zd_end_err_pct", "mae_skill", "end_skill")
    out = {"n": len(g),
           "dir_hit": round(float(np.mean([r["dir_ok"] for r in g])) * 100, 1)}
    for k in keys:
        v = [r[k] for r in g if r.get(k) is not None]
        if v:
            out[k + "_med"] = round(float(np.median(v)), 4)
    return {prefix + k: val for k, val in out.items()}
