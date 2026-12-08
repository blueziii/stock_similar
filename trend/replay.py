# -*- coding: utf-8 -*-
"""V2.9 P6：历史预测回放。

选一个过去的日期，把**当时**模型会画出的紫线调出来，与后来真实成交价对比，
给出终点误差、路径 MAE、方向是否判断正确、最大回撤误差。

用途：这是检验"紫线到底准不准、有没有变准"的唯一办法——所有模型改动都要过这一关。

诚实边界（重要）：
  · 特征严格按 as_of 截断，不会偷看未来；
  · 但模型权重是在「前 75% 时点」训练的，回放日期如果晚于这个切点，
    模型参数"见过"那段行情（口径没错，但不是在那个时点现场训练的）。
    返回里用 in_train 标出来，页面也会写清楚。

用法：
    python -m trend.replay --period w --code sz300979 --back 13 --H 26
"""
import os
import sys
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def _mdd(prices):
    p = np.asarray(prices, dtype=float)
    if p.size < 2:
        return 0.0
    peak = np.maximum.accumulate(p)
    return float(np.min(p / peak - 1.0))


def replay(td, code, back=13, H=26):
    """返回一次回放的预测路径、真实路径与误差指标。"""
    from trend.path_sim import simulate, SIM_ROUNDS
    d = td.d
    j = int(d.idx[code])
    ok = np.where(np.isfinite(d.Lg[:, j]))[0]
    if ok.size == 0:
        return {"error": "该股票没有有效行情"}
    last = int(ok[-1])
    i = last - int(back)
    if i < 80:
        return {"error": "回放位置太早，样本不足以算结构特征"}
    pred = simulate(td, code, as_of_index=i, H=H)
    if not pred:
        return {"error": "该档位还没有情景缓存，请先进入该档位构建一次"}

    med = [{"step": int(q["step"]), "price": float(q["price"])} for q in pred["medoid"]]
    p0 = float(pred["p0"])

    act = []
    for q in med:
        t = i + q["step"]
        if 0 <= t < d.T and np.isfinite(d.Lg[t, j]):
            act.append({"step": q["step"], "price": round(float(np.exp(d.Lg[t, j])), 2)})
    if len(act) < 3:
        return {"error": "回放点之后没有足够的真实行情"}

    # 误差（只算重叠步）
    amap = {q["step"]: q["price"] for q in act}
    pairs = [(q["price"], amap[q["step"]]) for q in med if q["step"] in amap]
    pv = np.array([a for a, _ in pairs], dtype=float)
    av = np.array([b for _, b in pairs], dtype=float)
    mae_pt = float(np.mean(np.abs(pv - av)) / p0 * 100)
    end_err = float(abs(pv[-1] - av[-1]) / av[-1] * 100)
    pred_ret = float(pv[-1] / p0 - 1)
    act_ret = float(av[-1] / p0 - 1)
    dir_ok = bool(np.sign(pred_ret) == np.sign(act_ret))

    # 训练切点（与 path_sim.build 相同：前 75% 时点）
    dates = list(d.dates)
    cut_i = None
    try:
        ud = sorted(set(dates))
        cut = ud[int(round(len(ud) * 0.75))]
        cut_i = dates.index(cut)
    except Exception:
        pass

    return {
        "period": td.period, "code": code,
        "as_of": str(d.dates[i]), "as_of_index": int(i),
        "price": round(p0, 2), "H": int(pred["H"]), "back": int(back),
        "in_train": bool(cut_i is not None and i < cut_i),   # True = 该点早于训练切点（更干净的样本外）
        "cut_date": str(d.dates[cut_i]) if cut_i is not None else None,
        "pred": med, "actual": act,
        "metrics": {
            "end_err_pct": round(end_err, 2),
            "path_mae_pt": round(mae_pt, 2),
            "pred_ret_pct": round(pred_ret * 100, 2),
            "actual_ret_pct": round(act_ret * 100, 2),
            "dir_ok": dir_ok,
            "mdd_pred_pct": round(_mdd(pv) * 100, 2),
            "mdd_actual_pct": round(_mdd(av) * 100, 2),
        },
        "note": ("回放只把特征截到那一天；模型权重训练于 %s，因此晚于该日期的回放属于"
                 "「参数见过这段行情」，误差会偏乐观" % (str(d.dates[cut_i]) if cut_i is not None else "未知")),
    }


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--code", default="sz300979")
    ap.add_argument("--back", type=int, default=13)
    ap.add_argument("--H", type=int, default=26)
    a = ap.parse_args()
    from trend.data import TrendData
    td = TrendData(a.period)
    r = replay(td, a.code, a.back, a.H)
    if "error" in r:
        print("失败：", r["error"])
    else:
        m = r["metrics"]
        print(f"{r['code']} 回放 {r['as_of']}（{r['back']} 期前，价 {r['price']}）→ 看未来 {r['H']} 期")
        print(f"  终点误差 {m['end_err_pct']}%　路径 MAE {m['path_mae_pt']}pt"
              f"　方向{'对' if m['dir_ok'] else '错'}（预测 {m['pred_ret_pct']}% / 实际 {m['actual_ret_pct']}%）")
        print(f"  最大回撤 预测 {m['mdd_pred_pct']}% / 实际 {m['mdd_actual_pct']}%")
        print("  ", r["note"])
