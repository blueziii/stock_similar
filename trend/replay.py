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


def replay(td, code, back=13, H=26):
    """返回一次回放的预测路径、真实路径与误差指标。

    因果性：`simulate(as_of=i)` 只允许用"训练标签全部早于 i 成熟"的模型
    （见 trend/path_sim.py::_models_for），残差池也按成熟度隔离。所以这里的回放
    是货真价实的"当时会画成什么样"，不是拿见过未来的模型事后描出来的。
    `model_used` 会告出这次用的是哪套权重，页面照原样显示。
    """
    from trend.path_sim import simulate
    from trend.path_eval import compare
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
        return {"error": "这一档在 %s 还没有可用的因果模型或成熟残差（重建缓存后再试）"
                         % str(d.dates[max(0, i)])}

    med = [{"step": int(q["step"]), "price": float(q["price"])} for q in pred["medoid"]]
    p0 = float(pred["p0"])

    act = []
    for q in med:
        t = i + q["step"]
        if 0 <= t < d.T and np.isfinite(d.Lg[t, j]):
            act.append({"step": q["step"], "price": round(float(np.exp(d.Lg[t, j])), 2)})
    if len(act) < 3:
        return {"error": "回放点之后没有足够的真实行情"}

    # 误差（只算重叠步）：口径统一走 trend/path_eval.py，并附带与零漂移基准的对照
    amap = {q["step"]: q["price"] for q in act}
    pairs = [(q["price"], amap[q["step"]]) for q in med if q["step"] in amap]
    pv = np.array([a for a, _ in pairs], dtype=float)
    av = np.array([b for _, b in pairs], dtype=float)
    cmp = compare(pv, av, p0=p0)
    if not cmp.get("ok"):
        return {"error": "误差计算失败：%s" % cmp.get("reason")}

    return {
        "period": td.period, "code": code,
        "as_of": str(d.dates[i]), "as_of_index": int(i),
        "price": round(p0, 2), "H": int(pred["H"]), "back": int(back),
        "model_used": pred.get("model_used"),        # 这次用的是哪套权重（当时可用的）
        "causal": True,
        "pool_matured": pred.get("pool_matured"),
        "pred": med, "actual": act,
        "metrics": {
            "end_err_pct": cmp["end_err_pct"],
            "path_mae_pt": cmp["mae_pt"],
            "pred_ret_pct": cmp["pred_ret_pct"],
            "actual_ret_pct": cmp["act_ret_pct"],
            "dir_ok": cmp["dir_ok"],
            "mdd_pred_pct": cmp["mdd_pred_pct"],
            "mdd_actual_pct": cmp["mdd_actual_pct"],
            # 与"假设不涨不跌"对照：skill > 0 才说明模型比零漂移更有用
            "zd_path_mae_pt": cmp["zd_mae_pt"],
            "zd_end_err_pct": cmp["zd_end_err_pct"],
            "mae_skill": cmp["mae_skill"],
            "end_skill": cmp["end_skill"],
        },
        "note": ("回放严格因果：模型只用 %s 之前已成熟的标签训练，残差池只用 %s 之前"
                 "走完预测窗口的样本" % (str(d.dates[i]), str(d.dates[i]))),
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
