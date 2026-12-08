# -*- coding: utf-8 -*-
"""支撑/压力特征到底有没有增量？——和 struct_eval 完全同一套口径。

折内训练，同一批测试样本，比较：
  base       : 现有 42 维特征
  sr         : 42 + 12 维压力支撑特征（trend/sr_feats.py）
  struct+sr  : 42 + 20 维结构特征 + 12 维压力支撑（可选，看是否叠加）

指标：终点 RankIC（含 t 值）、转折 Precision/Recall/PR-AUC、全路径 MAE。
结果写 data/trend/sr_eval_{period}_H{H}.json。CPU 训练。

用法：
    python -m trend.sr_eval --period w --H 26 --folds 3 --arms base,sr
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from trend.data import TrendData  # noqa: E402
from trend.path_model import dense_nodes  # noqa: E402
from trend.path_neutral import xsec_mean  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402
from trend.sr_feats import sr_feats, SR_NAMES  # noqa: E402
from trend.struct_eval import turn_metrics, xsec_ic  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")


def build_sr_matrix(td, didx, jidx, uni):
    d = td.d
    S = np.full((len(didx), len(SR_NAMES)), np.nan, dtype=np.float32)
    for i in uni:
        m = didx == i
        S[m] = sr_feats(d, int(i))[jidx[m]]
    return S


def run(period="w", H=26, folds=3, seed=0, n_jobs=4, rounds=80, arms=("base", "sr"), save=True):
    t0 = time.time()
    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, H, {"d": 10, "w": 3, "m": 1}.get(period, 3),
                            min(80, max(40, H)))
    X, didx, jidx, dates = P["X"], P["didx"], P["jidx"], P["dates"]
    nodes = [k for k in dense_nodes(H) if 1 <= k <= H]
    Y = {}
    for k in nodes:
        y = np.full(len(didx), np.nan)
        ok = didx + k < d.T
        y[ok] = d.Lg[didx[ok] + k, jidx[ok]] - d.Lg[didx[ok], jidx[ok]]
        Y[k] = y - xsec_mean(y, didx)
    uni = sorted(set(didx.tolist()))
    print(f"[sr_eval] {period} H={H}：面板 {len(didx)} 行，算压力支撑特征（{len(uni)} 个日期）…",
          flush=True)
    S = build_sr_matrix(td, didx, jidx, uni)
    print(f"  SR（{S.shape[1]} 维）就绪，用时 {time.time()-t0:.0f}s", flush=True)
    mats = {"base": X, "sr": np.hstack([X, S]).astype(np.float32)}
    if any(a.startswith("struct") for a in arms):
        from trend.struct_eval import build_struct_matrix
        ST, _ = build_struct_matrix(td, didx, jidx, dates, uni)
        mats["struct"] = np.hstack([X, ST]).astype(np.float32)
        mats["struct+sr"] = np.hstack([X, ST, S]).astype(np.float32)
        print(f"  结构（{ST.shape[1]} 维）也算了，用时 {time.time()-t0:.0f}s", flush=True)

    import xgboost as xgb
    params = dict(objective="reg:quantileerror", quantile_alpha=0.5, tree_method="hist",
                  max_bin=64, eta=0.15, max_depth=5, subsample=0.9,
                  colsample_bytree=0.8, nthread=n_jobs, seed=seed, device="cpu")

    ud = uni
    n = len(ud)
    test_size = max(2, int(round(n / (folds + 1))))
    res = {"period": period, "H": H, "nodes": nodes, "features": SR_NAMES,
           "arms": list(arms), "folds": []}

    for f in range(folds):
        te_start = n - (folds - f) * test_size
        te_end = te_start + test_size
        if te_start < 5:
            continue
        te_dates = ud[te_start:te_end]
        te_m = np.isin(didx, te_dates)
        te_i = int(didx[te_m].min())
        tr = didx + H <= te_i
        row = {"fold": f + 1, "test_dates": [te_dates[0], te_dates[-1]], "arms": {}}
        preds = {a: {} for a in arms}
        for k in nodes:
            y = Y[k]
            s = tr & np.isfinite(y)
            if s.sum() < 20000:
                continue
            for arm in arms:
                XX = mats[arm]
                dm = xgb.QuantileDMatrix(XX[s], label=y[s], max_bin=params["max_bin"])
                bst = xgb.train(params, dm, num_boost_round=rounds)
                preds[arm][k] = np.asarray(bst.predict(xgb.DMatrix(XX[te_m])), dtype=np.float32)
        for arm in arms:
            if not preds[arm]:
                continue
            ks = sorted(preds[arm])
            pm = np.column_stack([preds[arm][k] for k in ks])
            am = np.column_stack([Y[k][te_m] for k in ks])
            ic, t = xsec_ic(pm[:, -1], am[:, -1], didx[te_m])
            tm = turn_metrics(pm[:, -1], am[:, -1])
            full = float(np.mean([np.nanmean(np.abs(pm[:, j] - am[:, j]))
                                  for j in range(pm.shape[1])]) * 100)
            row["arms"][arm] = dict(ic=ic, t=t, fullpath_mae=full, **tm)
        res["folds"].append(row)
        print(f"\n折 {f+1}（{te_dates[0]} ~ {te_dates[-1]}，训练行 {int((tr & np.isfinite(Y[nodes[0]])).sum())}）")
        b = row["arms"]["base"]
        print(f"  base: IC {b['ic']:.3f}（t {b['t']:.2f}）MAE {b['fullpath_mae']:.2f} "
              f"Prec {b['prec']:.1f}% PR-AUC {b['pr_auc']:.1f}%（基准 {b['base']:.1f}%）")
        for arm in arms:
            if arm == "base" or arm not in row["arms"]:
                continue
            a = row["arms"][arm]
            print(f"  {arm:9s}: IC {a['ic']:.3f}（t {a['t']:.2f}）MAE {a['fullpath_mae']:.2f} "
                  f"Prec {a['prec']:.1f}% PR-AUC {a['pr_auc']:.1f}%"
                  f"　ΔIC {a['ic']-b['ic']:+.4f}　ΔMAE {a['fullpath_mae']-b['fullpath_mae']:+.3f}pt")

    if res["folds"]:
        summ = {}
        for arm in arms:
            if arm == "base":
                continue
            dics, dmae, dpr = [], [], []
            for fd in res["folds"]:
                if arm not in fd["arms"]:
                    continue
                dics.append(fd["arms"][arm]["ic"] - fd["arms"]["base"]["ic"])
                dmae.append(fd["arms"][arm]["fullpath_mae"] - fd["arms"]["base"]["fullpath_mae"])
                dpr.append(fd["arms"][arm]["pr_auc"] - fd["arms"]["base"]["pr_auc"])
            if dics:
                summ[arm] = dict(d_ic=dics, d_ic_mean=float(np.mean(dics)),
                                 ic_all_positive=bool(all(x > 0 for x in dics)),
                                 d_mae=dmae, d_mae_mean=float(np.mean(dmae)),
                                 mae_all_better=bool(all(x < 0 for x in dmae)),
                                 d_pr_auc=dpr, d_pr_auc_mean=float(np.mean(dpr)))
        res["summary"] = summ
        print("\n=== 汇总（相对 base）===")
        for arm, s2 in summ.items():
            print(f"{arm:9s}: ΔIC " + "/".join(f"{x:+.4f}" for x in s2["d_ic"])
                  + f"（均值 {s2['d_ic_mean']:+.4f}，{'全正' if s2['ic_all_positive'] else '并非全正'}）"
                  + "　ΔMAE " + "/".join(f"{x:+.3f}" for x in s2["d_mae"])
                  + f"（均值 {s2['d_mae_mean']:+.3f}pt，{'全改善' if s2['mae_all_better'] else '并非全改善'}）")
    if save:
        fp = os.path.join(OUT, f"sr_eval_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--arms", default="base,sr")
    a = ap.parse_args()
    run(a.period, a.H, a.folds, arms=tuple(x.strip() for x in a.arms.split(",") if x.strip()))
