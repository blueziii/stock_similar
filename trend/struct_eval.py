# -*- coding: utf-8 -*-
"""V2.9 P0 验收：结构特征到底有没有增量？

做法（严格时间顺序 + 标签成熟，和之前所有验收同一套口径）：
  折内训练：base = 现有 42 特征；struct = 42 + 20 个结构特征
  同一批测试样本，比较：终点 RankIC、转折 Precision/Recall/PR-AUC、全路径 MAE

刻意用 CPU 训练（不占显卡），结果写 data/trend/struct_eval_{period}_H{H}.json。

用法：
    python -m trend.struct_eval --period w --H 26 --folds 3
"""
import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from trend.data import TrendData, FEATURE_ORDER  # noqa: E402
from trend.path_model import dense_nodes  # noqa: E402
from trend.path_neutral import xsec_mean  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402
from trend.structure import struct_feats, STRUCT_NAMES, stage_of  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")


def rank(a):
    o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), dtype=float)
    r[o] = np.arange(1, len(a) + 1)
    return r


def xsec_ic(p, a, didx):
    ics = []
    for dd in np.unique(didx):
        m = didx == dd
        if m.sum() < 30:
            continue
        pp, aa = p[m], a[m]
        ok = np.isfinite(pp) & np.isfinite(aa)
        if ok.sum() < 30:
            continue
        rp, ra = rank(pp[ok]), rank(aa[ok])
        if rp.std() < 1e-12 or ra.std() < 1e-12:
            continue
        ics.append(float(np.corrcoef(rp, ra)[0, 1]))
    if len(ics) < 3:
        return np.nan, np.nan
    v = np.array(ics)
    t = float(v.mean() / (v.std(ddof=1) / np.sqrt(len(v)))) if v.std(ddof=1) > 0 else np.nan
    return float(v.mean()), t


def turn_metrics(p, a):
    from sklearn.metrics import average_precision_score
    ok = np.isfinite(p) & np.isfinite(a)
    p, a = p[ok], a[ok]
    if len(p) < 100:
        return {}
    act, pred = a > 0, p > 0
    base = float(act.mean() * 100)
    prec = float((act & pred).sum() / max(1, pred.sum()) * 100)
    rec = float((act & pred).sum() / max(1, act.sum()) * 100)
    try:
        ap = float(average_precision_score(act.astype(int), p) * 100)
    except Exception:
        ap = np.nan
    return dict(base=base, prec=prec, rec=rec, pr_auc=ap)


def build_struct_matrix(td, didx, jidx, dates, uni):
    """把结构特征对齐到面板行（只对出现过的日期算一次）。"""
    d = td.d
    cache = {}
    for i in uni:
        cache[int(i)] = struct_feats(d, int(i))          # (N, F)
    S = np.full((len(didx), len(STRUCT_NAMES)), np.nan, dtype=np.float32)
    for i in uni:
        m = didx == i
        S[m] = cache[int(i)][jidx[m]]
    return S, cache


def run(period="w", H=26, folds=3, seed=0, n_jobs=4, rounds=80, save=True):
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
    print(f"[struct_eval] {period} H={H}：面板 {len(didx)} 行，算结构特征（{len(uni)} 个日期）…", flush=True)
    S, _ = build_struct_matrix(td, didx, jidx, dates, uni)
    XS = np.hstack([X, S]).astype(np.float32)
    print(f"  结构特征就绪（{S.shape[1]} 维），用时 {time.time()-t0:.0f}s", flush=True)

    import xgboost as xgb
    params = dict(objective="reg:quantileerror", quantile_alpha=0.5, tree_method="hist",
                  max_bin=64, eta=0.15, max_depth=5, subsample=0.9,
                  colsample_bytree=0.8, nthread=n_jobs, seed=seed, device="cpu")

    ud = uni
    n = len(ud)
    test_size = max(2, int(round(n / (folds + 1))))
    res = {"period": period, "H": H, "nodes": nodes, "features": STRUCT_NAMES, "folds": []}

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
        preds = {"base": {}, "struct": {}}
        for k in nodes:
            y = Y[k]
            s = tr & np.isfinite(y)
            if s.sum() < 20000:
                continue
            for arm, XX in (("base", X), ("struct", XS)):
                dm = xgb.QuantileDMatrix(XX[s], label=y[s], max_bin=params["max_bin"])
                bst = xgb.train(params, dm, num_boost_round=rounds)
                preds[arm][k] = np.asarray(bst.predict(xgb.DMatrix(XX[te_m])), dtype=np.float32)
            row.setdefault("actual", {})[k] = None
        for arm in ("base", "struct"):
            if not preds[arm]:
                continue
            ks = sorted(preds[arm])
            pm = np.column_stack([preds[arm][k] for k in ks])
            am = np.column_stack([Y[k][te_m] for k in ks])
            ic, t = xsec_ic(pm[:, -1], am[:, -1], didx[te_m])
            tm = turn_metrics(pm[:, -1], am[:, -1])
            full = float(np.mean([np.nanmean(np.abs(pm[:, j] - am[:, j])) for j in range(pm.shape[1])]) * 100)
            row["arms"][arm] = dict(ic=ic, t=t, fullpath_mae=full, **tm)
        res["folds"].append(row)
        b, s2 = row["arms"]["base"], row["arms"]["struct"]
        print(f"\n折 {f+1}（{te_dates[0]} ~ {te_dates[-1]}）")
        print(f"  base  : IC {b['ic']:.3f}（t {b['t']:.2f}）全路径MAE {b['fullpath_mae']:.2f} "
              f"Prec {b['prec']:.1f}% PR-AUC {b['pr_auc']:.1f}%（基准 {b['base']:.1f}%）")
        print(f"  struct: IC {s2['ic']:.3f}（t {s2['t']:.2f}）全路径MAE {s2['fullpath_mae']:.2f} "
              f"Prec {s2['prec']:.1f}% PR-AUC {s2['pr_auc']:.1f}%（基准 {s2['base']:.1f}%）")
        print(f"  ΔIC {s2['ic']-b['ic']:+.3f}　ΔMAE {s2['fullpath_mae']-b['fullpath_mae']:+.2f}pt")

    if res["folds"]:
        dics = [fd["arms"]["struct"]["ic"] - fd["arms"]["base"]["ic"] for fd in res["folds"]]
        res["summary"] = dict(d_ic=dics, d_ic_mean=float(np.mean(dics)),
                              all_positive=bool(all(x > 0 for x in dics)))
        print("\n=== 汇总 ===")
        print("逐折 ΔIC：" + " / ".join(f"{x:+.3f}" for x in dics)
              + f"　均值 {np.mean(dics):+.3f}　{'三折全正' if all(x > 0 for x in dics) else '并非全正'}")
    if save:
        fp = os.path.join(OUT, f"struct_eval_{period}_H{H}.json")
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
    a = ap.parse_args()
    run(a.period, a.H, a.folds)
