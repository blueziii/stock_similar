# -*- coding: utf-8 -*-
"""V2.11 P4：公告事件特征逐类验证（不能整体一把梭）。

现有 15 个事件特征来自：业绩预告 / 股东减持 / 增持 / 回购 / 解禁 / 合同 / 诉讼问询，
另有 8 个汇总类（近 90 天净额、条数、正负、最近一次方向与强度、距今天数）。

做法：base = 42 特征（含全部事件特征以外的部分？——不，base 用全部非事件 27 个特征），
逐个类别加到 base 上，看该类别**单独的**增量：

    臂 = base(27 非事件特征) + 类别特征

口径：时间顺序三折、标签成熟、周线 26 期，看两个节点（13/26）的截面 RankIC。
只有三折同为正、且均值有意义的类别，才值得保留/继续扩展。

用法：python -m trend.events_eval --period w --H 26 --folds 3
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
from trend.path_neutral import xsec_mean  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")

CATS = {
    "汇总(净额/条数/正负/最近)": ["ev_net90", "ev_cnt90", "ev_pos90", "ev_neg90",
                          "ev_net180", "ev_last_sign", "ev_last_str", "ev_days"],
    "业绩预告": ["ev_fc90"],
    "股东减持": ["ev_reduce90"],
    "股东增持": ["ev_add90"],
    "回购": ["ev_buyback90"],
    "限售解禁": ["ev_unlock90"],
    "重大合同": ["ev_contract90"],
    "诉讼/问询": ["ev_legal90"],
}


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
    return float(np.mean(ics)) if len(ics) >= 3 else np.nan


def run(period="w", H=26, folds=3, seed=0, n_jobs=4, rounds=80, nodes=(13, 26), save=True):
    t0 = time.time()
    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, H, {"d": 10, "w": 3, "m": 1}.get(period, 3),
                            min(80, max(40, H)))
    X, didx, jidx = P["X"], P["didx"], P["jidx"]
    idx_of = {n: i for i, n in enumerate(FEATURE_ORDER)}
    ev_cols = {n for n in FEATURE_ORDER if n.startswith("ev_")}
    base_cols = [idx_of[n] for n in FEATURE_ORDER if n not in ev_cols]
    ud = sorted(set(int(x) for x in didx.tolist()))
    n = len(ud)
    test_size = max(2, int(round(n / (folds + 1))))

    import xgboost as xgb
    params = dict(objective="reg:quantileerror", quantile_alpha=0.5, tree_method="hist",
                  max_bin=64, eta=0.15, max_depth=5, subsample=0.9,
                  colsample_bytree=0.8, nthread=n_jobs, seed=seed, device="cpu")

    Y = {}
    for k in nodes:
        y = np.full(len(didx), np.nan)
        ok = didx + k < d.T
        y[ok] = d.Lg[didx[ok] + k, jidx[ok]] - d.Lg[didx[ok], jidx[ok]]
        Y[k] = y - xsec_mean(y, didx)

    res = {"period": period, "H": H, "nodes": list(nodes),
           "base_cols": len(base_cols), "cats": {k: v for k, v in CATS.items()}, "folds": []}
    print(f"[events_eval] {period} H={H}：base {len(base_cols)} 特征，"
          f"{len(CATS)} 个事件类别，节点 {nodes}", flush=True)

    for f in range(folds):
        te_start = n - (folds - f) * test_size
        te_end = te_start + test_size
        if te_start < 5:
            continue
        te_dates = ud[te_start:te_end]
        te_m = np.isin(didx, te_dates)
        te_i = int(didx[te_m].min())
        tr = didx + H <= te_i
        row = {"fold": f + 1, "test_dates": [str(d.dates[te_dates[0]]), str(d.dates[te_dates[-1]])],
               "ics": {}}
        arms = {"base": base_cols}
        for name, names in CATS.items():
            arms[name] = base_cols + [idx_of[x] for x in names if x in idx_of]
        for arm, cols in arms.items():
            vals = []
            for k in nodes:
                y = Y[k]
                s = tr & np.isfinite(y)
                if s.sum() < 20000:
                    vals.append(np.nan)
                    continue
                XX = X[:, cols]
                dm = xgb.QuantileDMatrix(XX[s], label=y[s], max_bin=params["max_bin"])
                bst = xgb.train(params, dm, num_boost_round=rounds)
                p = np.asarray(bst.predict(xgb.DMatrix(XX[te_m])), dtype=np.float32)
                vals.append(xsec_ic(p, y[te_m], didx[te_m]))
            row["ics"][arm] = [None if not np.isfinite(v) else round(float(v), 4) for v in vals]
        res["folds"].append(row)
        print(f"\n折 {f+1}（{row['test_dates'][0]} ~ {row['test_dates'][1]}）", flush=True)
        for arm, v in row["ics"].items():
            d13 = None if (v[0] is None or row["ics"]["base"][0] is None) else v[0] - row["ics"]["base"][0]
            d26 = None if (v[1] is None or row["ics"]["base"][1] is None) else v[1] - row["ics"]["base"][1]
            print(f"  {arm:<22} IC(13) {v[0]}  Δ{d13 if d13 is None else round(d13, 4):>8}"
                  f"   IC(26) {v[1]}  Δ{d26 if d26 is None else round(d26, 4):>8}", flush=True)

    # 汇总每个类别相对 base 的 ΔIC
    summ = {}
    for name in CATS:
        ds = []
        for fd in res["folds"]:
            b = fd["ics"].get("base") or []
            a = fd["ics"].get(name) or []
            if len(b) == len(a) and all(x is not None for x in a + b):
                ds.append(float(np.mean([ai - bi for ai, bi in zip(a, b)])))
        if ds:
            summ[name] = dict(d_ic=[round(x, 4) for x in ds],
                              mean=round(float(np.mean(ds)), 4),
                              all_positive=bool(all(x > 0 for x in ds)))
    res["summary"] = summ
    print("\n=== 各类别相对 base 的增量（三折均值） ===", flush=True)
    for k, v in sorted(summ.items(), key=lambda x: -x[1]["mean"]):
        print(f"  {k:<22} ΔIC {v['mean']:+.4f}　逐折 {v['d_ic']}　"
              f"{'三折全正' if v['all_positive'] else '并非全正'}", flush=True)
    if save:
        fp = os.path.join(OUT, f"events_eval_{period}_H{H}.json")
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
