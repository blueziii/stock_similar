# -*- coding: utf-8 -*-
"""V2.8 P0/P3：逐节点 RankIC + 转折事件识别（带基准发生率、Precision/Recall/PR-AUC）。

为什么单独做：
  · 之前只报"最后节点"的 IC，等于用一个平均/单点代表整条路径 —— 必须逐节点报；
  · 之前只报"转折识别率"，没有基准发生率、Precision、Recall、PR-AUC —— 无法判断是否真有信息。

输出 data/trend/rankskill_{period}_H{H}.json：
  per_node: 每个节点的 RankIC（各折 + 均值/t）、方向命中、转折 Precision/Recall/PR-AUC/基准率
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

from trend.data import TrendData  # noqa: E402
from trend.path_model import dense_nodes, make_regressor  # noqa: E402
from trend.path_neutral import xsec_mean  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")


def rank(a):
    o = np.argsort(a, kind="mergesort")
    r = np.empty(len(a), dtype=float)
    r[o] = np.arange(1, len(a) + 1)
    return r


def xsec_ic(p, a, didx):
    ics = []
    for d in np.unique(didx):
        s = didx == d
        if s.sum() < 30:
            continue
        pp, aa = p[s], a[s]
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
    """转折事件：实际符号发生切换的节点。返回基准率、Precision、Recall、PR-AUC。"""
    from sklearn.metrics import average_precision_score
    ok = np.isfinite(p) & np.isfinite(a)
    p, a = p[ok], a[ok]
    if len(p) < 100:
        return {}
    act = a > 0
    pred = p > 0
    base = float(act.mean() * 100)
    prec = float(((act & pred).sum() / max(1, pred.sum())) * 100)
    rec = float(((act & pred).sum() / max(1, act.sum())) * 100)
    try:
        ap = float(average_precision_score(act.astype(int), p) * 100)
    except Exception:
        ap = np.nan
    # 真正的方向命中率：预测涨跌与实际涨跌同号（实际为 0 视为不中）
    dir_hit = float(((np.sign(p) == np.sign(a)) & (np.sign(a) != 0)).mean() * 100)
    return dict(base_rate=base, precision=prec, recall=rec, pr_auc=ap,
                pred_pos_rate=float(pred.mean() * 100), dir_hit=dir_hit)


def run(period="w", H=26, stride=3, folds=3, seed=0, n_jobs=6, save=True):
    t0 = time.time()
    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, H, stride, min(80, max(40, H)))
    X, didx, jidx, dates = P["X"], P["didx"], P["jidx"], P["dates"]
    nodes = [k for k in dense_nodes(H) if 1 <= k <= H]
    Y = {}
    for k in nodes:
        y = np.full(len(didx), np.nan)
        ok = didx + k < d.T
        y[ok] = d.Lg[didx[ok] + k, jidx[ok]] - d.Lg[didx[ok], jidx[ok]]
        Y[k] = y - xsec_mean(y, didx)
    ud = sorted(set(dates.tolist()))
    n = len(ud)
    test_size = max(2, int(round(n / (folds + 1))))
    res = {"period": period, "H": H, "nodes": nodes, "folds": []}

    for f in range(folds):
        te_start = n - (folds - f) * test_size
        te_end = te_start + test_size
        if te_start < 5:
            continue
        te_dates = ud[te_start:te_end]
        te_m = np.isin(dates, te_dates)
        te_i = int(didx[te_m].min())
        tr = didx + H <= te_i
        fold = {"fold": f + 1, "test_dates": [te_dates[0], te_dates[-1]], "nodes": {}}
        print(f"\n折 {f+1}（{te_dates[0]} ~ {te_dates[-1]}）")
        print(f"  {'节点':>4}{'RankIC':>9}{'t':>7}{'方向命中':>9}{'转折Prec':>10}"
              f"{'Recall':>8}{'PR-AUC':>9}{'基准率':>8}")
        for k in nodes:
            y = Y[k]
            s = tr & np.isfinite(y)
            if s.sum() < 20000:
                continue
            m = make_regressor(seed=seed, n_jobs=n_jobs)
            m.fit(X[s], y[s])
            p = m.predict(X[te_m])
            a = y[te_m]
            ic, t = xsec_ic(p, a, didx[te_m])
            tm = turn_metrics(p, a)
            fold["nodes"][int(k)] = dict(ic=ic, t=t, **tm)
            # 注意：这里原来打印 `100 - pred_pos_rate`（"预测为跌的比例"）却挂在"方向命中"表头下，
            # 与命中率毫无关系（连实际值都没用到）。现在打真的方向命中率，另加一列预测分布。
            print(f"  {k:>4}{ic:>9.3f}{t:>7.2f}{tm.get('dir_hit', np.nan):>8.1f}%"
                  f"{tm.get('precision', np.nan):>9.1f}%{tm.get('recall', np.nan):>7.1f}%"
                  f"{tm.get('pr_auc', np.nan):>8.1f}%{tm.get('base_rate', np.nan):>7.1f}%")
        res["folds"].append(fold)

    # 汇总：逐节点跨折均值
    summary = {}
    for k in nodes:
        def _get(fd, kk, f):
            nd = fd["nodes"]
            v = nd.get(kk, nd.get(str(kk)))
            return v.get(f) if v else None
        ics = [_get(fd, k, "ic") for fd in res["folds"] if _get(fd, k, "ic") is not None]
        ts = [_get(fd, k, "t") for fd in res["folds"] if _get(fd, k, "t") is not None]
        prs = [_get(fd, k, "precision") for fd in res["folds"] if _get(fd, k, "precision") is not None]
        ap = [_get(fd, k, "pr_auc") for fd in res["folds"] if _get(fd, k, "pr_auc") is not None]
        base = [_get(fd, k, "base_rate") for fd in res["folds"] if _get(fd, k, "base_rate") is not None]
        dhs = [_get(fd, k, "dir_hit") for fd in res["folds"] if _get(fd, k, "dir_hit") is not None]
        ics2 = [x for x in ics if np.isfinite(x)]
        if not ics2:
            continue
        summary[int(k)] = dict(ic_mean=float(np.mean(ics2)), ic_min=float(np.min(ics2)),
                               ic_max=float(np.max(ics2)), t_mean=float(np.nanmean(ts)),
                               dir_hit_mean=(float(np.nanmean(dhs)) if dhs else None),
                               precision_mean=float(np.nanmean(prs)),
                               pr_auc_mean=float(np.nanmean(ap)),
                               base_mean=float(np.nanmean(base)))
    res["summary"] = summary
    print("\n=== 逐节点 RankIC（三折） ===")
    print(f"  {'节点':>4}{'IC均值':>9}{'IC最小':>9}{'IC最大':>9}{'t均值':>8}{'Prec均值':>10}{'PR-AUC':>9}{'基准率':>8}")
    for k, v in summary.items():
        print(f"  {k:>4}{v['ic_mean']:>9.3f}{v['ic_min']:>9.3f}{v['ic_max']:>9.3f}"
              f"{v['t_mean']:>8.2f}{v['precision_mean']:>9.1f}%{v['pr_auc_mean']:>8.1f}%"
              f"{v['base_mean']:>7.1f}%")
    if save:
        fp = os.path.join(OUT, f"rankskill_{period}_H{H}.json")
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
