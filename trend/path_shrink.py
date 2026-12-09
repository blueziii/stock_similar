# -*- coding: utf-8 -*-
"""路径幅度收缩：按「节点 × 波动状态」拟合收缩系数 k，把预测幅度往 0（随机游走）收。

动机：路径模型的**截面排序**有信息（IC 0.09~0.16），但**绝对水平**不如随机游走
（MAE Skill −14%~+4%）。收缩就是承认"水平不知道"，只保留一部分偏离：
    R̂_k,shrunk = k(node, vol_state) · R̂_k,     k ∈ [0, 1.5]
k 在训练段内部切出的校准子段上按 MAE 最小化拟合，测试段只用来评分。

判据（三折时间顺序样本外 + Purge）：
  1) 收缩后平均 MAE 每折都优于原始；
  2) 最后节点上「原始 − 收缩」的改进，时间块 bootstrap 95% CI 下界 > 0。
两条都满足才把 `path_shrunk` 正式下发。

用法：
    python -m trend.path_shrink --period w --H 26 --stride 3 --folds 3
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
from trend.path_model import dense_nodes, make_regressor  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")
KGRID = np.arange(0.0, 1.51, 0.05)


def _mae(p, a):
    ok = np.isfinite(p) & np.isfinite(a)
    return float(np.mean(np.abs(p[ok] - a[ok])) * 100) if ok.sum() >= 50 else np.nan


def _fit_k(p, a, min_n=2000):
    """在给定样本上选使 MAE 最小的 k；样本不足返回 None。"""
    ok = np.isfinite(p) & np.isfinite(a)
    if ok.sum() < min_n:
        return None
    p, a = p[ok], a[ok]
    best, bd = 1.0, np.inf
    for k in KGRID:
        e = float(np.mean(np.abs(k * p - a)))
        if e < bd:
            best, bd = float(k), e
    return best


def boot_gain(p_raw, p_shr, a, didx, L=2, n_boot=200, seed=9):
    """原始 vs 收缩 的 MAE 改进（正=收缩更好）的块 bootstrap 区间。"""
    uniq = sorted(set(didx.tolist()))
    nb = len(uniq)
    if nb < 5:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        picks = []
        while len(picks) < nb:
            st = int(rng.integers(0, nb))
            picks += [uniq[(st + k) % nb] for k in range(L)]
        sel = np.isin(didx, picks[:nb])
        if sel.sum() < 200:
            continue
        with np.errstate(invalid="ignore"):
            g = _mae(p_raw[sel], a[sel]) - _mae(p_shr[sel], a[sel])
        if np.isfinite(g):
            vals.append(g)
    if not vals:
        return np.nan, np.nan, np.nan
    v = np.array(vals)
    return float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def run(period="w", H=26, stride=3, folds=3, seed=0, n_jobs=6, save=True, dense=True):
    t0 = time.time()
    td = TrendData(period)
    print(f"[shrink] {period} H={H}")
    P = td.panel(H=H, stride=stride)
    X, didx, jidx, dates = P["X"], P["didx"], P["jidx"], P["dates"]
    vol_col = FEATURE_ORDER.index("vol_state")
    nodes = list(dense_nodes(H) if dense else (H // 4, H // 2, H))
    nodes = [k for k in nodes if k <= H]
    # 目标：逐节点真实累计 log 收益
    d = td.d
    Y = {}
    for k in nodes:
        y = np.full(len(didx), np.nan)
        ok = didx + k < d.T
        y[ok] = d.Lg[didx[ok] + k, jidx[ok]] - d.Lg[didx[ok], jidx[ok]]
        Y[k] = y

    ud = sorted(set(dates.tolist()))
    n = len(ud)
    test_size = max(3, int(round(n / (folds + 1))))
    res = {"period": period, "H": H, "nodes": nodes, "folds": []}

    for f in range(folds):
        te_start = n - (folds - f) * test_size
        te_end = te_start + test_size
        if te_start < 6:
            continue
        te_dates = ud[te_start:te_end]
        te_m = np.isin(dates, te_dates)
        te_i = int(didx[te_m].min())
        tr_all = didx + H <= te_i
        thr = float(np.quantile(didx[tr_all], 0.8))
        fit_m = tr_all & (didx < thr)
        cal_m = tr_all & (didx >= thr)
        # 波动状态分档（分位点只用拟合段）
        vedges = np.quantile(X[fit_m][:, vol_col], [0.2, 0.4, 0.6, 0.8])
        g_all = np.searchsorted(vedges, X[:, vol_col], side="right")
        print(f"\n折 {f+1}: 拟合 {int(fit_m.sum())} / 校准 {int(cal_m.sum())} / 测试 {int(te_m.sum())}"
              f"（{te_dates[0]} ~ {te_dates[-1]}）", flush=True)
        rows = []
        for k in nodes:
            y = Y[k]
            s = fit_m & np.isfinite(y)
            if s.sum() < 20000:
                continue
            m = make_regressor(seed=seed, n_jobs=n_jobs)
            m.fit(X[s], y[s])
            p_cal = m.predict(X[cal_m])
            p_te = m.predict(X[te_m])
            a_cal, a_te = y[cal_m], y[te_m]
            g_cal, g_te = g_all[cal_m], g_all[te_m]
            k_node = _fit_k(p_cal, a_cal)
            if k_node is None:
                k_node = 1.0
            # 注意不能用 `or 1.0`：k=0（把预测压平）恰恰是本模块最常见的最优解，
            # `0.0 or 1.0` 会把它变成"完全不收缩"，判定与报告都反过来。
            # 单元格 k（节点 × 波动档），样本不足回退节点 k
            k_cell = {}
            for b in range(5):
                kb = _fit_k(p_cal[g_cal == b], a_cal[g_cal == b], min_n=1500)
                k_cell[b] = k_node if kb is None else kb
            p_shr = p_te * np.array([k_cell.get(int(b), k_node) for b in g_te])
            mae_raw = _mae(p_te, a_te)
            mae_node = _mae(p_te * k_node, a_te)
            mae_cell = _mae(p_shr, a_te)
            rows.append(dict(node=int(k), k_node=k_node, k_cell={int(b): v for b, v in k_cell.items()},
                             mae_raw=mae_raw, mae_node=mae_node, mae_cell=mae_cell))
            print(f"    节点{k:>3} k节点={k_node:.2f}  MAE 原始 {mae_raw:5.2f} / 节点k {mae_node:5.2f}"
                  f" / 单元格k {mae_cell:5.2f}", flush=True)
        # 最后节点的块 bootstrap（用单元格 k 的结果）
        kmax = max(r["node"] for r in rows)
        y = Y[kmax]
        s = fit_m & np.isfinite(y)
        m = make_regressor(seed=seed, n_jobs=n_jobs)
        m.fit(X[s], y[s])
        p_te = m.predict(X[te_m])
        best = [r for r in rows if r["node"] == kmax][0]
        p_shr = p_te * np.array([best["k_cell"].get(int(b), best["k_node"]) for b in g_all[te_m]])
        gm, lo, hi = boot_gain(p_te, p_shr, y[te_m], didx[te_m], L=2)
        mean_raw = float(np.nanmean([r["mae_raw"] for r in rows]))
        mean_cell = float(np.nanmean([r["mae_cell"] for r in rows]))
        print(f"    平均 MAE：原始 {mean_raw:.2f} → 单元格收缩 {mean_cell:.2f}"
              f"（改进 {(mean_raw-mean_cell)/mean_raw*100:+.1f}%）")
        print(f"    最后节点 {kmax} 改进 {gm:+.2f}pt 95%CI [{lo:+.2f}, {hi:+.2f}]")
        res["folds"].append(dict(fold=f + 1, test_dates=[te_dates[0], te_dates[-1]],
                                 rows=rows, mean_raw=mean_raw, mean_cell=mean_cell,
                                 gain_final=dict(mean=gm, lo=lo, hi=hi)))

    # ---- 判定 ----
    ok_mae = all(f["mean_cell"] < f["mean_raw"] for f in res["folds"]) if res["folds"] else False
    ok_ci = all(f["gain_final"]["lo"] > 0 for f in res["folds"]) if res["folds"] else False
    res["verdict"] = dict(enabled=bool(ok_mae and ok_ci), mae_ok=ok_mae, ci_ok=ok_ci,
                           detail=[dict(fold=f["fold"], mean_raw=f["mean_raw"],
                                        mean_cell=f["mean_cell"], gain=f["gain_final"])
                                   for f in res["folds"]])
    print("\n=== 判定 ===")
    print(f"每折平均 MAE 都改善：{'是' if ok_mae else '否'}")
    print(f"最后节点改进 CI 下界 > 0：" + ("是" if ok_ci else "否"))
    print(f"结论：{'可以下发收缩路径' if res['verdict']['enabled'] else '不下发收缩路径'}")
    if save:
        fp = os.path.join(OUT, f"path_shrink_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--folds", type=int, default=3)
    a = ap.parse_args()
    run(a.period, a.H, a.stride, a.folds)
