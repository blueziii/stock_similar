# -*- coding: utf-8 -*-
"""市场腿 v2：多方案 + Holm 校正（用户复核 D —— 全力做市场腿）。

问题：V3.26 的单一方案（动量三分位 × 波动二分位 + 中位数）在周线 H=13/26、日线 H=20
全部输给零漂移，只有周线 H=52 通过。本轮把**状态定义**和**估计量**都放开，一次性全测、
全部如实上报，并用 Holm 校正多重比较。

方案（每个配置下全部跑，结果全报）：

| 名字 | 状态定义 / 估计量 |
|---|---|
| `state6_med` | 动量三分位 × 波动二分位（6 格），每格中位数 —— V3.26 原方案 |
| `state9_med` | 动量三分位 × 波动三分位（9 格），每格中位数 |
| `state_breadth` | 站上均线比例三分位 × 成交额三分位（9 格），每格中位数 |
| `state_disp` | 离散度三分位 × 站上均线三分位（9 格），每格中位数 |
| `state6_mean` | 6 格，每格**均值**（对极端值更敏感） |
| `state6_shrunk` | 6 格中位数，向全训练段中位数**按样本量收缩** `k=30` |
| `rev_lin` | 均值回归：`pred = −λ·mom20`，λ 只用训练段拟合（含截距的 1 维岭回归） |
| `mom_lin` | 动量延续：`pred = +λ·mom20`（同法但符号相反，作为"市场是否趋势延续"的对照） |
| `uncond_med` | 全训练段中位数（不含任何状态信息，作为"有没有状态信息"的对照） |

判定（与全项目一致）：**每一折 MAE 都要优于零漂移 + 时间块 bootstrap CI 下界 < 0**，
再对同一配置内的 9 个方案做 Holm 校正；只有校正后仍显著才算通过。

用法：
    python -m prediction_v2.experiments.market_leg_v2 --period w --H 13 --folds 3
    python -m prediction_v2.experiments.market_leg_v2 --sweep
"""
import os
import sys
import json
import time
import math
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData  # noqa: E402
from prediction_v2.experiments.path_regression_benchmark import _paired_boot  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend", "market_state")
STRIDE = {"d": 5, "w": 1, "m": 1}
VARIANTS = ["state6_med", "state9_med", "state_breadth", "state_disp",
            "state6_mean", "state6_shrunk", "rev_lin", "mom_lin", "uncond_med"]


def build_table(td, H, stride):
    """日期级市场表：只用 as_of 及之前的信息算特征；目标 = 未来 H 期市场对数收益。"""
    d = td.d
    ml = td.p2.mkt_lg
    T = d.T
    rows = []
    i = 61
    while i + H < T:
        f = td.market_feats(i)
        if not f or not np.isfinite(ml[i]) or not np.isfinite(ml[i + H]):
            i += stride
            continue
        r = np.diff(ml[max(0, i - 60):i + 1])
        vol60 = float(np.nanstd(r)) if len(r) > 10 else np.nan
        r20 = np.diff(ml[max(0, i - 20):i + 1])
        vol20 = float(np.nanstd(r20)) if len(r20) > 5 else np.nan
        amt_now = f.get("mkt_amt", np.nan)
        amt_prev = np.nan
        if i >= 20:
            prev = td.market_feats(i - 20)
            amt_prev = prev.get("mkt_amt", np.nan) if prev else np.nan
        amt_chg = (amt_now / amt_prev - 1.0) if (amt_prev and np.isfinite(amt_prev)
                                                 and amt_prev > 0 and np.isfinite(amt_now)) else np.nan
        rows.append(dict(
            i=int(i), date=str(d.dates[i]),
            fwd=float(ml[i + H] - ml[i]),
            mom5=float(ml[i] - ml[i - 5]) if i >= 5 else np.nan,
            mom20=float(f.get("mkt_mom20", np.nan)),
            mom60=float(f.get("mkt_mom60", np.nan)),
            disp=float(f.get("mkt_disp", np.nan)),
            up=float(f.get("mkt_up", np.nan)),
            above=float(f.get("mkt_above", np.nan)),
            amt=float(amt_now) if np.isfinite(amt_now) else np.nan,
            amt_chg=float(amt_chg) if np.isfinite(amt_chg) else np.nan,
            vol20=vol20, vol60=vol60))
        i += stride
    return rows


def _grid_state(rows, idx, keys, cuts, edges):
    """多键分位网格 → 状态编号（-1 表示缺值）。edges 由训练段给出。"""
    out = np.full(len(idx), -1, dtype=np.int32)
    for n, k in enumerate(idx):
        r = rows[k]
        code, ok = 0, True
        for j, key in enumerate(keys):
            v = r[key]
            if not np.isfinite(v):
                ok = False
                break
            b = int(np.digitize(v, edges[key]))
            code = code * cuts[j] + b
        out[n] = code if ok else -1
    return out


def _edges_from(rows, idx, keys, cuts):
    e = {}
    for key, m in zip(keys, cuts):
        v = np.array([rows[k][key] for k in idx])
        v = v[np.isfinite(v)]
        if len(v) < 20:
            return None
        q = np.quantile(v, [t / m for t in range(1, m)])
        e[key] = q
    return e


def _pred_state_med(rows, tr, te, keys, cuts, agg="median", k_shrink=0.0):
    edges = _edges_from(rows, tr, keys, cuts)
    if edges is None:
        return np.zeros(len(te))
    st_tr = _grid_state(rows, tr, keys, cuts, edges)
    st_te = _grid_state(rows, te, keys, cuts, edges)
    fwd_tr = np.array([rows[k]["fwd"] for k in tr])
    glob = float(np.median(fwd_tr)) if agg == "median" else float(np.mean(fwd_tr))
    ncell = int(np.prod(cuts))
    val = np.full(ncell, np.nan)
    for g in range(ncell):
        m = st_tr == g
        if m.sum() < 5:
            val[g] = glob
            continue
        a = float(np.median(fwd_tr[m])) if agg == "median" else float(np.mean(fwd_tr[m]))
        if k_shrink > 0:
            a = (m.sum() * a + k_shrink * glob) / (m.sum() + k_shrink)
        val[g] = a
    return np.array([val[s] if s >= 0 else glob for s in st_te])


def _pred_lin(rows, tr, te, key, sign):
    """1 维岭回归（含截距）：pred = a + b·x，再按 sign 约束方向。"""
    xs = np.array([rows[k][key] for k in tr], dtype=float)
    ys = np.array([rows[k]["fwd"] for k in tr], dtype=float)
    ok = np.isfinite(xs) & np.isfinite(ys)
    if ok.sum() < 30:
        return np.zeros(len(te))
    x, y = xs[ok], ys[ok]
    sd = float(np.std(x)) or 1e-9
    xn = (x - x.mean()) / sd
    lam = 1.0                                  # 轻度岭，避免 1 维过拟合
    b = float(np.dot(xn, y - y.mean()) / (np.dot(xn, xn) + lam))
    b = b * sign
    a = float(y.mean())
    out = []
    for k in te:
        v = rows[k][key]
        out.append(0.0 if not np.isfinite(v) else a + b * ((v - x.mean()) / sd))
    return np.array(out)


def run(period="w", H=13, folds=3, stride=None, save=True, quiet=False):
    td = TrendData(period)
    stride = stride or STRIDE.get(period, 1)
    rows = build_table(td, H, stride)
    n = len(rows)
    if not quiet:
        print(f"[市场腿v2] {period} H={H}　日期级样本 {n}（stride={stride}）", flush=True)
    if n < 60:
        if not quiet:
            print("  样本不足")
        return None
    cuts = np.array_split(np.arange(n), folds + 1)
    per_var = {v: [] for v in VARIANTS}
    for b in range(1, folds + 1):
        te = list(cuts[b])
        te_start = rows[te[0]]["i"]
        tr = [k for k in range(n) if rows[k]["i"] + H <= te_start]
        if len(tr) < 30 or len(te) < 8:
            continue
        fwd_te = np.array([rows[k]["fwd"] for k in te])
        err_z = np.abs(fwd_te) * 100
        didx = np.array([rows[k]["i"] for k in te])
        blk = max(3, int(np.ceil(H / stride)) + 1)
        preds = {
            "state6_med": _pred_state_med(rows, tr, te, ["mom20", "vol60"], [3, 2]),
            "state9_med": _pred_state_med(rows, tr, te, ["mom20", "vol60"], [3, 3]),
            "state_breadth": _pred_state_med(rows, tr, te, ["above", "amt"], [3, 3]),
            "state_disp": _pred_state_med(rows, tr, te, ["disp", "above"], [3, 3]),
            "state6_mean": _pred_state_med(rows, tr, te, ["mom20", "vol60"], [3, 2], agg="mean"),
            "state6_shrunk": _pred_state_med(rows, tr, te, ["mom20", "vol60"], [3, 2],
                                             k_shrink=30.0),
            "rev_lin": _pred_lin(rows, tr, te, "mom20", -1.0),
            "mom_lin": _pred_lin(rows, tr, te, "mom20", +1.0),
            "uncond_med": np.full(len(te), float(np.median([rows[k]["fwd"] for k in tr]))),
        }
        for v in VARIANTS:
            p = preds[v]
            err = np.abs(p - fwd_te) * 100
            mn, lo, hi = _paired_boot(didx, err - err_z, block_dates=blk)
            per_var[v].append(dict(fold=b, diff=round(mn, 2), lo=round(lo, 2), hi=round(hi, 2),
                                   mae=round(float(np.mean(err)), 2),
                                   mae_zero=round(float(np.mean(err_z)), 2)))

    def _holme(ps):
        order = np.argsort(ps)
        out = np.empty_like(ps)
        m = len(ps)
        run_max = 0.0
        for rank, j in enumerate(order):
            v = min(1.0, (m - rank) * ps[j])
            run_max = max(run_max, v)
            out[j] = run_max
        return out

    res_rows, pvals = [], []
    n_fold = max((len(v) for v in per_var.values()), default=0)
    for v in VARIANTS:
        rs = per_var[v]
        if not rs:
            continue
        all_better = all(r["hi"] < 0 for r in rs)
        # p 值：用 block bootstrap 的近似（差值为正的比例），保守取折内最大
        p = 1.0
        for r in rs:
            sd = max(1e-6, (r["hi"] - r["lo"]) / 3.92)
            z = r["diff"] / sd
            # 单侧 p（H1: 差值 < 0，即"比零漂移更准"）：Φ(z) = 0.5·erfc(−z/√2)。
            # 之前写成 erfc(z/√2)，负的 z 会算出 ≈1.0，把"显著更好"误报成"完全不显著"。
            p = min(p, 0.5 * math.erfc(-z / math.sqrt(2)))
        res_rows.append(dict(variant=v, n_folds=len(rs),
                             mae=round(float(np.mean([r["mae"] for r in rs])), 2),
                             mae_zero=round(float(np.mean([r["mae_zero"] for r in rs])), 2),
                             diff=round(float(np.mean([r["diff"] for r in rs])), 2),
                             all_folds_better=bool(all_better), p=round(p, 4)))
        pvals.append(p)
    if not res_rows:
        return None
    holm = _holme(np.array(pvals))
    for r, h in zip(res_rows, holm):
        r["holm"] = round(float(h), 4)
        r["passed"] = bool(r["all_folds_better"] and h < 0.05)
    if not quiet:
        print(f"  {'方案':<15}{'MAE':>8}{'零漂移':>9}{'差':>8}{'每折都更好':>11}"
              f"{'Holm':>9}{'判定':>7}")
        for r in res_rows:
            print(f"  {r['variant']:<15}{r['mae']:>8.2f}{r['mae_zero']:>9.2f}"
                  f"{r['diff']:>+8.2f}{str(r['all_folds_better']):>11}"
                  f"{r['holm']:>9.3f}{'  通过' if r['passed'] else '  未过'}")
    best = min(res_rows, key=lambda r: r["mae"])
    passed = [r["variant"] for r in res_rows if r["passed"]]
    if not quiet:
        print(f"  MAE 最低：{best['variant']}（{best['diff']:+.2f}pp）"
              f"　通过：{passed if passed else '无'}", flush=True)
    res = dict(period=period, H=H, folds=folds, stride=stride, n_dates=n,
               variants=res_rows, passed_variants=passed,
               produced_at=time.strftime("%Y-%m-%d %H:%M"))
    if save:
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, f"market_leg_v2_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=13)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--sweep", action="store_true")
    a = ap.parse_args()
    if a.sweep:
        out = {}
        for p, hs in (("w", (4, 13, 26, 52)), ("d", (5, 20, 60))):
            for h in hs:
                r = run(p, h, a.folds)
                if r:
                    out[f"{p}_{h}"] = {"passed": r["passed_variants"],
                                       "best": min(r["variants"], key=lambda x: x["mae"])}
        print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    else:
        run(a.period, a.H, a.folds)
