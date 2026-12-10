# -*- coding: utf-8 -*-
"""市场腿 v3：把**市场级杠杆/资金面**接进来（用户复核 D 的下一步，V3.33 探针）。

为什么是这个
------------
V3.30 把 9 个市场级方案 × 5 档位全测了一遍，短中档位 36 个变体全败，唯一活下来的是
周线 H=52。当时的结论是："水平项（无条件漂移）本身就不成立，切状态切不出增量"，
并列出**唯一还没测过、理论上最站得住**的方向：市场级杠杆资金。

现在把它接进来。数据（`data/market_funds.json`，见 `docs/data-sources.md`）：

    RZYE    融资余额（2010-03-31 → 今日，日度，4055 行）
    RZYEZB  融资余额占流通市值比（%）—— 杠杆水位
    RZMRE   融资买入额｜RZCHE 融资偿还额｜LTSZ 流通市值

**关键设计**：资金面的 2010~2019 段不参与训练目标，只用来给"杠杆水位分位"打基准
（expanding percentile，最少 250 个交易日起算）。这样长历史是"基线更长"而不是
"把 2010 年的行情混进训练集"——后者已被实测否决（`build_cache_v2.py`：周线 26 档
MAE 18.0 → 22.8pt）。

北向资金：抓到了 2014-11~**2024-08** 就断了（交易所停止逐日披露净买入），覆盖不到
本次的样本外区间（2025 年），因此**只能作为训练期特征、无法用于样本外验收** → 不放进主表，
只在报告里记一笔。

判定口径与 V3.30 完全一致：每一折 MAE 都要优于零漂移 + 块 bootstrap CI 上界 < 0，
再对同一配置内的方案做 Holm 校正；只有校正后仍显著才算通过。

用法：
    python -m prediction_v2.experiments.market_leg_funds --period w --H 13
    python -m prediction_v2.experiments.market_leg_funds --sweep
"""
import os
import sys
import json
import math
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)

from trend.data import TrendData  # noqa: E402
from prediction_v2.experiments.market_leg_v2 import (  # noqa: E402
    build_table, _pred_state_med, _pred_lin)
from prediction_v2.experiments.path_regression_benchmark import _paired_boot  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend", "market_state")
FUND_FP = os.path.join(ROOT, "data", "market_funds.json")

VARIANTS = ["state_rz", "state_rzvol", "state_rzturn", "rz_chg_lin+", "rz_chg_lin-",
            "rz_pct_lin+", "rz_pct_lin-", "rz_net_lin+", "state_rz_mom_lag", "uncond_med"]


def load_funds():
    if not os.path.exists(FUND_FP):
        raise RuntimeError("缺少 %s，先跑 python scripts/fetch_market_funds.py" % FUND_FP)
    b = json.load(open(FUND_FP, encoding="utf-8"))
    m = b["margin"]
    dates = np.array(m["dates"])
    arr = {}
    for k in ("rzye", "rzmre", "rzche", "ltsz", "rzyezb"):
        arr[k] = np.array([np.nan if v is None else float(v) for v in m[k]], dtype=float)
    return dates, arr


def _expanding_pct(series, upto, min_n=250):
    """当前值在过去所有值里的分位（0~1）。只用 <= upto 的历史，因果。"""
    v = series[:upto + 1]
    v = v[np.isfinite(v)]
    if v.size < min_n:
        return np.nan
    x = series[upto]
    if not np.isfinite(x):
        return np.nan
    return float(np.mean(v <= x))


def augment(td, H, stride):
    """在 V3.30 的日期级表上，按 as_of 日期并入资金面特征。"""
    rows = build_table(td, H, stride)
    if not rows:
        return rows
    dates, arr = load_funds()
    d = td.d
    bar_dates = np.array([r["date"] for r in rows])
    # 每个 bar 对齐到"<= 该 bar 日期"的最后一个资金面交易日
    pos = np.searchsorted(dates, bar_dates, side="right") - 1
    rz_pct_series = arr["rzyezb"]
    for n, r in enumerate(rows):
        k = int(pos[n])
        if k < 0:
            r.update(rz_pct=np.nan, rz_chg20=np.nan, rz_turn=np.nan,
                     rz_turn_z=np.nan, rz_net=np.nan)
            continue
        r["rz_pct"] = _expanding_pct(rz_pct_series, k)
        # 杠杆存量变化：最近 20 个**交易日**的融资余额对数变化（与 bar 周期无关，统一口径）
        if k >= 20:
            a, b = arr["rzye"][k - 20], arr["rzye"][k]
            r["rz_chg20"] = float(np.log(b / a)) if (a > 0 and b > 0) else np.nan
        else:
            r["rz_chg20"] = np.nan
        # 融资换手：买入额 / 余额，再取近 250 个交易日的 z
        e, m_ = arr["rzmre"][k], arr["rzye"][k]
        r["rz_turn"] = float(e / m_) if (m_ > 0 and np.isfinite(e)) else np.nan
        win = arr["rzmre"][max(0, k - 249):k + 1] / np.maximum(arr["rzye"][max(0, k - 249):k + 1], 1)
        win = win[np.isfinite(win)]
        if win.size >= 60 and np.std(win) > 1e-12 and np.isfinite(r["rz_turn"]):
            r["rz_turn_z"] = float((r["rz_turn"] - win.mean()) / win.std())
        else:
            r["rz_turn_z"] = np.nan
        # 净买入强度：（融资买入 − 偿还）/ 流通市值
        net = arr["rzmre"][k] - arr["rzche"][k]
        lts = arr["ltsz"][k]
        r["rz_net"] = float(net / lts) if (lts > 0 and np.isfinite(net)) else np.nan
    # 滞后一版（保守 PIT：把资金面当成 T-1 才拿到）——用于对照"当天到底拿不拿得到"
    for key in ("rz_pct", "rz_chg20", "rz_turn_z", "rz_net"):
        prev = [rows[0][key]]
        for n in range(1, len(rows)):
            prev.append(rows[n - 1][key])
        for n, r in enumerate(rows):
            r[key + "_lag"] = prev[n]
    return rows


def run(period="w", H=13, folds=3, stride=None, save=True, quiet=False):
    td = TrendData(period)
    stride = stride or {"d": 5, "w": 1, "m": 1}.get(period, 1)
    rows = augment(td, H, stride)
    n = len(rows)
    if not quiet:
        cov = sum(1 for r in rows if np.isfinite(r.get("rz_pct", np.nan)))
        print(f"[资金面市场腿] {period} H={H}　日期级样本 {n}（stride={stride}）"
              f"　资金面可用 {cov}", flush=True)
    if n < 60:
        return None
    cuts = np.array_split(np.arange(n), folds + 1)
    per_var = {v: [] for v in VARIANTS}
    for b in range(1, folds + 1):
        te = list(cuts[b])
        te_start = rows[te[0]]["i"]
        tr = [k for k in range(n) if rows[k]["i"] + H <= te_start]
        if len(tr) < 30 or len(te) < 8:
            continue
        # 只用资金面有值的样本（缺值的样本对所有方案同样是缺值，不构成优势）
        tr_u = [k for k in tr if np.isfinite(rows[k].get("rz_pct", np.nan))]
        fwd_te = np.array([rows[k]["fwd"] for k in te])
        err_z = np.abs(fwd_te) * 100
        didx = np.array([rows[k]["i"] for k in te])
        blk = max(3, int(np.ceil(H / stride)) + 1)
        base = float(np.median([rows[k]["fwd"] for k in tr]))
        preds = {
            "state_rz": _pred_state_med(rows, tr_u, te, ["rz_pct", "mom20"], [3, 3]),
            "state_rzvol": _pred_state_med(rows, tr_u, te, ["rz_pct", "vol60"], [3, 2]),
            "state_rzturn": _pred_state_med(rows, tr_u, te, ["rz_turn_z", "mom20"], [3, 3]),
            "state_rz_mom_lag": _pred_state_med(rows, tr_u, te, ["rz_pct_lag", "mom20"], [3, 3]),
            "rz_chg_lin+": _pred_lin(rows, tr_u, te, "rz_chg20", +1.0),
            "rz_chg_lin-": _pred_lin(rows, tr_u, te, "rz_chg20", -1.0),
            "rz_pct_lin+": _pred_lin(rows, tr_u, te, "rz_pct", +1.0),
            "rz_pct_lin-": _pred_lin(rows, tr_u, te, "rz_pct", -1.0),
            "rz_net_lin+": _pred_lin(rows, tr_u, te, "rz_net", +1.0),
            "uncond_med": np.full(len(te), base),
        }
        for v in VARIANTS:
            p = preds[v]
            err = np.abs(p - fwd_te) * 100
            mn, lo, hi = _paired_boot(didx, err - err_z, block_dates=blk)
            per_var[v].append(dict(fold=b, diff=round(mn, 2), lo=round(lo, 2), hi=round(hi, 2),
                                   mae=round(float(np.mean(err)), 2),
                                   mae_zero=round(float(np.mean(err_z)), 2)))
    res_rows, pvals = [], []
    for v in VARIANTS:
        rs = per_var[v]
        if not rs:
            continue
        all_better = all(r["hi"] < 0 for r in rs)
        p = 1.0
        for r in rs:
            sd = max(1e-6, (r["hi"] - r["lo"]) / 3.92)
            z = r["diff"] / sd
            p = min(p, 0.5 * math.erfc(-z / math.sqrt(2)))
        res_rows.append(dict(variant=v, n_folds=len(rs),
                             mae=round(float(np.mean([r["mae"] for r in rs])), 2),
                             mae_zero=round(float(np.mean([r["mae_zero"] for r in rs])), 2),
                             diff=round(float(np.mean([r["diff"] for r in rs])), 2),
                             all_folds_better=bool(all_better), p=round(p, 4),
                             folds=rs))
        pvals.append(p)
    if not res_rows:
        return None
    order = np.argsort(pvals)
    holm = np.empty(len(pvals))
    run_max = 0.0
    for rank, j in enumerate(order):
        v = min(1.0, (len(pvals) - rank) * pvals[j])
        run_max = max(run_max, v)
        holm[j] = run_max
    for r, h in zip(res_rows, holm):
        r["holm"] = round(float(h), 4)
        r["passed"] = bool(r["all_folds_better"] and h < 0.05)
    if not quiet:
        print(f"  {'方案':<19}{'MAE':>8}{'零漂移':>9}{'差':>8}{'每折更好':>10}{'Holm':>9}{'判定':>7}")
        for r in res_rows:
            print(f"  {r['variant']:<19}{r['mae']:>8.2f}{r['mae_zero']:>9.2f}{r['diff']:>+8.2f}"
                  f"{str(r['all_folds_better']):>10}{r['holm']:>9.3f}"
                  f"{'  通过' if r['passed'] else '  未过'}")
    passed = [r["variant"] for r in res_rows if r["passed"]]
    if not quiet:
        print("  通过：%s" % (passed if passed else "无"), flush=True)
    res = dict(period=period, H=H, folds=folds, stride=stride, n_dates=n,
               variants=res_rows, passed_variants=passed,
               produced_at=time.strftime("%Y-%m-%d %H:%M"))
    if save:
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, "market_leg_funds_%s_H%d.json" % (period, H))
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
        for p, hs in (("w", (13, 26, 52)), ("d", (20, 60))):
            for h in hs:
                r = run(p, h, a.folds)
                if r:
                    out["%s_%d" % (p, h)] = {"passed": r["passed_variants"],
                                             "best": min(r["variants"], key=lambda x: x["mae"])}
        print(json.dumps(out, ensure_ascii=False, indent=1, default=float))
    else:
        run(a.period, a.H, a.folds)
