# -*- coding: utf-8 -*-
"""P2 优先任务：**RNG（震荡区间上沿拓展）独立扩展研究**。

背景：V3.51 里 `rng` 是四类短期结构里唯一三档位 3/3 折都通过的一类
（"效率比 ER ≤ 训练段 20% 分位"的震荡状态 → 上沿突破幅度）。用户要求把它**单独**再查一遍：

  1. 不同**行业**的效果；
  2. 不同**波动状态**的效果；
  3. **个股之间**的稳定性（不是靠少数股票）；
  4. **上沿拓展幅度**的预测误差（对训练段中位数基线的增量）；
  5. **上沿拓展时机**（第几期创出新高）的预测误差；
  6. 明确边界：**局部结构可预测 ≠ 完整路径可预测**。

做法（与 V3.51 同口径，不新增特征）：
  · 事件 = 训练段 ER 分位 ≤ 20%（最"磨"的震荡），阈值只在训练段定；
  · 幅度标签 `amp = max_{k≤H} L[t+k] − hi_incl`（pp，可负）；
  · 时机标签 `pos = argmax_k L[t+k]`（1..H）；
  · 模型：M1 = LightGBM(结构 6 维)，M2 = LightGBM(面板 42 + 结构 6)；
  · 基线：C0 = 训练段中位数（幅度/时机），C1 = 按 ER 强度三分位的中位数；
  · 三折时间序 + 日期块 bootstrap + Holm。

用法：
    python scripts/eval_rng_v51.py                 # w H=26
    python scripts/eval_rng_v51.py --all
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "web")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import warnings  # noqa: E402
warnings.filterwarnings("ignore")

from trend.data import TrendData  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from eval_regime_path import block_bootstrap  # noqa: E402
from eval_xs_path_v42 import _holm, _load_industry  # noqa: E402
from eval_struct_v351 import build_table, _lgbm, _pred  # noqa: E402

CFG = [("w", 26, 3), ("d", 20, 10)]
THR_Q = 0.20


def run(period="w", H=26, stride=3, seed=0, verbose=True, pg=None):
    td = TrendData(period)
    tb = build_table(td, H)
    d = td.d
    n = tb["didx"].size
    hi_incl = tb["hi_incl"]
    fut = tb["fut"]
    amp = np.nanmax(fut, axis=1) - hi_incl
    pos = np.nanargmax(np.where(np.isfinite(fut), fut, -np.inf), axis=1) + 1.0
    pos[~tb["mat"]] = np.nan
    strength = -tb["eff"]                       # 越大越"磨"
    vol = tb["S"][:, 1]                          # rv5
    ind = _load_industry(td)
    ind_row = ind[tb["jidx"]] if ind is not None else np.zeros(n, dtype=np.int16)
    sig = np.abs(tb["L0"]) * 0 + 1.0             # 占位（本脚本不做波动标定）

    res = dict(period=period, H=H, stride=stride, folds=[], anchors=[])
    for fd in _folds(td, H, folds=3, stride=stride, min_hist=max(80, 2 * H)):
        tr_m = (tb["didx"] + H <= fd["cal_start"]) & tb["mat"] & np.isfinite(strength)
        te_m = (tb["mat"] & (tb["didx"] >= fd["start"]) & (tb["didx"] < fd["end"])
                & np.isfinite(strength))
        if tr_m.sum() < 8000 or te_m.sum() < 1500:
            continue
        thr = float(np.nanquantile(strength[tr_m], 1.0 - THR_Q))
        ev_tr = tr_m & (strength >= thr)
        ev_te = te_m & (strength >= thr)
        if ev_tr.sum() < 500 or ev_te.sum() < 100:
            print("  折%d 事件不足（%d/%d）" % (fd["idx"], ev_tr.sum(), ev_te.sum()), flush=True)
            continue

        f = dict(idx=int(fd["idx"]), thr=thr, n_tr=int(ev_tr.sum()), n_te=int(ev_te.sum()),
                 test=(str(d.dates[int(fd["start"])]), str(d.dates[int(fd["end"]) - 1])),
                 amp={}, pos={})
        dates_te = tb["dates"][ev_te]
        du = np.unique(dates_te)
        block = int(np.ceil(H / max(1, stride))) + 1

        for key, y_all, unit in (("amp", amp, "pp"), ("pos", pos, "期")):
            y_tr, y_te = y_all[ev_tr], y_all[ev_te]
            ok_tr, ok_te = np.isfinite(y_tr), np.isfinite(y_te)
            if ok_tr.sum() < 300 or ok_te.sum() < 100:
                continue
            st_tr, st_te = strength[ev_tr][ok_tr], strength[ev_te][ok_te]
            ytr, yte = y_tr[ok_tr], y_te[ok_te]
            dte = dates_te[ok_te]
            # 基线
            c0 = np.full(yte.size, float(np.median(ytr)))
            e1, e2 = np.quantile(st_tr, [1 / 3, 2 / 3])
            c1 = c0.copy()
            for ms, mt in ((st_tr <= e1, st_te <= e1),
                           ((st_tr > e1) & (st_tr <= e2), (st_te > e1) & (st_te <= e2)),
                           (st_tr > e2, st_te > e2)):
                if ms.sum() >= 30:
                    c1[mt] = float(np.median(ytr[ms]))
            # 模型
            S_tr, S_te = tb["S"][ev_tr][ok_tr], tb["S"][ev_te][ok_te]
            X_tr = np.column_stack([tb["X"][ev_tr][ok_tr], S_tr])
            X_te = np.column_stack([tb["X"][ev_te][ok_te], S_te])
            if unit == "pp":
                ytr_fit = np.log1p(np.maximum(ytr, -0.99))
            else:
                ytr_fit = ytr
            p1 = _pred(_lgbm(S_tr, ytr_fit, seed=seed), S_te)
            p2 = _pred(_lgbm(X_tr, ytr_fit, seed=seed), X_te)
            if unit == "pp":
                p1, p2 = np.expm1(p1), np.expm1(p2)
            scale = 100.0 if unit == "pp" else 1.0
            preds = dict(C0=c0, C1=c1, M1=p1, M2=p2)
            base_err = np.abs(c0 - yte) * scale
            stats = {}
            ps, names = [], []
            for v in ("C1", "M1", "M2"):
                diff = np.abs(preds[v] - yte) * scale - base_err
                bb = block_bootstrap(list(dte), diff, np.unique(dte), block, n_boot=600, seed=seed)
                if bb:
                    stats[v] = dict(mae=float(np.mean(np.abs(preds[v] - yte) * scale)),
                                    delta=bb["mean"], lo=bb["lo"], hi=bb["hi"], p=bb["p"])
                    ps.append(min(bb["p"], 1.0))
                    names.append(v)
            hol = dict(zip(names, _holm(np.array(ps)))) if ps else {}
            for v in stats:
                stats[v]["holm"] = float(hol.get(v, float("nan")))

            # ---- 分组拆解（用最好的模型 M2 vs C0）----
            groups = {}
            best = preds["M2"]
            diff_all = np.abs(best - yte) * scale - base_err
            for dim, vec in (("ind", ind_row[ev_te][ok_te]),
                             ("vol", np.digitize(vol[ev_te][ok_te],
                                                 np.quantile(vol[ev_tr][ok_tr], [1 / 3, 2 / 3]))),
                             ("stock", tb["jidx"][ev_te][ok_te])):
                acc = {}
                for gi in np.unique(vec):
                    m = vec == gi
                    if m.sum() < (200 if dim != "stock" else 5):
                        continue
                    acc[int(gi)] = dict(n=int(m.sum()), delta=float(np.mean(diff_all[m])))
                groups[dim] = acc
            # 个股层面：模型比基线更好的股票占比
            wins = tot = 0
            for gi, v in groups["stock"].items():
                tot += 1
                if v["delta"] < 0:
                    wins += 1

            rec = dict(n=int(yte.size), base_mae=float(np.mean(base_err)), stats=stats,
                       med_label=float(np.median(yte)), groups=groups,
                       stock_win=(wins, tot))
            f[key] = rec
            if verbose:
                print("\n  ── %s H=%d 折%d %s（%s）：事件 %d / %d"
                      % (period, H, f["idx"], ("幅度" if key == "amp" else "时机"),
                         unit, int(ev_tr.sum()), int(ev_te.sum())), flush=True)
                print("     %-4s %9s %9s %18s %7s %7s"
                      % ("方法", "MAE", "ΔvsC0", "95%CI", "p", "Holm"))
                print("     %-4s %9.2f %9s" % ("C0", rec["base_mae"], "——"), flush=True)
                for v in ("C1", "M1", "M2"):
                    s2 = stats.get(v)
                    if not s2:
                        continue
                    print("     %-4s %9.2f %+9.2f [%+8.2f,%+8.2f] %7.3f %7.3f"
                          % (v, s2["mae"], s2["delta"], s2["lo"], s2["hi"], s2["p"], s2["holm"]),
                          flush=True)
                g2 = groups
                print("     行业 %d 组：Δ<0 的占 %d；波动三分位 Δ %s；个股 Δ<0 的 %d/%d"
                      % (len(g2["ind"]), sum(1 for v in g2["ind"].values() if v["delta"] < 0),
                         "/".join("%+.2f" % v["delta"] for v in g2["vol"].values()),
                         wins, tot), flush=True)
        res["folds"].append(f)
        if pg is not None:
            pg.tick(extra="（%s H=%d 折%d）" % (period, H, f["idx"]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfgs = [(p, h, s) for p, h, s in CFG] if a.all else [(a.period, a.H,
                                                          3 if a.period != "d" else 10)]
    pg = Progress(total=len(cfgs) * 3, label="进度")
    t0 = time.time()
    out = []
    for p, h, st in cfgs:
        r = run(p, h, st, pg=pg)
        if r["folds"]:
            out.append(r)
    fp = a.out or os.path.join(ROOT, "data", "trend", "rng_v51.json")
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pg.finish("RNG 研究跑完")

    print("\n" + "=" * 100)
    print("  RNG 扩展研究收口（判据：三折都比训练段中位更好 + 块 bootstrap CI 上界<0 + Holm<0.05）")
    print("=" * 100)
    for r in out:
        for key, name in (("amp", "幅度"), ("pos", "时机")):
            for v in ("C1", "M1", "M2"):
                ds, sig = [], []
                for f in r["folds"]:
                    s2 = (f.get(key) or {}).get("stats", {}).get(v)
                    if not s2:
                        continue
                    ds.append(s2["delta"])
                    sig.append(s2["hi"] < 0)
                if not ds:
                    continue
                hol = [f[key]["stats"][v].get("holm", 1.0) for f in r["folds"] if f.get(key)
                       and v in f[key]["stats"]]
                ok = (len(ds) >= 2 and all(x < 0 for x in ds) and all(sig)
                      and max(hol) < 0.05)
                print("  %s H=%-3d %s %-3s 三折 Δ %s → 显著 %d/%d，Holm max %.3f  %s"
                      % (r["period"], r["H"], name, v,
                         " ".join("%+.2f" % x for x in ds), sum(sig), len(sig),
                         max(hol) if hol else float("nan"), "✔" if ok else ""))
    print("\n结果写入 %s（用时 %s）" % (fp, fmt_sec(time.time() - t0)))


if __name__ == "__main__":
    main()
