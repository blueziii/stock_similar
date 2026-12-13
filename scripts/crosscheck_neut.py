# -*- coding: utf-8 -*-
"""P0-6：用**两套独立实现**复核三个折的中性化结果（数值必须逐折一致）。

两套实现：
  A. `scripts/eval_xs_path_v42._neutral_signal`（实验主用；2026-12-13 修过 bug）
  B. `scripts/probe_neut_v42._neut_pr`（V4.2-P3 时的独立写法）

对每种中性化口径（ind / sz / ind_sz）在三折上各算一次 ΔMAE（k=H 口径），
两套结果若差 > 1e-6pp 就报错退出——这条是"独立实现复核"的硬闸门。

用法：
    python scripts/crosscheck_neut.py
    python scripts/crosscheck_neut.py --period d --H 20
"""
import argparse
import json
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "web")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import warnings  # noqa: E402
warnings.filterwarnings("ignore")

from trend.data import TrendData  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402
from trend.dir_research import build_labels, rank_transform  # noqa: E402
from trend.validate import fit_predict  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from eval_xs_path_v42 import (_ranks_by_date, _deciles, _fit_map, _apply_map,  # noqa: E402
                              _load_size, _load_industry, _mkt_index, _excess_labels,
                              _neutral_signal)
import probe_neut_v42 as pn  # noqa: E402

TOL = 1e-6


def delta_mae(d_cal, d_te, lab_cal, lab_te, didx_te, ok):
    mu = _fit_map(d_cal, lab_cal)
    pred = _apply_map(d_te, mu)
    diff = np.abs(pred - lab_te) - np.abs(lab_te)
    return float(np.mean(diff[ok]) * 100)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    a = ap.parse_args()
    period, H = a.period, a.H
    stride = 3 if period != "d" else 10
    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    X, didx, jidx = P["X"], np.asarray(P["didx"]), np.asarray(P["jidx"])
    Xr = rank_transform(X, didx)
    y_cls = build_labels(td, didx, jidx, H)["L_q2"]
    Lg = np.asarray(d.Lg, dtype=np.float64)
    lab = _excess_labels(Lg, _mkt_index(Lg), didx, jidx, [H])[H]
    size = _load_size(td, didx, jidx)
    ind = _load_industry(td)
    ind_row = ind[jidx]
    sz_row = size[didx, jidx]
    valid = (y_cls >= 0) & np.isfinite(lab)

    rows = []
    print("=== 独立实现复核对账（%s H=%d）===" % (period, H), flush=True)
    print("  %-4s %-6s %10s %10s %10s" % ("折", "口径", "A: _neutral_signal", "B: _neut_pr", "差"),
          flush=True)
    ok_all = True
    for fd in _folds(td, H, folds=3, stride=stride, min_hist=max(80, 2 * H)):
        tr = (didx + H <= fd["cal_start"]) & valid
        cal = (didx >= fd["cal_start"]) & (didx < fd["start"]) & valid
        te = (didx >= fd["start"]) & (didx < fd["end"]) & valid
        if tr.sum() < 12000 or cal.sum() < 3000 or te.sum() < 2000:
            continue
        _, p_cal = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[cal], seed=0)
        _, p_te = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[te], seed=0)
        col = lambda p: (np.asarray(p, float)[:, 1] if np.asarray(p).ndim == 2
                         and np.asarray(p).shape[1] > 1 else np.ravel(np.asarray(p, float)))
        pr_cal = _ranks_by_date(col(p_cal), didx[cal])
        pr_te = _ranks_by_date(col(p_te), didx[te])
        lab_te = lab[te]
        ok = np.isfinite(lab_te)
        for mode in ("ind", "sz", "ind_sz"):
            a_cal = _neutral_signal(pr_cal.copy(), didx[cal], ind_row[cal], sz_row[cal], mode)
            a_te = _neutral_signal(pr_te.copy(), didx[te], ind_row[te], sz_row[te], mode)
            b_cal = pn._neut_pr(pr_cal.copy(), didx[cal], ind_row[cal], sz_row[cal], mode)
            b_te = pn._neut_pr(pr_te.copy(), didx[te], ind_row[te], sz_row[te], mode)
            da = delta_mae(_deciles(a_cal), _deciles(a_te), lab[cal], lab_te, didx[te], ok)
            db = delta_mae(_deciles(b_cal), _deciles(b_te), lab[cal], lab_te, didx[te], ok)
            diff = abs(da - db)
            flag = "" if diff <= TOL else "  ← 不一致"
            ok_all = ok_all and diff <= TOL
            print("  %-4d %-6s %+10.4f %+10.4f %10.2e%s"
                  % (fd["idx"], mode, da, db, diff, flag), flush=True)
            rows.append(dict(fold=int(fd["idx"]), mode=mode, a=da, b=db, diff=diff))
    fp = os.path.join(ROOT, "data", "trend", "crosscheck_neut_%s_%d.json" % (period, H))
    json.dump(dict(period=period, H=H, tol=TOL, ok=bool(ok_all), rows=rows),
              open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n%s（写入 %s）" % ("✔ 两套实现在所有折、所有口径上逐位一致" if ok_all
                               else "✗ 存在不一致，必须查清", fp), flush=True)
    return 0 if ok_all else 1


if __name__ == "__main__":
    sys.exit(main())
