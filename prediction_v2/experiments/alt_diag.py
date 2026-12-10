# -*- coding: utf-8 -*-
"""诊断：事件特征里到底有没有单独可用的信号？（单变量 RankIC）

如果某个特征单独 IC 不弱、但拼进模型后变差，那是稀释/噪声问题（可以筛特征）；
如果单独 IC 都≈0，那就是"这一类信息在这个期限上没有增量"，得换数据。

用法：python -m prediction_v2.experiments.alt_diag --period w --H 52
"""
import os
import sys
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from prediction_v2.experiments.fund_lab import (  # noqa: E402
    build, prep, FUND_FIELDS, folds_by_date, spearman, load_fund)
from prediction_v2.experiments.alt_lab import build_alt, load_alt, ALT_FIELDS  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=52)
    a = ap.parse_args()
    d, rows = build(a.period, a.H, lag=1)
    Xa_raw = build_alt(d, rows, load_alt(), load_fund())
    y = np.array([r["fwd"] for r in rows])
    i = np.array([r["i"] for r in rows])
    print("[单变量 RankIC] %s H=%d，样本 %d" % (a.period, a.H, len(rows)))
    print("  %-14s %8s %8s %8s %8s  %s" % ("特征", "全样本", "折1", "折2", "折3", "覆盖率"))
    for c, name in enumerate(ALT_FIELDS):
        col = Xa_raw[:, c]
        ok = np.isfinite(col)
        if ok.sum() < 1000:
            print("  %-14s 覆盖不足 %.1f%%" % (name, ok.mean() * 100))
            continue
        # 同日截面 RankIC 的均值（去掉"同涨同跌"的市场成分）
        ics = []
        for dt in np.unique(i):
            m = (i == dt) & ok
            if m.sum() < 30:
                continue
            v = spearman(col[m], y[m])
            if np.isfinite(v):
                ics.append(v)
        ics = np.array(ics)
        folds = []
        for (lo, hi) in folds_by_date(i, 3, a.H):
            m = (i >= lo) & (i < hi) & ok
            sub = [spearman(col[(i == dt) & m], y[(i == dt) & m]) for dt in np.unique(i[m])]
            sub = np.array([v for v in sub if np.isfinite(v)])
            folds.append(float(sub.mean()) if sub.size else np.nan)
        print("  %-14s %8.4f %8.4f %8.4f %8.4f  %.1f%%" % (
            name, float(ics.mean()), folds[0], folds[1], folds[2], ok.mean() * 100))


if __name__ == "__main__":
    main()
