# -*- coding: utf-8 -*-
"""V5.2：给每个档位求一个**整档缩放系数**，把三折合并覆盖率标到 80%（换 σ 之后必须重算）。

为什么用三折合并而不是"折1+2 拟合、折3 留出"：覆盖率有**折间漂移**
（例如 w26 三折分别是 87.3% / 82.2% / 79.7%），单参数无论如何都只能拟合一部分，
硬拿折 1+2 去拟会得到一个把折 3 压到 74.7% 的系数（已实测，见提交记录）。
所以这里只在**三折合并**上解一个参数，并**同时报告每折残差**——漂移是数据属性，
写进文档而不是靠调参掩盖。

判据（预注册）：解出来的系数要么让合并覆盖落在 80%±1.5pt，要么判"未通过"、不写入。

用法：
    python scripts/solve_gear_scale_v52.py                # 13 个档位
    python scripts/solve_gear_scale_v52.py --gears w26,m12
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

from coverage_tool import Gear, scan, write_scale  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402

ALL = [("d", 5), ("d", 20), ("d", 60), ("d", 120),
       ("w", 4), ("w", 13), ("w", 26), ("w", 52),
       ("m", 1), ("m", 3), ("m", 6), ("m", 12), ("m", 24)]
NOMINAL = 80.0
TOL = 1.5


def solve_one(g, lo=0.75, hi=1.70, rounds=16):
    folds = list(range(len(g.folds)))
    best = None
    for _ in range(rounds):
        mid = 0.5 * (lo + hi)
        r = scan(g, folds, dims=(), extra=np.array([mid]), dim_for_extra=None)
        cov = r["cov_all"]
        best = (mid, cov)
        if abs(cov - NOMINAL) <= 0.15:
            break
        if cov < NOMINAL:
            lo = mid
        else:
            hi = mid
    s, cov = best
    per = []
    for fo in folds:
        rr = scan(g, [fo], dims=(), extra=np.array([s]), dim_for_extra=None)
        if rr["n"] >= 500:
            per.append(rr["cov_all"])
    return s, cov, per


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gears", default="")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    gears = ALL
    if a.gears:
        gears = []
        for tok in a.gears.split(","):
            tok = tok.strip()
            if tok:
                gears.append((tok[0], int(tok[1:])))
    pg = Progress(total=len(gears), label="进度")
    t0 = time.time()
    print("整档缩放求解（目标 %.0f%%，容差 ±%.1fpt，三折合并）" % (NOMINAL, TOL), flush=True)
    rows = []
    for p, h in gears:
        g = Gear(p, h)
        s, cov, per = solve_one(g)
        ok = abs(cov - NOMINAL) <= TOL
        rows.append(dict(period=p, H=h, scale=s, cov=cov, per_fold=per, ok=bool(ok)))
        print("  %s %-3d s=%.4f → 合并 %.1f%%  每折 %s  %s"
              % (p, h, s, cov, "/".join("%.1f" % x for x in per),
                 "✔" if ok else "✗"), flush=True)
        if ok and not a.dry_run:
            write_scale(p, h, "gear", round(float(s), 4))
        pg.tick(extra="（%s H=%d）" % (p, h))
    pg.finish("求完")
    fp = os.path.join(ROOT, "data", "trend", "gear_scale_v52.json")
    json.dump(rows, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("\n写入 %s（用时 %s）" % (fp, fmt_sec(time.time() - t0)))


if __name__ == "__main__":
    main()
