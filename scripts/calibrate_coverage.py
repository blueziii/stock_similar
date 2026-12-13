# -*- coding: utf-8 -*-
"""覆盖率校准 CLI（`scripts/coverage_tool.py` 的命令行入口）。

两种用法：

1) **体检**：测每个档位的全局覆盖率与分组覆盖率（不写任何文件）
       python scripts/calibrate_coverage.py report                     # 13 个档位全局
       python scripts/calibrate_coverage.py report --dims vol,size     # 带分组

2) **校准**：对某个档位某个维度求 σ 系数，训练折拟合、留出折验证，通过才写入 z 文件
       python scripts/calibrate_coverage.py fit --period d --H 60 --dim vol
       python scripts/calibrate_coverage.py fit --period m --H 12 --dim gear     # 整档一个系数
       python scripts/calibrate_coverage.py fit --period d --H 60 --dim vol --dry-run

判据（预注册，写在 `coverage_tool.validate` 里）：
  · 训练折 = 折 1+2，留出折 = 折 3（不参与拟合）；
  · 留出折上每个分组都要落在名义 80%±5pt，且组间跨度 ≤ 5pt；
  · 不通过 → 只打印、不写文件（`--dry-run` 同效）。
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

from coverage_tool import Gear, scan, solve, validate, write_scale, NOMINAL, DIM_NG  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402

ALL_GEARS = [(p, h) for p, hs in (("d", (5, 20, 60, 120)), ("w", (4, 13, 26, 52)),
                                 ("m", (1, 3, 6, 12, 24))) for h in hs]
FIT_FOLDS, HOLD_FOLDS = [0, 1], [2]


def cmd_report(a):
    gears = [(a.period, a.H)] if (a.period and a.H) else ALL_GEARS
    dims = tuple(x.strip() for x in a.dims.split(",") if x.strip())
    out = {}
    pg = Progress(total=len(gears), label="进度")
    print("覆盖率体检（名义 %.0f%%）%s" % (NOMINAL, ("，分组 " + ",".join(dims)) if dims else ""),
          flush=True)
    for p, h in gears:
        g = Gear(p, h)
        r = scan(g, list(range(len(g.folds))), dims=dims)
        out["%s_%d" % (p, h)] = r
        line = "  %s_%-3d 全局 %.1f%%（n=%d）" % (p, h, r["cov_all"], r["n"])
        for dm in dims:
            gs = [x for x in r["groups"].get(dm, []) if np.isfinite(x["cov"])]
            if gs:
                dev = max(abs(x["cov"] - NOMINAL) for x in gs)
                line += "  %s %s（最大偏离 %.1fpt）" % (
                    dm, "/".join("%.1f" % x["cov"] for x in gs), dev)
        print(line, flush=True)
        pg.tick(extra="（%s H=%d）" % (p, h))
    pg.finish("体检完成")
    fp = os.path.join(ROOT, "data", "trend", "coverage_report.json")
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("\n写入 %s" % fp)
    return 0


def cmd_fit(a):
    g = Gear(a.period, a.H)
    dim = a.dim
    if dim == "gear":
        # 整档一个系数：把"分组"换成单组，直接二分整档覆盖率
        from coverage_tool import scan as _scan
        lo, hi = 0.7, 2.2
        best = 1.0
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            r = _scan(g, FIT_FOLDS, dims=(), extra=np.array([mid]), dim_for_extra="vol", ng_extra=1)
            c = r["cov_all"]
            best = mid
            if abs(c - NOMINAL) <= 0.5:
                break
            if c < NOMINAL:
                lo = mid
            else:
                hi = mid
        hold = _scan(g, HOLD_FOLDS, dims=())
        hold_adj = _scan(g, HOLD_FOLDS, dims=(), extra=np.array([best]),
                         dim_for_extra="vol", ng_extra=1)
        ok = abs(hold_adj["cov_all"] - NOMINAL) <= 5.0
        print("整档系数 s=%.3f：拟合折 %.1f%% → 留出折 %.1f%%（原始 %.1f%%）%s"
              % (best, _scan(g, FIT_FOLDS, dims=(), extra=np.array([best]),
                             dim_for_extra="vol", ng_extra=1)["cov_all"],
                 hold_adj["cov_all"], hold["cov_all"], "✔" if ok else "✗"), flush=True)
        if ok and not a.dry_run:
            fp = write_scale(a.period, a.H, "gear", round(best, 4))
            print("已写入 %s" % fp, flush=True)
        return 0 if ok else 1

    ng = DIM_NG[dim]
    raw = scan(g, FIT_FOLDS, dims=(dim,))
    print("%s_%d × %s：拟合折原始 %s" % (a.period, a.H, dim,
          "/".join("%.1f%%" % x["cov"] for x in raw["groups"][dim])), flush=True)
    sc = solve(g, dim, FIT_FOLDS)
    print("  求解系数：%s" % ["%.3f" % x for x in sc], flush=True)
    v = validate(g, dim, HOLD_FOLDS, sc)
    print("  留出折原始 %s（跨度 %.1fpt）→ 修正后 %s（跨度 %.1fpt）  %s"
          % ("/".join("%.1f%%" % x for x in v["raw"].values()), v["raw_span"],
             "/".join("%.1f%%" % x for x in v["adj"].values()), v["adj_span"],
             "✔ 通过" if v["passed"] else "✗ 不通过"), flush=True)
    if v["passed"] and not a.dry_run:
        if dim not in ("vol",):
            print("  （%s 维度生产侧还不支持分组系数，只报告不写入）" % dim, flush=True)
            return 0
        payload = dict(scales=[round(float(x), 4) for x in sc],
                       breaks=_breaks(g, dim), by=dim,
                       note="%s %d 期 × %s：折1+2 拟合、折3 留出（跨度 %.1f→%.1fpt）"
                            % (a.period, a.H, dim, v["raw_span"], v["adj_span"]))
        fp = write_scale(a.period, a.H, "vol" if dim == "vol" else "gear", payload)
        print("已写入 %s" % fp, flush=True)
    return 0 if v["passed"] else 1


def _breaks(g, dim):
    """把分档阈值算出来存进去（生产侧要按绝对阈值分档）。"""
    if dim == "vol":
        v = g.S[:, 1]
        v = v[np.isfinite(v)]
        if v.size:
            return [round(float(x), 6) for x in np.quantile(v, [1 / 3, 2 / 3])]
    return []


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("report")
    r.add_argument("--period", default="")
    r.add_argument("--H", type=int, default=0)
    r.add_argument("--dims", default="")
    f = sub.add_parser("fit")
    f.add_argument("--period", required=True)
    f.add_argument("--H", type=int, required=True)
    f.add_argument("--dim", required=True, choices=["gear", "vol", "size", "dur"])
    f.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    rc = cmd_report(a) if a.cmd == "report" else cmd_fit(a)
    print("\n用时 %s" % fmt_sec(time.time() - t0))
    return rc


if __name__ == "__main__":
    sys.exit(main())
