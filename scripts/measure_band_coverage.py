# -*- coding: utf-8 -*-
"""测出**每个档位**「零漂移 + EWMA 波动带」的样本外实测覆盖率（名义 80%）。

为什么需要：页面已经把"该档位实测：X%"显示出来了（`app.js` + `path_band.ewma_band`
的 `measured_cov_pct`），但 14 个档位里只有 2 个有数（d_H60 77.0%、w_H26 77.4%），
其余全是 null → 页面对这些档位什么都不显示。

口径与生产一致：
  · σ 用 `path_band.ewma_vol`（按周期 λ）；
  · 每个测试时点用 `path_band.z_for(td, H, i)`——**当时候能看到的那一版标定**（因果），
    拿不到就直接跳过（不拿全量 z 兜底，生产也是这个纪律）；
  · 覆盖 = 实际 k 期对数收益落在 [z_lo, z_hi]·σ·√k 内的比例，按 (行, k) 全部计入。

三折（时间序）+ 块 bootstrap 给 CI。结果写 `data/trend/band_coverage.json`，
并回填到 `path_band_<period>_H<H>.json` 的 `verdict.mean_cov_C`（`_verify_cov` 读这里）。

用法：
    python scripts/measure_band_coverage.py              # 全部档位
    python scripts/measure_band_coverage.py --period w --H 26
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

import web.engine as eng  # noqa: E402
from trend.data import TrendData  # noqa: E402
from trend.path_predict import load_or_build_panel, PANEL_H  # noqa: E402
from trend.path_band import z_for, vol_scale_for, OUT as BAND_OUT  # noqa: E402
from trend.vol_blend import blend_sigma  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402

NOMINAL = 80.0
MAX_ROWS = 60000        # 每折最多抽多少行（覆盖率对样本量不敏感）

GEARS = []
for _p, hs in (("d", (5, 20, 60, 120)), ("w", (4, 13, 26, 52)), ("m", (1, 3, 6, 12, 24))):
    for _h in hs:
        GEARS.append((_p, _h))


def measure(period, H, stride=None, folds=3, seed=0, verbose=True, z_scale=1.0):
    """测该档位的样本外覆盖率（口径实现见 `scripts/coverage_tool.py`，与生产出带一致）。

    `z_scale` 只用于"求解系数时试算"，会额外乘到 σ 上；正常体检传 1.0。
    """
    from coverage_tool import Gear, scan
    g = Gear(period, H, stride)
    r = scan(g, list(range(len(g.folds))), dims=(), extra=([z_scale] if z_scale != 1.0 else None),
             dim_for_extra="vol", ng_extra=1)
    if r["n"] < 2000:
        return None
    # 分折明细（体检报告用；scan 只给合并值，这里按折再跑一遍轻量的）
    per_fold = []
    for fo in range(len(g.folds)):
        rr = scan(g, [fo], dims=(), extra=([z_scale] if z_scale != 1.0 else None),
                  dim_for_extra="vol", ng_extra=1)
        if rr["n"] >= 500:
            fd = g.folds[fo]
            per_fold.append(dict(fold=int(fd["idx"]), cov=rr["cov_all"], n=int(rr["n"]),
                                 test=(str(g.td.d.dates[int(fd["start"])]),
                                       str(g.td.d.dates[int(fd["end"]) - 1]))))
    cov = float(r["cov_all"])
    if verbose:
        print("  %s H=%-3d 实测覆盖 %.1f%%（名义 %.0f%%，偏差 %+.1fpt）三折 %s"
              % (period, H, cov, NOMINAL, cov - NOMINAL,
                 "/".join("%.1f%%" % f["cov"] for f in per_fold)), flush=True)
    return dict(period=period, H=int(H), stride=g.stride, nominal=NOMINAL,
                measured_cov=cov, dev_pt=cov - NOMINAL, per_fold=per_fold,
                n=int(r["n"]), measured_at=time.strftime("%Y-%m-%d %H:%M"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="")
    ap.add_argument("--H", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "trend", "band_coverage.json"))
    a = ap.parse_args()
    gears = [(a.period, a.H)] if (a.period and a.H) else GEARS
    fp = a.out
    store = {}
    if os.path.exists(fp):
        try:
            store = json.load(open(fp, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            store = {}
    pg = Progress(total=len(gears), label="进度")
    t0 = time.time()
    print("测覆盖：%d 个档位（名义 %.0f%%）" % (len(gears), NOMINAL), flush=True)
    for p, h in gears:
        r = measure(p, h)
        if r:
            store["%s_%d" % (p, h)] = r
        pg.tick(extra="（%s H=%d）" % (p, h))
    pg.finish("覆盖测完")
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    json.dump(store, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)

    # 回填到 path_band_*.json 的 verdict（页面/引擎读这里）
    back = 0
    for key, r in store.items():
        bfp = os.path.join(BAND_OUT, "path_band_%s_H%d.json" % (r["period"], int(r["H"])))
        if not os.path.exists(bfp):
            continue
        try:
            j = json.load(open(bfp, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            continue
        v = j.setdefault("verdict", {})
        v["mean_cov_C"] = float(r["measured_cov"])
        v["cov_measured_by"] = "scripts/measure_band_coverage.py"
        v["cov_measured_at"] = r["measured_at"]
        json.dump(j, open(bfp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
        back += 1
    print("\n结果写入 %s（回填 %d 个 path_band JSON），用时 %s"
          % (fp, back, fmt_sec(time.time() - t0)), flush=True)

    print("\n%-8s %10s %10s" % ("档位", "实测覆盖", "偏差"))
    bad = []
    for k in sorted(store, key=lambda x: (x.split("_")[0], int(x.split("_")[1]))):
        r = store[k]
        flag = "" if abs(r["dev_pt"]) <= 3.0 else "  ← 超出 ±3pt"
        if abs(r["dev_pt"]) > 3.0:
            bad.append(k)
        print("%-8s %9.1f%% %+9.1fpt%s" % (k, r["measured_cov"], r["dev_pt"], flag))
    print("\n超容差档位：%s" % (bad if bad else "无"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
