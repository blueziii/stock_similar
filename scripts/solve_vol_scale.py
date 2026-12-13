# -*- coding: utf-8 -*-
"""d 60 × 波动状态的条件带宽修正：**折 1+2 拟合、折 3 留出验证**。
（求解/验证逻辑同 `scripts/coverage_tool.py` 的 solve/validate）

预注册判据（写在这里、跑之前定好，跑完不改）：
  1. 按波动状态分三组（vol20 的自参照 z 三分位，只用当日截面分位）；
  2. 每组一个 σ 放大系数 s_g，用**折 1 + 折 2** 的数据二分求解到该组覆盖率 = 80%；
  3. **折 3 不参与拟合**，只用来验：三组覆盖率都要落在 80%±5pt，且组间跨度 ≤ 5pt；
  4. 通过才落地（per-row σ 调整），不通过就记录原因、不动生产。

用法：
    python scripts/solve_vol_scale.py
"""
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
from trend.path_predict import load_or_build_panel, PANEL_H  # noqa: E402
from trend.path_band import ewma_vol, z_for  # noqa: E402
from trend.upside import struct_features  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402

PERIOD, H, STRIDE = "d", 60, 10
NG = 3
TARGET = 80.0
MAX_ROWS = 30000


def _prep():
    td = TrendData(PERIOD)
    d = td.d
    T = int(d.T)
    P = load_or_build_panel(td, PANEL_H.get(PERIOD, H), STRIDE, 40, require_label=False)
    didx, jidx = np.asarray(P["didx"]), np.asarray(P["jidx"])
    sig = ewma_vol(d, None)
    Lg = np.asarray(d.Lg, dtype=np.float64)
    volf = struct_features(d, didx, jidx, H)[0][:, 1]        # rv5：短周期波动，作为状态代理
    folds = _folds(td, H, folds=3, stride=STRIDE, min_hist=max(80, 2 * H))
    return td, d, T, didx, jidx, sig, Lg, volf, folds


def group_cov(td, d, T, didx, jidx, sig, Lg, volf, folds, which, scales, seed=0):
    """在指定折上逐组算覆盖率；`scales` 是长度 NG 的 σ 放大系数。"""
    rng = np.random.default_rng(seed)
    hit = np.zeros(NG)
    tot = np.zeros(NG)
    for fo in which:
        fd = folds[fo]
        rows = np.flatnonzero((didx >= fd["start"]) & (didx < fd["end"]))
        rows = rows[np.isfinite(sig[didx[rows], jidx[rows]])]
        rows = rows[didx[rows] + H <= T - 1]
        if rows.size < 500:
            continue
        if rows.size > MAX_ROWS:
            rows = rng.choice(rows, MAX_ROWS, replace=False)
            rows.sort()
        v = np.nan_to_num(volf[rows], nan=np.nanmax(np.abs(volf[rows])))
        q = np.quantile(v, np.linspace(0, 1, NG + 1)[1:-1])
        g = np.digitize(v, q)
        for i in np.unique(didx[rows]):
            zv = z_for(td, H, int(i))
            if zv is None:
                continue
            zl = {int(x["k"]): float(x["z_lo"]) for x in zv["z"]}
            zh = {int(x["k"]): float(x["z_hi"]) for x in zv["z"]}
            m = didx[rows] == i
            sel = rows[m]
            gg = g[m]
            base = Lg[i, jidx[sel]]
            for k in range(1, H + 1):
                lo, hi = zl.get(k), zh.get(k)
                if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
                    continue
                for qi in range(NG):
                    mm = gg == qi
                    if not mm.any():
                        continue
                    s = float(scales[qi])
                    u = (Lg[i + k, jidx[sel][mm]] - base[mm]) / (sig[i, jidx[sel][mm]] * np.sqrt(k) * s)
                    ok = np.isfinite(u)
                    hit[qi] += int(np.sum(ok & (u >= lo) & (u <= hi)))
                    tot[qi] += int(ok.sum())
    return 100.0 * hit / np.maximum(tot, 1), tot


def solve_group(td, d, T, didx, jidx, sig, Lg, volf, folds, which, qi, lo=0.8, hi=2.0):
    """只在组 qi 上调它自己的系数（其它组固定 1.0），二分到该组覆盖 = TARGET。"""
    for _ in range(12):
        mid = 0.5 * (lo + hi)
        sc = np.ones(NG)
        sc[qi] = mid
        cov, _ = group_cov(td, d, T, didx, jidx, sig, Lg, volf, folds, which, sc)
        if abs(cov[qi] - TARGET) <= 0.5:
            return mid, cov[qi]
        if cov[qi] < TARGET:      # 带宽偏窄 → 放大 σ
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), cov[qi]


def main():
    td, d, T, didx, jidx, sig, Lg, volf, folds = _prep()
    fit_folds, hold = [0, 1], [2]
    print("=== d 60 × 波动状态（名义 %.0f%%）===" % TARGET, flush=True)
    c0, _ = group_cov(td, d, T, didx, jidx, sig, Lg, volf, folds, fit_folds, np.ones(NG))
    print("  拟合折（1+2）原始覆盖：%s" % " / ".join("%.1f%%" % x for x in c0), flush=True)

    sc = np.ones(NG)
    for qi in range(NG):
        s, cov = solve_group(td, d, T, didx, jidx, sig, Lg, volf, folds, fit_folds, qi)
        sc[qi] = s
        print("  组%d 求解 s=%.3f → 拟合折覆盖 %.1f%%" % (qi + 1, s, cov), flush=True)
    print("  拟合出的系数：%s" % ["%.3f" % x for x in sc], flush=True)

    ch, _ = group_cov(td, d, T, didx, jidx, sig, Lg, volf, folds, hold, sc)
    c0h, _ = group_cov(td, d, T, didx, jidx, sig, Lg, volf, folds, hold, np.ones(NG))
    print("\n=== 留出验证（折 3，未参与拟合）===", flush=True)
    print("  原始：%s（跨度 %.1fpt）" % (" / ".join("%.1f%%" % x for x in c0h), max(c0h) - min(c0h)), flush=True)
    print("  修正后：%s（跨度 %.1fpt）" % (" / ".join("%.1f%%" % x for x in ch), max(ch) - min(ch)), flush=True)
    ok = bool(np.all(np.abs(ch - TARGET) <= 5.0) and (max(ch) - min(ch)) <= 5.0)
    print("  判据（三组都在 80%%±5 且跨度≤5pt）：%s" % ("✔ 通过" if ok else "✗ 不通过"), flush=True)

    fp = os.path.join(ROOT, "data", "trend", "vol_scale_d60.json")
    json.dump(dict(period=PERIOD, H=H, target=TARGET, groups=NG, scales=[float(x) for x in sc],
                   fit_folds=[1, 2], holdout_fold=3,
                   fit_cov=[float(x) for x in c0], hold_cov_raw=[float(x) for x in c0h],
                   hold_cov_adj=[float(x) for x in ch], passed=ok),
              open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 %s" % fp, flush=True)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
