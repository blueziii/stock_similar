# -*- coding: utf-8 -*-
"""为**月线**求解带宽放大系数 s（A 方案：覆盖率优先），并用 m_24 留出验证。
（求解/验证逻辑同 `scripts/coverage_tool.py` 的 solve/validate）

背景（`scripts/measure_band_coverage.py` 实测）：
    日线/周线 全部在 ±2.1pt 内（口径没问题）；
    月线随期限单调不足：m_1 76.9%、m_3 74.8%、m_6 73.7%、m_12 70.1%、m_24 65.3%（名义 80%）。
月线 T=96、标定样本极少、EWMA(λ=0.99) 预热长 → z 表系统性偏窄，期限越长越糟。

做法（避免在测试集上直接拟合）：
  1. 用 m_1 / m_3 / m_6 / m_12 四个档位**二分求解**让实测覆盖率回到 80% 的 s；
  2. 用这四个点拟合一个**单调的简单规则** s(H)（线性 s = a + b·H，且 s(1) ≥ 1）；
  3. **m_24 完全不参与拟合**，只用规则外推出的 s 去验；若 m_24 也落在 80%±3pt，规则成立；
  4. 规则成立后，把 s 写进各月线 z 文件（`cov_scale`），生产出带时乘上去。

用法：
    python scripts/solve_monthly_scale.py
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

from measure_band_coverage import measure, NOMINAL  # noqa: E402

FIT_GEARS = (1, 3, 6, 12)
HOLDOUT = 24


def solve(H, lo=1.0, hi=2.2, tol=0.02, verbose=False):
    """二分找让覆盖率达到 NOMINAL 的 z 放大系数。"""
    for _ in range(14):
        mid = 0.5 * (lo + hi)
        r = measure("m", H, verbose=False, z_scale=mid)
        if r is None:
            return None, None
        cov = r["measured_cov"]
        if verbose:
            print("      s=%.3f → %.2f%%" % (mid, cov), flush=True)
        if abs(cov - NOMINAL) <= tol:
            return mid, cov
        # 覆盖率随 s 单调上升
        if cov < NOMINAL:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi), cov


def main():
    print("=== 1) 用 m_1/3/6/12 求解 s（覆盖率打到 %.0f%%）===" % NOMINAL, flush=True)
    pts = []
    for H in FIT_GEARS:
        s, cov = solve(H)
        if s is None:
            print("  m_%-3d 求解失败" % H, flush=True)
            continue
        base = measure("m", H, verbose=False)["measured_cov"]
        print("  m_%-3d 原覆盖 %.1f%% → s=%.3f 时覆盖 %.1f%%" % (H, base, s, cov), flush=True)
        pts.append((H, s))

    if len(pts) < 3:
        print("拟合点不足，终止")
        return 1

    Hv = np.array([p[0] for p in pts], dtype=float)
    Sv = np.array([p[1] for p in pts], dtype=float)
    b, a = np.polyfit(Hv, Sv, 1)
    print("\n=== 2) 线性规则 s(H) = %.4f + %.4f·H（仅用 m_1/3/6/12 拟合）===" % (a, b), flush=True)
    for H, s in pts:
        print("   m_%-3d 实测 s=%.3f ／ 规则 %.3f" % (H, s, a + b * H), flush=True)

    print("\n=== 3) 留出验证：m_24（未参与拟合）===", flush=True)
    s_pred = float(a + b * HOLDOUT)
    r0 = measure("m", HOLDOUT, verbose=False)
    r1 = measure("m", HOLDOUT, verbose=False, z_scale=s_pred)
    print("  m_24 原覆盖 %.1f%%；按规则 s=%.3f 放大后 %.1f%%（目标 %.0f%%±3）"
          % (r0["measured_cov"], s_pred, r1["measured_cov"], NOMINAL), flush=True)
    ok_hold = abs(r1["measured_cov"] - NOMINAL) <= 3.0
    print("  留出验证：%s" % ("✔ 通过" if ok_hold else "✗ 不通过"), flush=True)

    # 4) 写回 z 文件（cov_scale 随 z 版本一起走）
    from trend.path_band import OUT as BAND_OUT
    from trend.path_band import _zfile
    written = []
    for H in (1, 3, 6, 12, 24):
        s = float(max(1.0, a + b * H))
        fp = _zfile("m", H)
        if not os.path.exists(fp):
            continue
        j = json.load(open(fp, encoding="utf-8"))
        j["cov_scale"] = round(s, 4)
        j["cov_scale_note"] = ("月线标定样本太少导致 z 表偏窄，实测覆盖率不足（m_1~m_24 为 77%%~65%%）；"
                               "s 由 m_1/3/6/12 拟合、m_24 留出验证，%s，"
                               "在 scripts/solve_monthly_scale.py 里可复算" % ("验证通过" if ok_hold else "验证未通过"))
        json.dump(j, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
        written.append((H, round(s, 3)))
    print("\n=== 4) 写入 cov_scale ===", flush=True)
    for H, s in written:
        print("  m_%-3d cov_scale=%.3f → %s" % (H, s, _zfile("m", H)), flush=True)
    return 0 if ok_hold else 1


if __name__ == "__main__":
    sys.exit(main())
