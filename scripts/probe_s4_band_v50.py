# -*- coding: utf-8 -*-
"""V5.0 S4 可行性：**按"预测的趋势剩余时长"分组，现有带宽的覆盖率是否系统性偏离？**

逻辑：S2 已经证明"趋势还能持续多少期"可预测（MAE 比该股自身中位低 1.4~2.0 期，约 20~28%）。
如果这个预测对**路径的离散程度**也有影响，那么带宽就该按它分组——这就是 S4：
只调带宽/形态，不动中心。

本脚本不做生产改动，只回答"有没有可用的信号"：
  1. 在训练段用 |实际累计超额| / (σ√h) 的 0.8 分位作为带宽系数（名义 80% 覆盖）；
  2. 在测试段按**预测的剩余趋势时长**三分组，看实际覆盖率是否系统性偏离 80%；
  3. 若低/高三组的覆盖率差异显著（块 bootstrap），S4 就有明确靶子；否则 S4 不做。
"""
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
from trend.upside import struct_features  # noqa: E402
from trend.trajectory_forecast import ewma_sigma  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from eval_xs_path_v42 import _boot_diff, _mkt_index, _excess_labels  # noqa: E402
from eval_structure_v50 import build as build_struct, _lgbm_reg  # noqa: E402

PERIOD, H, STRIDE, LEVEL = "w", 26, 3, 0.80
ANCHORS = [1, 2, 3, 5, 8, 13, 20, 26]


def main():
    td = TrendData(PERIOD)
    d = td.d
    T = int(d.T)
    P = load_or_build_panel(td, PANEL_H.get(PERIOD, H), STRIDE, 40, require_label=False)
    X = np.asarray(P["X"], dtype=np.float32)
    didx, jidx = np.asarray(P["didx"]), np.asarray(P["jidx"])
    S, _ = struct_features(d, didx, jidx, H)
    XS = np.clip(np.nan_to_num(np.column_stack([X, S]), nan=0.0, posinf=0.0, neginf=0.0),
                 -1e6, 1e6)
    tb = build_struct(td, H, STRIDE)
    dur = tb["dur"]
    Lg = np.asarray(d.Lg, dtype=np.float64)
    mkt = _mkt_index(Lg)
    anchors = [k for k in ANCHORS if k <= H]
    labs = _excess_labels(Lg, mkt, didx, jidx, anchors)
    sig = ewma_sigma(d, PERIOD)
    sig_v = sig[didx, jidx]
    dates = np.asarray([str(x) for x in d.dates], dtype=object)[didx]

    print("=== S4 可行性（%s H=%d，名义覆盖率 %.0f%%）===" % (PERIOD, H, LEVEL * 100), flush=True)
    for fd in _folds(td, H, folds=3, stride=STRIDE, min_hist=max(80, 2 * H)):
        tr = (didx + H <= fd["cal_start"]) & np.isfinite(dur) & np.isfinite(sig_v)
        te = (didx >= fd["start"]) & (didx < fd["end"]) & np.isfinite(dur) & np.isfinite(sig_v)
        if tr.sum() < 20000 or te.sum() < 3000:
            continue
        # 1) 训练段：每期带宽系数（标准化残差的 LEVEL 分位）
        q = {}
        for k in anchors:
            u = np.abs(labs[k][tr]) / (sig_v[tr] * np.sqrt(k))
            u = u[np.isfinite(u)]
            if u.size < 5000:
                q[k] = np.nan
                continue
            q[k] = float(np.quantile(u, LEVEL))
        # 2) 测试段：预测剩余趋势时长 → 三分组
        p_dur = _lgbm_reg(XS[tr], dur[tr], XS[te])
        cuts = np.quantile(p_dur, [1 / 3, 2 / 3])
        grp = np.digitize(p_dur, cuts)
        e_idx = np.flatnonzero(te)
        print("\n  ── 折 %d（%s~%s）：训练 %d / 测试 %d"
              % (fd["idx"], d.dates[int(fd["start"])], d.dates[int(fd["end"]) - 1],
                 tr.sum(), te.sum()), flush=True)
        print("     %-8s %10s %10s %10s %10s" % ("锚点", "全局覆盖", "短持续组", "中持续组", "长持续组"))
        spread_report = []
        for k in anchors:
            if not np.isfinite(q[k]):
                continue
            band = q[k] * sig_v[te] * np.sqrt(k)
            act = np.abs(labs[k][te])
            ok = np.isfinite(act)
            cov = {0: [], 1: [], 2: []}
            glob = float(np.mean(act[ok] <= band[ok]))
            for g in range(3):
                m = ok & (grp == g)
                if m.sum() >= 200:
                    cov[g] = [float(np.mean(act[m] <= band[m])), int(m.sum())]
                else:
                    cov[g] = [float("nan"), int(m.sum())]
            print("     %-8d %9.1f%% %9.1f%% %9.1f%% %9.1f%%"
                  % (k, glob * 100, cov[0][0] * 100, cov[1][0] * 100, cov[2][0] * 100), flush=True)
            # 长 − 短 覆盖差 的块 bootstrap
            if cov[0][1] >= 200 and cov[2][1] >= 200:
                m0 = ok & (grp == 0)
                m2 = ok & (grp == 2)
                d0 = (act[m0] <= band[m0]).astype(float) - np.mean(act[ok] <= band[ok])
                d2 = (act[m2] <= band[m2]).astype(float) - np.mean(act[ok] <= band[ok])
                idx0, idx2 = e_idx[m0], e_idx[m2]
                diff = np.concatenate([d2, -d0])
                dd = np.concatenate([dates[idx2], dates[idx0]])
                lo, hi, pv = _boot_diff(dd, diff, seed=0)
                spread_report.append((k, (cov[2][0] - cov[0][0]) * 100, lo * 100, hi * 100, pv))
        if spread_report:
            print("     长持续组 − 短持续组的覆盖率差（块 bootstrap）：", flush=True)
            for k, dv, lo, hi, pv in spread_report:
                flag = "★" if (lo > 0 or hi < 0) else " "
                print("       锚点 %-3d 差 %+6.1f%%  CI[%+.1f%%,%+.1f%%] p=%.3f %s"
                      % (k, dv, lo, hi, pv, flag), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
