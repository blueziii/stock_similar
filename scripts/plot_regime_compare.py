# -*- coding: utf-8 -*-
"""把 A（现有紫线）/ D4（状态形态 + 幅度标定）/ B（零漂移）/ 真实后续 画在一张图上。

用途：验收数字说得清"谁更准"，说不清"画出来是什么样"。定性判断还是得看图。

用法：
    python scripts/plot_regime_compare.py --period w --H 26 --n 4
    python scripts/plot_regime_compare.py --period d --H 20 --n 4
输出：
    output/regime_vs_A_w26.png 等
"""
import os
import sys
import argparse

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData  # noqa: E402
from trend.regime_model import load_regime, STATE_NAMES  # noqa: E402
from trend.trajectory_forecast import (PathPool, forecast_C, forecast_D4,  # noqa: E402
                                       fit_blend, ewma_sigma, mdd_ratio_train)
from trend.path_sim import simulate  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from eval_regime_path import pick_samples  # noqa: E402


def _zh_font():
    for name in ("Microsoft YaHei", "SimHei", "DengXian", "SimSun"):
        try:
            font_manager.findfont(name, fallback_to_default=False)
            return name
        except Exception:
            continue
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--back", type=int, default=40, help="历史画多少根")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()

    period, H = a.period, a.H
    td = TrendData(period)
    d = td.d
    fl = _folds(td, H, folds=3, stride=a.stride, min_hist=max(80, 2 * H))
    fd = fl[-1]
    cutoff = int(fd["start"]) - 1
    te_lo, te_hi = int(fd["start"]), int(min(fd["end"], d.T - H - 1))

    m, _, _ = load_regime(period, "rule", H=H, cutoff=cutoff, verbose=False)
    sig = ewma_sigma(d, period)
    pool = PathPool(m, d, H, sig=sig)
    cal_samples = pick_samples(d, max(80, cutoff - H - 200), cutoff - H, H, 120, seed=a.seed + 7)
    cal, _ = fit_blend(m, pool, cal_samples, H, verbose=False)
    kmdd = mdd_ratio_train(pool, H, cal_samples)

    # 抽样本时按"当前状态"分组，保证图里有下跌/震荡/上涨/转换各一
    samp = pick_samples(d, te_lo, te_hi, H, 400, seed=a.seed + 11, need_states=m.states)
    by_state = {}
    for (i, j) in samp:
        by_state.setdefault(int(m.states[i, j]), []).append((i, j))
    picks = []
    for s in (0, 1, 2, 3):
        lst = by_state.get(s) or []
        if lst:
            picks.append(lst[len(lst) // 2])
    picks = picks[:a.n] or samp[:a.n]

    font = _zh_font()
    if font:
        plt.rcParams["font.family"] = font
    plt.rcParams["axes.unicode_minus"] = False

    n = len(picks)
    ncol = 2
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(7.2 * ncol, 3.6 * nrow), dpi=130)
    axes = np.atleast_1d(axes).ravel()

    for ax, (i, j) in zip(axes, picks):
        code = str(d.codes[j])
        p0 = float(np.exp(d.Lg[i, j]))
        hist = np.exp(np.asarray(d.Lg[max(0, i - a.back + 1):i + 1, j], dtype=float))
        act = np.exp(np.asarray(d.Lg[i + 1:i + 1 + H, j], dtype=float))
        xs_hist = np.arange(-len(hist) + 1, 1)
        xs_fc = np.arange(1, H + 1)

        s = simulate(td, code, as_of_index=i, H=H)
        pA = None
        if s and s.get("main"):
            arr = np.array([q["price"] for q in s["main"]], dtype=float)
            if arr.size >= H + 1:
                pA = arr[:H + 1]
        pc, info = forecast_C(m, i, j, H)
        cand = pool.candidates(i, j, info["map_seq"], H)
        pD4, _ = forecast_D4(m, pool, i, j, H, kmdd, cand=cand)

        ax.plot(xs_hist, hist, color="#333", lw=1.4, label="历史 K 线")
        ax.plot(xs_fc, act, color="#1a8f3c", lw=1.6, label="真实后续")
        if pA is not None:
            ax.plot(xs_fc, pA[1:], color="#7b3fe4", lw=1.8, label="A 现有紫线")
        ax.plot(xs_fc, pD4[1:], color="#d9480f", lw=1.8, ls="-", label="D4 状态形态+幅度标定")
        ax.plot(xs_fc, np.full(H, p0), color="#888", lw=1.2, ls="--", label="B 零漂移")
        ax.axvline(0, color="#bbb", lw=0.8)
        st0 = int(m.states[i, j])
        ax.set_title("%s　当前状态：%s（持续 %d 期）" % (code, STATE_NAMES[st0], int(m.dur[i, j])),
                     fontsize=10)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=0.25, lw=0.5)
        if ax is axes[0]:
            ax.legend(fontsize=8, loc="best", framealpha=0.9)
    for ax in axes[n:]:
        ax.axis("off")
    fig.suptitle("%s H=%d　A 现有紫线 vs D4 状态形态 vs B 零漂移（测试段 %s~%s）" % (
        period, H, d.dates[te_lo], d.dates[te_hi - 1]), fontsize=11)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    out = os.path.join(ROOT, "output", "regime_vs_A_%s%d.png" % (period, H))
    fig.savefig(out)
    print("已保存 %s（校准 a=%.2f b=%.2f，k_mdd=%s）" % (
        out, cal[0], cal[1], "n/a" if kmdd is None else "%.3f" % kmdd))
    for (i, j) in picks:
        print("  样本 %s %s：状态 %s" % (d.codes[j], d.dates[i], STATE_NAMES[int(m.states[i, j])]))


if __name__ == "__main__":
    main()
