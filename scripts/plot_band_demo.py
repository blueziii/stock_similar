# -*- coding: utf-8 -*-
"""把"区间预测"画出来（两种画法），和现有紫线、真实后续并排对比。

用法：python scripts/plot_band_demo.py     # 输出 output/regime_band_demo.png

两种画法：
  ① 水平中心 + 扇形带：中心是零漂移（不装作知道水平），上下沿按标定 z_k 张开（√k）
  ② 有起伏的中心 + 跟着起伏的带：中心＝零漂移 + 标定幅度的形态，带跟着中心平移
两者带宽都用 path_band 的 production_z（时间分版本标定），平均覆盖率见 V3.20/V3.21。
"""
import sys, os, json
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "web")); sys.path.insert(0, os.path.join(ROOT, "scripts"))
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

from trend.data import TrendData
from trend.regime_model import load_regime, STATE_NAMES
from trend.trajectory_forecast import PathPool, forecast_C, forecast_D4, mdd_ratio_train, fit_blend, ewma_sigma
from trend.path_sim import simulate
from prediction_v2.experiments.model_benchmark import _folds
from eval_regime_path import pick_samples, _mkt_vol

PERIOD, H = "w", 26
td = TrendData(PERIOD); d = td.d
fl = _folds(td, H, folds=3, stride=3, min_hist=max(80, 2 * H)); fd = fl[-1]
cutoff = int(fd["start"]) - 1
te_lo, te_hi = int(fd["start"]), int(min(fd["end"], d.T - H - 1))

m, _, _ = load_regime(PERIOD, "rule", H=H, cutoff=cutoff, verbose=False)
sig = ewma_sigma(d, PERIOD)
pool = PathPool(m, d, H, sig=sig)
cal_s = pick_samples(d, max(80, cutoff - H - 200), cutoff - H, H, 120, seed=7)
kmdd = mdd_ratio_train(pool, H, cal_s)
z = json.load(open(os.path.join(ROOT, "data", "trend", "path_band_w_H26.json"), encoding="utf-8"))
zz = z["production_z"]["z"]
ZK = np.array([q["k"] for q in zz], dtype=float)
ZLO = np.array([q["z_lo"] for q in zz], dtype=float)
ZHI = np.array([q["z_hi"] for q in zz], dtype=float)
zlo_at = lambda k: float(np.interp(k, ZK, ZLO))
zhi_at = lambda k: float(np.interp(k, ZK, ZHI))

samp = pick_samples(d, te_lo, te_hi, H, 300, seed=11, need_states=m.states)
picks = []
for s in (2, 0):                     # 一个"当前上涨"、一个"当前下跌"
    lst = [t for t in samp if int(m.states[t[0], t[1]]) == s]
    if lst:
        picks.append(lst[len(lst) // 2])

font = None
for name in ("Microsoft YaHei", "SimHei", "DengXian"):
    try:
        font_manager.findfont(name, fallback_to_default=False); font = name; break
    except Exception:
        pass
if font:
    plt.rcParams["font.family"] = font
plt.rcParams["axes.unicode_minus"] = False

fig, axes = plt.subplots(len(picks), 3, figsize=(16.5, 4.0 * len(picks)), dpi=125)
axes = np.atleast_2d(axes)

for row, (i, j) in enumerate(picks):
    code = str(d.codes[j]); p0 = float(np.exp(d.Lg[i, j]))
    hist = np.exp(np.asarray(d.Lg[max(0, i - 39):i + 1, j], dtype=float))
    act = np.exp(np.asarray(d.Lg[i + 1:i + 1 + H, j], dtype=float))
    xs_h = np.arange(-len(hist) + 1, 1); xs = np.arange(1, H + 1)
    s = simulate(td, code, as_of_index=i, H=H)
    pA = None
    if s and s.get("main"):
        a = np.array([q["price"] for q in s["main"]], dtype=float)
        if a.size >= H + 1:
            pA = a[:H + 1]
    pc, info = forecast_C(m, i, j, H)
    cand = pool.candidates(i, j, info["map_seq"], H)
    pD4, _ = forecast_D4(m, pool, i, j, H, kmdd, cand=cand)
    sd = float(sig[i, j])
    lg4 = np.log(pD4[1:] / p0)
    lo = p0 * np.exp(lg4 + np.array([zlo_at(k) * sd * np.sqrt(k) for k in xs]))
    hi = p0 * np.exp(lg4 + np.array([zhi_at(k) * sd * np.sqrt(k) for k in xs]))
    # 纯零漂移中心 + 带
    lo0 = p0 * np.exp(np.array([zlo_at(k) * sd * np.sqrt(k) for k in xs]))
    hi0 = p0 * np.exp(np.array([zhi_at(k) * sd * np.sqrt(k) for k in xs]))

    st0 = STATE_NAMES[int(m.states[i, j])]
    cov4 = float(np.mean((act >= lo) & (act <= hi)) * 100)
    cov0 = float(np.mean((act >= lo0) & (act <= hi0)) * 100)

    # 左：现有紫线
    ax = axes[row, 0]
    ax.plot(xs_h, hist, color="#333", lw=1.3, label="历史")
    ax.plot(xs, act, color="#1a8f3c", lw=1.7, label="真实后续")
    if pA is not None:
        ax.plot(xs, pA[1:], color="#7b3fe4", lw=1.8, label="A 现有紫线")
    ax.set_title("%s 当前状态：%s｜现有紫线（一条线）" % (code, st0), fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=.25, lw=.5); ax.axvline(0, color="#bbb", lw=.8)

    # 中：区间（零漂移中心）
    ax = axes[row, 1]
    ax.fill_between(xs, lo0, hi0, color="#4c6ef5", alpha=.18, label="P10~P90 带")
    ax.plot(xs, np.full(H, p0), color="#888", lw=1.4, ls="--", label="中心＝零漂移")
    ax.plot(xs, act, color="#1a8f3c", lw=1.7, label="真实后续")
    ax.plot(xs_h, hist, color="#333", lw=1.3, label="历史")
    ax.set_title("画法①：水平中心 + 扇形带（本样本覆盖 %.0f%%）" % cov0, fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=.25, lw=.5); ax.axvline(0, color="#bbb", lw=.8)

    # 右：区间（形态中心）
    ax = axes[row, 2]
    ax.fill_between(xs, lo, hi, color="#f76707", alpha=.16, label="P10~P90 带")
    ax.plot(xs, pD4[1:], color="#d9480f", lw=1.8, label="中心＝零漂移+标定形态")
    ax.plot(xs, act, color="#1a8f3c", lw=1.7, label="真实后续")
    ax.plot(xs_h, hist, color="#333", lw=1.3, label="历史")
    ax.set_title("画法②：有起伏的中心 + 跟着起伏的带（覆盖 %.0f%%）" % cov4, fontsize=10)
    ax.legend(fontsize=8); ax.grid(alpha=.25, lw=.5); ax.axvline(0, color="#bbb", lw=.8)

fig.suptitle("“区间”长什么样：中心可以平、也可以有起伏；带永远是越走越宽（√k），不是直线", fontsize=12)
fig.tight_layout(rect=(0, 0, 1, 0.955))
out = os.path.join(ROOT, "output", "regime_band_demo.png")
fig.savefig(out)
print("已保存", out)


