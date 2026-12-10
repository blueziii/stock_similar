# -*- coding: utf-8 -*-
"""检验：能不能用"骨架终点"（模型自己预测的 H 期超额）当校准键，替紫线中心提供倾斜。

如果它的截面单调性够好，就可以在 `simulate()` 里用已落盘的**分位边界**查表，
既不需要全市场截面排名（单股也能算），又用上 V3.23 验证过的分位映射思路。
"""
import sys
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'web')
import warnings
warnings.simplefilter('ignore')

from trend.data import TrendData
from trend.path_predict import load_or_build_panel
from trend.dir_research import build_labels
from trend.path_sim import _load_cache, _cum_predict
from prediction_v2.experiments.model_benchmark import _folds, _rank_ic

td = TrendData('w')
H = 26
P = load_or_build_panel(td, H, 3, 80, verbose=False, require_label=False)
X, didx, jidx = P["X"], P["didx"], P["jidx"]
b = _load_cache(td, H)
ret = build_labels(td, didx, jidx, H)["_R_ex"]
valid = np.isfinite(ret)
fd = _folds(td, H, folds=3, stride=3, min_hist=max(80, 2 * H))[-1]
rows = np.flatnonzero((didx >= fd["cal_start"]) & (didx < fd["start"]) & valid)
print("标定样本 %d" % len(rows))
cum = _cum_predict(b["blocks"][-1]["reg"], X[rows], H, True)
skel_end = np.asarray(cum, dtype=float)[:, -1]
ic = _rank_ic(skel_end, ret[rows], didx[rows])
print("骨架终点 RankIC = %s" % (None if ic is None else round(float(ic), 4)))

dec = np.full(len(rows), -1, dtype=int)
for dt in np.unique(didx[rows]):
    m = np.flatnonzero(didx[rows] == dt)
    s = skel_end[m]
    ok = np.isfinite(s)
    if ok.sum() < 30:
        continue
    pr = np.argsort(np.argsort(s[ok])) / max(1, ok.sum() - 1)
    dec[m[ok]] = np.clip(np.floor(pr * 10), 0, 9).astype(int)

print("\n按骨架终点分档的实际超额（标定段）：")
mono = []
for g in range(10):
    m = dec == g
    if m.sum() > 200:
        real = float(np.mean(ret[rows][m])) * 100
        mono.append(real)
        print("  %d 档 n=%-7d 实际 %+6.2f%%   预测均值 %+6.2f%%"
              % (g, int(m.sum()), real, float(np.mean(skel_end[m])) * 100))
if len(mono) >= 5:
    print("\n单调性：最低档 %+.2f%% → 最高档 %+.2f%%，跨度 %.2fpp"
          % (mono[0], mono[-1], mono[-1] - mono[0]))
    inc = sum(1 for a, bb in zip(mono, mono[1:]) if bb > a)
    print("  相邻档递增比例 %d/%d" % (inc, len(mono) - 1))
