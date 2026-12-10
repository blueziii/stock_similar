# -*- coding: utf-8 -*-
"""验证：把"骨架终点→条件超额"的校准（RankIC 0.2335、十档单调）接进中心，
到底比平线（零漂移）好还是差。判据仍是逐期 MAE + 终点 MAE。

用法：python scripts/check_exc_center.py --period w --H 26 --n 40
"""
import sys
import argparse
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'web')
import warnings
warnings.simplefilter('ignore')

from trend.data import TrendData
from trend.path_predict import load_or_build_panel
from trend.dir_research import build_labels
from trend.path_sim import simulate, _load_cache, cache_ok
from trend.score_cal import load_skeleton, lookup_excess
from prediction_v2.experiments.model_benchmark import _folds


def main(period="w", H=26, n_sample=40, stride=3):
    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    didx, jidx = P["didx"], P["jidx"]
    ret = build_labels(td, didx, jidx, H)["_R_ex"]
    valid = np.isfinite(ret)
    fd = _folds(td, H, folds=3, stride=stride, min_hist=max(80, 2 * H))[-1]
    te = (didx >= fd["start"]) & (didx < fd["end"]) & valid
    obj = load_skeleton(period, H, td=td)
    print(f"[验证] {period} H={H}　缓存ok={cache_ok(_load_cache(td,H),td,H)[0]}　"
          f"校准表={'有' if obj else '无'}")
    idx = np.flatnonzero(te)
    rng = np.random.default_rng(0)
    pick = rng.choice(idx, size=min(len(idx), n_sample * 30), replace=False)
    per_stock = {}
    for ii in pick:
        per_stock.setdefault(int(jidx[ii]), []).append(int(ii))
    chosen = []
    for _, lst in per_stock.items():
        lst.sort()
        chosen.extend(lst[:2])
        if len(chosen) >= n_sample:
            break
    chosen = chosen[:n_sample]

    acc = {"flat": [], "skel": [], "exc": []}
    for ii in chosen:
        i, j = int(didx[ii]), int(jidx[ii])
        code = d.codes[j]
        p0 = float(np.exp(d.Lg[i, j]))
        act = np.array([float(np.exp(d.Lg[i + t, j])) for t in range(1, H + 1)])
        if not np.isfinite(act).all():
            continue
        s = simulate(td, code, as_of_index=i, H=H)
        if not s:
            continue
        sk = np.array([q["price"] for q in s["trend_path"]], dtype=float)[1:]
        m = min(len(sk), H)
        sk, act2 = sk[:m], act[:m]
        exc = lookup_excess(obj, float(np.log(sk[-1] / p0))) if obj else 0.0
        cal = np.array([p0 * np.exp(exc / 100.0 * (k + 1) / m) for k in range(m)])
        acc["flat"].append(float(np.mean(np.abs(p0 - act2))))
        acc["skel"].append(float(np.mean(np.abs(sk - act2))))
        acc["exc"].append(float(np.mean(np.abs(cal - act2))))
    if not acc["flat"]:
        print("没有样本")
        return
    n = len(acc["flat"])
    print(f"\n{'='*14} 中心候选（{period} H={H}，n={n}） {'='*14}")
    print(f"  {'候选':<14}{'逐期 MAE':>11}{'相对 flat':>12}")
    base = np.mean(acc["flat"])
    for k, lab in (("skel", "模型骨架"), ("exc", "骨架→校准超额"), ("flat", "平线（零漂移）")):
        v = np.mean(acc[k])
        print(f"  {lab:<14}{v:>10.2f}pt{v - base:>+11.2f}pt")
    win = "exc" if np.mean(acc["exc"]) < base else "flat"
    print(f"\n  最优：**{win}**")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--stride", type=int, default=3)
    a = ap.parse_args()
    main(a.period, a.H, a.n, a.stride)
