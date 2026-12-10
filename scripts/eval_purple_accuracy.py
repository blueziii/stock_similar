# -*- coding: utf-8 -*-
"""当前线上紫线的真实准确性：`main`（校准中心+残差形状）vs `center` vs `medoid` vs 零漂移。

判据（与全项目一致）：
  · 逐期 MAE（每个节点与真实收盘价的平均绝对误差，百分点）
  · 终点 MAE
  · 方向命中（终点涨跌符号）
全部在**最后一个折的测试段**上算（训练只用 `didx + H ≤ 折起点`，H 期 purge）。

用法：
    python scripts/eval_purple_accuracy.py --period w --H 26 --n 40
    python scripts/eval_purple_accuracy.py --all
"""
import os
import sys
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402
from trend.dir_research import build_labels  # noqa: E402
from trend.path_sim import simulate  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402

CFG = [("w", 13, 3), ("w", 26, 3), ("w", 52, 3), ("d", 5, 10), ("d", 20, 10)]


def one(period="w", H=26, n_sample=40, stride=3, seed=0):
    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    didx, jidx = P["didx"], P["jidx"]
    ret = build_labels(td, didx, jidx, H)["_R_ex"]
    valid = np.isfinite(ret)
    fl = _folds(td, H, folds=3, stride=stride, min_hist=max(80, 2 * H))
    if not fl:
        return None
    fd = fl[-1]
    te = np.flatnonzero((didx >= fd["start"]) & (didx < fd["end"]) & valid)
    if len(te) < 100:
        return None
    rng = np.random.default_rng(seed)
    pick = rng.choice(te, size=min(len(te), n_sample * 40), replace=False)
    by_stock = {}
    for ii in pick:
        by_stock.setdefault(int(jidx[ii]), []).append(int(ii))
    chosen = []
    for _, lst in by_stock.items():
        lst.sort()
        chosen.extend(lst[:2])
        if len(chosen) >= n_sample:
            break
    chosen = chosen[:n_sample]

    acc = {k: [] for k in ("main", "center", "medoid", "zero")}
    end = {k: [] for k in ("main", "center", "medoid", "zero")}
    dir_ok = {k: [] for k in ("main", "center", "medoid")}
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
        for k, key in (("main", "main"), ("center", "center"), ("medoid", "medoid")):
            arr = s.get(key)
            if not arr or len(arr) < 2:
                continue
            p = np.array([q["price"] for q in arr], dtype=float)[1:]
            m = min(len(p), H)
            acc[k].append(float(np.mean(np.abs(p[:m] - act[:m]))))
            end[k].append(float(abs(p[m - 1] - act[m - 1])))
            dir_ok[k].append(bool((p[m - 1] > p0) == (act[m - 1] > p0)))
        m = H
        acc["zero"].append(float(np.mean(np.abs(p0 - act))))
        end["zero"].append(float(abs(p0 - act[-1])))
    n = len(acc["zero"])
    if n == 0:
        return None
    out = dict(period=period, H=H, n=n)
    for k in ("main", "center", "medoid", "zero"):
        out[k] = dict(path_mae=round(float(np.mean(acc[k])), 2),
                      end_mae=round(float(np.mean(end[k])), 2))
        if k != "zero":
            out[k]["dir"] = round(float(np.mean(dir_ok[k])) * 100, 1)
    return out


def main(periods=("w",), horizons=None, n_sample=40):
    cfgs = CFG if horizons is None and periods == ("all",) else [
        (p, h, s) for (p, h, s) in CFG if p in periods and (horizons is None or h in horizons)]
    if not cfgs:
        cfgs = CFG
    rows = []
    for p, h, st in cfgs:
        r = one(p, h, n_sample=n_sample, stride=st)
        if r:
            rows.append(r)
            print(f"  {p} H={h}: n={r['n']}　main 逐期 {r['main']['path_mae']:.2f}pt / "
                  f"终点 {r['main']['end_mae']:.2f}pt / 方向 {r['main'].get('dir')}%"
                  f"　|　零漂移 逐期 {r['zero']['path_mae']:.2f} / 终点 {r['zero']['end_mae']:.2f}",
                  flush=True)
    if not rows:
        print("没有结果")
        return
    print(f"\n{'='*22} 当前线上紫线准确性 {'='*22}")
    print(f"  {'配置':<10}{'main 逐期':>11}{'center 逐期':>13}{'medoid 逐期':>13}"
          f"{'零漂移':>9}{'main 相对':>10}{'main 终点':>10}{'零漂移终点':>11}{'方向':>8}")
    for r in rows:
        base = r["zero"]["path_mae"]
        print(f"  {r['period']} H={r['H']:<6}{r['main']['path_mae']:>11.2f}"
              f"{r['center']['path_mae']:>13.2f}{r['medoid']['path_mae']:>13.2f}"
              f"{base:>9.2f}{r['main']['path_mae']-base:>+10.2f}"
              f"{r['main']['end_mae']:>10.2f}{r['zero']['end_mae']:>11.2f}"
              f"{str(r['main'].get('dir')):>8}")
    win = sum(1 for r in rows if r["main"]["path_mae"] < r["zero"]["path_mae"])
    print(f"\n  main 逐期 MAE 优于零漂移：{win}/{len(rows)} 个配置")
    print("  注：负的'相对'= 比零漂移更准；正的= 更差")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=None)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    if a.all:
        main(periods=("all",), n_sample=a.n)
    else:
        main(periods=(a.period,), horizons=[a.H] if a.H else None, n_sample=a.n)
