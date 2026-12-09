# -*- coding: utf-8 -*-
"""紫线的"残差幅度"到底该多大？——把 λ 扫一遍，量出「终点误差 ↔ 形态真实度」的曲线。

同一批样本外样本上同时算：
  零漂移  ：终点 = 今收（不涨不跌），形态 = 一条平线
  λ=1.00  ：现在线上跑的设置
  λ<1     ：残差按比例缩小（更平、终点更靠近今收）
  λ>1     ：更起伏

两个指标：
  · 终点 MAE（pt）：|预测终点价 − 实际终点价| 的平均 —— 准不准
  · 形态距离：|实现波动 − 真实波动|、|最大回撤 − 真实|、|AC(1) − 真实|、|AC(|r|) − 真实| —— 像不像

结论只用于拍板，不改线上默认值。

用法：
    python -m trend.path_sim_tune --period w --H 26 --dates 12 --stocks 30
"""
import argparse
import io
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from trend.data import TrendData  # noqa: E402
from trend.path_sim import simulate  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")
LAMBDAS = (0.0, 0.25, 0.5, 0.75, 1.0)


def _stats(p):
    p = np.asarray(p, dtype=float)
    if len(p) < 3 or not np.all(np.isfinite(p)):
        return None
    r = np.diff(np.log(p))
    peak = np.maximum.accumulate(p)
    ac1 = float(np.corrcoef(r[:-1], r[1:])[0, 1]) if len(r) > 3 and r[:-1].std() > 1e-12 else 0.0
    a = np.abs(r)
    acr = float(np.corrcoef(a[:-1], a[1:])[0, 1]) if len(a) > 3 and a[:-1].std() > 1e-12 else 0.0
    return dict(vol=float(np.std(r) * 100), mdd=float(np.min(p / peak - 1) * 100),
                ac1=ac1, acr=acr)


def run(period="w", H=26, n_dates=12, n_stocks=30, seed=0, save=True):
    t0 = time.time()
    td = TrendData(period)
    d = td.d
    codes = [c for c in d.codes]
    rng = np.random.default_rng(seed)
    # 取样本外时点：留出最后 H 格保证标签成熟。
    # lo 原来硬编码 120：月线 T=96、H=12 时 hi=83 < lo=120，linspace 从 120 递减到 83，
    # 绝大多数时点被 `i+H >= d.T` 静默丢掉（12 个只剩 1 个），脚本照旧打印一张表。
    lo_req = {"d": 120, "w": 60, "m": 6}.get(d.period, 60)
    hi = d.T - H - 1
    lo = max(1, min(lo_req, hi - 1))
    dates = np.unique(np.linspace(lo, hi, n_dates).astype(int))
    pick = rng.choice(len(codes), size=min(n_stocks, len(codes)), replace=False)
    sel = [codes[i] for i in pick]

    rows = []
    for i in dates:
        for code in sel:
            j = int(d.idx[code])
            ok = np.where(np.isfinite(d.Lg[:, j]))[0]
            if not len(ok) or i not in ok or i + H >= d.T:
                continue
            act_p = d.Lg[i + 1:i + H + 1, j]
            if not np.all(np.isfinite(act_p)):
                continue
            p0 = float(np.exp(d.Lg[i, j]))
            act = np.exp(act_p)
            st_act = _stats(np.r_[p0, act])
            if st_act is None:
                continue
            rec = dict(date=str(d.dates[i]), code=code, p0=p0,
                       act_end=float(act[-1]), **{("act_" + k): v for k, v in st_act.items()},
                       act_term=float(act[-1]))
            rec["zero_end"] = p0
            for lam in LAMBDAS:
                sim = simulate(td, code, as_of_index=int(i), H=H, n_paths=120, resid_scale=lam)
                if not sim:
                    break
                path = [q["price"] for q in sim["medoid"]]
                s2 = _stats(path)
                if s2 is None:
                    break
                rec["l%.2f_end" % lam] = float(path[-1])
                for k, v in s2.items():
                    rec["l%.2f_%s" % (lam, k)] = v
            else:
                rows.append(rec)
    print(f"有效样本 {len(rows)}，用时 {time.time()-t0:.0f}s", flush=True)

    def mae(key):
        # 用**占起点价的百分比**而不是绝对价差：绝对价差的单位是"元"，
        # 等于按股价水平加权（100 元的股票同样 10% 误差贡献 10 个"点"，10 元的只贡献 1 个），
        # 而同一张表里的形态距离（vol/mdd）是百分比，两者根本不可比。
        # 原来这张表的"终点MAE(pt)"其实是元，却被当成百分点读。
        v = np.array([abs(r[key] / r["p0"] - 1.0) * 100.0 for r in rows if key in r], dtype=float)
        return float(np.mean(v)), float(np.median(v)), int(v.size)

    res = {"period": period, "H": H, "n": len(rows), "lambdas": list(LAMBDAS)}
    tab = []
    z_mae = mae("zero_end")
    tab.append(("零漂移（λ=0 且无骨架）", z_mae, None))
    for lam in LAMBDAS:
        m = mae("l%.2f_end" % lam)
        dist = {}
        for k in ("vol", "mdd", "ac1", "acr"):
            a = np.array([r["l%.2f_%s" % (lam, k)] for r in rows], dtype=float)
            b = np.array([r["act_" + k] for r in rows], dtype=float)
            dist[k] = float(np.mean(np.abs(a - b)))
        tab.append((f"λ={lam:.2f}", m, dist))
        res[f"lambda_{lam}"] = dict(end_mae_mean=m[0], end_mae_median=m[1],
                                    shape_distance=dist, shape_sum=float(sum(dist.values())))
    res["zero_drift"] = dict(end_mae_mean=z_mae[0], end_mae_median=z_mae[1])
    res["shape_actual_mean"] = {k: float(np.mean([r["act_" + k] for r in rows]))
                                for k in ("vol", "mdd", "ac1", "acr")}

    print(f"\n{'设置':28s} {'终点MAE(占起点%)':>14s} {'形态距离(波动/回撤/AC1/AC|r|)':>34s}")
    print(f"{'零漂移（不涨不跌）':26s} {z_mae[0]:12.2f}  {'—':>32s}")
    for nm, m, dist in tab[1:]:
        if dist is None:
            continue
        print(f"{nm:28s} {m[0]:12.2f}  {dist['vol']:7.2f} / {dist['mdd']:6.2f} / "
              f"{dist['ac1']:.3f} / {dist['acr']:.3f}　（合计 {sum(dist.values()):6.2f}）")
    a = res["shape_actual_mean"]
    print(f"\n真实走势均值：波动 {a['vol']:.2f}% / 回撤 {a['mdd']:.2f}% / AC1 {a['ac1']:+.3f} / AC|r| {a['acr']:+.3f}")
    if save:
        fp = os.path.join(OUT, f"path_sim_tune_{period}_H{H}.json")
        with io.open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"已写入 {fp}")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--dates", type=int, default=12)
    ap.add_argument("--stocks", type=int, default=30)
    a = ap.parse_args()
    run(a.period, a.H, a.dates, a.stocks)
