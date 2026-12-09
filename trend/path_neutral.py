# -*- coding: utf-8 -*-
"""紫线的准确性改造：从"预测绝对涨跌"改成"预测截面相对强弱"。

为什么这么改（有前面几轮的实证支撑）：
  · 路径的**绝对水平**测不过随机游走（MAE Skill −14%~+4%，市场基线常常更好）；
  · 但**同日截面排序**稳定有信息（IC 0.13~0.15，t 值 4~12，三折一致）。

所以训练目标改成"当日截面去均值后的超额收益"：
    y*_k = R_k − mean_{同一天全市场}(R_k)
预测时市场漂移按 0（随机游走）处理，只保留个股相对强弱：
    R̂_k = p*_k,    价格路径 = 当前价 × exp(R̂_k)
这样做的好处是：**水平误差不再由模型承担**（RW 是已知最优的水平基线），
模型只负责它真能预测的那部分。

另外提供特征截面标准化（按日 rank），减少不同日期之间的尺度漂移。

用法：
    python -m trend.path_neutral --period w --H 26 --folds 3
    python -m trend.path_neutral --period w --H 26 --rankfeat      # 特征也按日 rank
"""
import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from trend.data import TrendData  # noqa: E402
from trend.path_model import dense_nodes, make_regressor  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")


def rank_rows(X, didx):
    """按日做截面 rank 标准化到 [0,1]（缺失保持 NaN 交给模型）。"""
    out = np.array(X, dtype=np.float32, copy=True)
    for d in np.unique(didx):
        s = didx == d
        if s.sum() < 20:
            continue
        sub = out[s]
        for c in range(sub.shape[1]):
            v = sub[:, c]
            ok = np.isfinite(v)
            if ok.sum() < 20:
                continue
            order = np.argsort(v[ok], kind="mergesort")
            r = np.empty(ok.sum(), dtype=np.float32)
            r[order] = np.linspace(0, 1, ok.sum(), dtype=np.float32)
            v2 = v.copy()
            v2[ok] = r
            sub[:, c] = v2
        out[s] = sub
    return out


def xsec_mean(y, didx):
    """每个时点的截面均值（广播回样本），只在该样本集内计算。"""
    m = np.full(len(y), np.nan)
    for d in np.unique(didx):
        s = didx == d
        v = y[s]
        v = v[np.isfinite(v)]
        if v.size >= 20:
            m[s] = float(np.mean(v))
    return m


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 20:
        return np.nan
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def xsec_ic(p, a, didx):
    ics = []
    for d in np.unique(didx):
        s = didx == d
        if s.sum() >= 30:
            v = spearman(p[s], a[s])
            if np.isfinite(v):
                ics.append(v)
    if len(ics) < 3:
        return np.nan, np.nan
    ics = np.array(ics)
    t = float(ics.mean() / (ics.std(ddof=1) / np.sqrt(len(ics)))) if ics.std(ddof=1) > 0 else np.nan
    return float(ics.mean()), t


def run(period="w", H=26, stride=3, folds=3, nodes=None, rankfeat=False,
        seed=0, n_jobs=6, save=True):
    t0 = time.time()
    td = TrendData(period)
    d = td.d
    # require_label=False：与 path_band / path_quantile 一致。原来用默认 True 会把最近 H 期
    # 行情整段丢掉（`end = T-H-1`），既浪费最新样本，也让面板无法复用落盘缓存。
    P = td.panel(H=H, stride=stride, require_label=False)
    X, didx, jidx, dates = P["X"], P["didx"], P["jidx"], P["dates"]
    if rankfeat:
        X = rank_rows(X, didx)
    nodes = list(nodes or dense_nodes(H))
    nodes = [k for k in nodes if 1 <= k <= H]
    Y, Mkt = {}, {}
    for k in nodes:
        y = np.full(len(didx), np.nan)
        ok = didx + k < d.T
        y[ok] = d.Lg[didx[ok] + k, jidx[ok]] - d.Lg[didx[ok], jidx[ok]]
        Y[k] = y
        Mkt[k] = xsec_mean(y, didx)
    ud = sorted(set(dates.tolist()))
    n = len(ud)
    test_size = max(3, int(round(n / (folds + 1))))
    res = {"period": period, "H": H, "rankfeat": bool(rankfeat), "nodes": nodes, "folds": []}
    print(f"[neutral] {period} H={H} 特征{'按日rank' if rankfeat else '原始'} 节点 {len(nodes)} 个")

    for f in range(folds):
        te_start = n - (folds - f) * test_size
        te_end = te_start + test_size
        if te_start < 6:
            continue
        te_dates = ud[te_start:te_end]
        te_m = np.isin(dates, te_dates)
        te_i = int(didx[te_m].min())
        tr = didx + H <= te_i
        if tr.sum() < 20000:
            continue
        print(f"\n折 {f+1}: 训练 {int(tr.sum())} / 测试 {int(te_m.sum())}"
              f"（{te_dates[0]} ~ {te_dates[-1]}）", flush=True)
        rows = []
        for k in nodes:
            y = Y[k]
            yneu = y - Mkt[k]
            s = tr & np.isfinite(yneu)
            if s.sum() < 20000:
                continue
            m = make_regressor(seed=seed, n_jobs=n_jobs)
            m.fit(X[s], yneu[s])
            p = m.predict(X[te_m])
            a = y[te_m]
            aneu = yneu[te_m]
            ok = np.isfinite(a) & np.isfinite(p) & np.isfinite(aneu)
            # ↑ 三列都要有效。原来只检查 a：`aneu = y - Mkt`，当某日有效样本不足 20 时
            # Mkt 是 NaN → aneu 为 NaN → `nan > 0` 是 False，与 p<=0 的 False 相等，
            # 于是这些行被**静默算成命中**，ex_hit 系统性偏高。
            if ok.sum() < 100:
                continue
            # 绝对水平：模型路径 vs 随机游走
            mae = float(np.mean(np.abs(p[ok] - a[ok])) * 100)
            rw = float(np.mean(np.abs(a[ok])) * 100)
            # 超额方向命中
            ex_hit = float(np.mean((p[ok] > 0) == (aneu[ok] > 0)) * 100)
            ic, t = xsec_ic(p, a, didx[te_m])
            rows.append(dict(node=int(k), mae=mae, rw_mae=rw, skill=1 - mae / rw if rw else np.nan,
                             ex_hit=ex_hit, ic=ic, t=t))
            print(f"    节点{k:>3} 绝对MAE {mae:5.2f}（RW {rw:5.2f}, Skill {(1-mae/rw)*100:+5.1f}%）"
                  f" 超额方向命中 {ex_hit:5.1f}%  截面IC {ic:+.3f} (t={t:.2f})", flush=True)
        res["folds"].append(dict(fold=f + 1, test_dates=[te_dates[0], te_dates[-1]], rows=rows))

    if res["folds"]:
        kmax = max(nodes)
        print(f"\n=== 汇总（节点 {kmax}）===")
        for fd in res["folds"]:
            r = [x for x in fd["rows"] if x["node"] == kmax]
            if r:
                r = r[0]
                print(f"  折 {fd['fold']}：MAE {r['mae']:.1f}（RW {r['rw_mae']:.1f}）"
                      f" 超额命中 {r['ex_hit']:.1f}% IC {r['ic']:+.3f}（t={r['t']:.2f}）")
        ic_all = [x["ic"] for fd in res["folds"] for x in fd["rows"] if np.isfinite(x["ic"])]
        ex_all = [x["ex_hit"] for fd in res["folds"] for x in fd["rows"]]
        res["summary"] = dict(ic_mean=float(np.mean(ic_all)) if ic_all else None,
                              ex_hit_mean=float(np.mean(ex_all)) if ex_all else None)
        # 空 IC 时原来会 `f"{None:+.3f}"` 直接 TypeError（整份探针在收尾一步崩掉）
        if ic_all:
            print(f"  全节点平均：IC {res['summary']['ic_mean']:+.3f}  "
                  f"超额方向命中 {res['summary']['ex_hit_mean']:.1f}%")
        else:
            print("  ⚠ 没有任何有效的截面 IC（折/节点都被跳过），不给出结论", flush=True)
            res["verdict"] = "insufficient：没有有效 IC，不能下结论"
    else:
        res["verdict"] = "insufficient：所有折都被跳过（测试起点太早或训练样本不足）"
    if save:
        tag = "rank" if rankfeat else "raw"
        fp = os.path.join(OUT, f"path_neutral_{period}_H{H}_{tag}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--rankfeat", action="store_true")
    a = ap.parse_args()
    run(a.period, a.H, a.stride, a.folds, rankfeat=a.rankfeat)
