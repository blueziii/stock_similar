# -*- coding: utf-8 -*-
"""Trend Path 的严格样本外验证：逐节点看预测误差、方向命中、截面 IC、与"随机游走"比。

口径：
  - 三折时间顺序样本外，折间 Purge（训练样本的**最远节点**标签必须在测试段开始前成熟）；
  - 每个节点单独报：MAE（log 收益 ×100 → 百分点）、方向命中、混合相关、**截面 IC**、相对随机游走的 Skill；
  - 基线：随机游走（预测 R_k = 0）与"全市场等权"（用市场自己的 R_k）。

用法：
    python -m trend.path_validate --period w --H 13 --stride 3 --folds 3
    python -m trend.path_validate --smoke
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
from trend.path_model import nodes_for, train_path_models  # noqa: E402
from trend import ENGINE_VERSION  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")


def rank(x):
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(1, len(x) + 1)
    return r


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 20:
        return np.nan
    ra, rb = rank(a[ok]), rank(b[ok])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


def xsec_ic(p, a, didx):
    """同一时点内的截面 IC，再跨时点平均（这才是选股口径）。"""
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


def build_targets(td, P, H):
    """按面板行，算出每个节点的累计 log 收益（真实值）。"""
    d = td.d
    out = {}
    for k in nodes_for(H):
        y = np.full(len(P["didx"]), np.nan)
        ok = P["didx"] + k < td.T
        idx = P["didx"][ok] + k
        y[ok] = d.Lg[idx, P["jidx"][ok]] - d.Lg[P["didx"][ok], P["jidx"][ok]]
        out[int(k)] = y
    return out


def run(period="w", H=13, stride=3, folds=3, seed=0, smoke=False, save=True, n_jobs=6, min_hist=80):
    t0 = time.time()
    td = TrendData(period)
    print(f"[{ENGINE_VERSION}] Trend Path：{period} 周期，目标 {H} 期，节点 {nodes_for(H)}")
    P = td.panel(H=H, stride=stride, min_hist=min_hist)
    X, didx, dates = P["X"], P["didx"], P["dates"]
    Y = build_targets(td, P, H)
    udates = sorted(set(dates.tolist()))
    print(f"面板 {X.shape[0]} 行 × {X.shape[1]} 特征，{len(udates)} 个时点（{udates[0]} ~ {udates[-1]}）"
          f"　构建 {time.time()-t0:.0f}s")

    n = len(udates)
    test_size = max(3, int(round(n / (folds + 1))))
    res = {"engine": ENGINE_VERSION, "period": period, "H": H, "nodes": list(nodes_for(H)),
           "stride": stride, "folds": []}
    for f in range(folds):
        te_start = n - (folds - f) * test_size
        te_end = te_start + test_size
        if te_start < 6:
            continue
        te_dates = udates[te_start:te_end]
        te_mask = np.isin(dates, te_dates)
        te_start_i = int(didx[te_mask].min())
        tr_mask = (didx + H <= te_start_i)          # 最远节点也要成熟
        if tr_mask.sum() < 20000:
            continue
        print(f"\n折 {f+1}: 训练 {int(tr_mask.sum())} 行 / 测试 {int(te_mask.sum())} 行"
              f"（测试 {te_dates[0]} ~ {te_dates[-1]}）", flush=True)
        # 训练段内部切出末尾 20% 时点做「幅度校准」子段（标签同样要成熟）
        tr_i = didx[tr_mask]
        thr = float(np.quantile(tr_i, 0.8))
        fit_mask = tr_mask & (didx < thr)
        cal_mask = tr_mask & (didx >= thr)
        models = train_path_models(X[fit_mask], {k: v[fit_mask] for k, v in Y.items()},
                                   H, seed=seed, n_jobs=n_jobs, verbose=True)
        # 幅度校准：a + b·p，用校准子段的实际值做 OLS（LightGBM 分位回归会把幅度压平）
        disp = {}
        for k, m in models.items():
            pc = m.predict(X[cal_mask]); ac = Y[k][cal_mask]
            okc = np.isfinite(ac)
            if okc.sum() > 500 and np.std(pc[okc]) > 1e-9:
                b, a0 = np.polyfit(pc[okc], ac[okc], 1)
                disp[int(k)] = (float(a0), float(b))
            else:
                disp[int(k)] = (0.0, 1.0)
        full = train_path_models(X[tr_mask], {k: v[tr_mask] for k, v in Y.items()},
                                 H, seed=seed, n_jobs=n_jobs, verbose=False)
        models = full
        fold = {"fold": f + 1, "train_rows": int(tr_mask.sum()), "test_rows": int(te_mask.sum()),
                "test_dates": [te_dates[0], te_dates[-1]], "nodes": {}}
        mkt = td.p2.mkt_lg
        print(f"    {'节点':>4}{'MAE':>8}{'RW的MAE':>9}{'Skill':>8}{'命中':>8}{'混合相关':>9}"
              f"{'截面IC':>9}{'t':>7}")
        for k in nodes_for(H):
            if k not in models:
                continue
            p_raw = models[k].predict(X[te_mask])
            a0, b0 = disp.get(int(k), (0.0, 1.0))
            p = p_raw                      # 主指标用原始输出（幅度校准实测更差，见 JSON 记录）
            a = Y[k][te_mask]
            ok = np.isfinite(a)
            mae = float(np.mean(np.abs(p[ok] - a[ok])) * 100)
            rw = float(np.mean(np.abs(a[ok])) * 100)
            skill = 1 - mae / rw if rw > 0 else np.nan
            hit = float(np.mean((p[ok] > 0) == (a[ok] > 0)) * 100)
            corr = spearman(p[ok], a[ok])
            ic, t = xsec_ic(p, a, didx[te_mask])
            # 未校准（原始输出）作为对照
            mae_raw = mae
            mae_disp = float(np.mean(np.abs((a0 + b0 * p_raw)[ok] - a[ok])) * 100)
            fold["nodes"][int(k)] = dict(mae=mae, mae_raw=mae_raw, rw_mae=rw,
                                         skill=skill, skill_raw=1 - mae_raw / rw if rw > 0 else np.nan,
                                         hit=hit, corr=corr, xic=ic, t=t,
                                         mae_disp=mae_disp, disp_cal=[a0, b0])
            print(f"    {k:>4}{mae:>8.1f}{rw:>9.1f}{skill*100:>7.1f}%{hit:>7.1f}%"
                  f"{corr:>9.3f}{ic:>9.3f}{t:>7.2f}")
        # 市场基线（全市场等权在同样节点上的收益，作为"只猜大盘"的对照）
        kmax = max(k for k in fold["nodes"])
        a_km = Y[kmax][te_mask]
        mk = np.array([(mkt[int(i + kmax)] - mkt[int(i)]) if int(i + kmax) < len(mkt) else np.nan
                       for i in didx[te_mask]])
        okm = np.isfinite(a_km) & np.isfinite(mk)
        if okm.sum() > 100:
            mae_mkt = float(np.mean(np.abs(mk[okm] - a_km[okm])) * 100)
            print(f"    市场基线（全市场同期收益）在节点 {kmax} 的 MAE {mae_mkt:.1f}pt")
            fold["market_mae_final"] = mae_mkt
        res["folds"].append(fold)

    if res["folds"]:
        print("\n=== 汇总（各折最后节点） ===")
        for fd in res["folds"]:
            kmax = max(fd["nodes"])
            n_ = fd["nodes"][kmax]
            print(f"  折 {fd['fold']}：节点 {kmax} MAE {n_['mae']:.1f}pt（RW {n_['rw_mae']:.1f}）"
                  f"　Skill {n_['skill']*100:+.1f}%　截面IC {n_['xic']:+.3f}（t={n_['t']:.2f}）")
    if save:
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, f"path_validate_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"\n结果已写入 {fp}")
    print(f"总用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=13)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--min-hist", type=int, default=80)
    a = ap.parse_args()
    if a.smoke:
        run(period="w", H=13, stride=8, folds=2, save=False, n_jobs=4)
    else:
        run(period=a.period, H=a.H, stride=a.stride, folds=a.folds, min_hist=a.min_hist)
