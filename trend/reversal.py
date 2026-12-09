# -*- coding: utf-8 -*-
"""V2.11 P2：趋势反转预测（先把事件定义和基准发生率立起来，再谈模型）。

先定义事件，再检验"现有特征能不能提前识别"。四类事件：

  1) 顶部反转   ：前 W 期在涨（累计收益 > +0.7·σ√W），未来 H 期内从阶段高点回撤 ≥ 0.7·σ√H
  2) 底部反转   ：前 W 期在跌，未来 H 期内从阶段低点反弹 ≥ 0.7·σ√H
  3) 震荡转上涨 ：前 W 期 |收益| < 0.5·σ√W（震荡），未来 H 期上涨 ≥ 1.0·σ√H 且创 W 期新高
  4) 上涨衰减   ：前 W 期在涨，未来 H 期收益转负且幅度 ≥ 0.5·σ√H

评价：基准发生率（base rate）、PR-AUC、precision/recall@top10%、提前量（提前几期报警）。
只有 PR-AUC 稳定高于基准率、且三折同向，才算"有信息"；否则如实记录"现有特征识别不了"。

用 CPU 训练（不占显卡）。用法：
    python -m trend.reversal --period w --W 13 --H 13 --folds 3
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
from trend.path_predict import load_or_build_panel  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")


def build_events(d, didx, jidx, W, H, sig_col=0):
    """返回 {事件名: (N,) 0/1/NaN}。标签只用未来数据，特征只用 as_of 之前（面板已保证）。"""
    N = len(didx)
    T = d.T
    # 每行的 σ 必须**只用 as_of 之前的数据**：原来用全样本中位数 `np.nanmedian(|diff|)`，
    # 阈值里混进了未来波动（同一个 as_of 的标签会随数据更新而变）。
    # 这里改成"该股截至 as_of 的最近 20 期收益标准差"，用累加和向量化算。
    LK = 20
    Ns = d.Lg.shape[1]                             # 注意：N 是**面板行数**，不是股票数
    r1 = np.diff(d.Lg, axis=0)                     # (T-1, Ns)
    fin = np.isfinite(r1)
    _z = np.zeros((1, Ns))
    cs = np.vstack([_z, np.cumsum(np.where(fin, r1, 0.0), axis=0)])
    cs2 = np.vstack([_z, np.cumsum(np.where(fin, r1 ** 2, 0.0), axis=0)])
    cnt = np.vstack([_z, np.cumsum(fin.astype(np.float64), axis=0)])
    lo_i = np.maximum(0, didx - LK)
    s1 = cs[didx, jidx] - cs[lo_i, jidx]
    s2 = cs2[didx, jidx] - cs2[lo_i, jidx]
    c1 = cnt[didx, jidx] - cnt[lo_i, jidx]
    with np.errstate(invalid="ignore", divide="ignore"):
        var = s2 / np.maximum(c1, 1) - (s1 / np.maximum(c1, 1)) ** 2
    sd_row = np.sqrt(np.maximum(var, 0.0))
    sd_row = np.where((c1 >= 10) & np.isfinite(sd_row) & (sd_row > 1e-8), sd_row, np.nan)
    _fb = float(np.nanmedian(sd_row)) if np.isfinite(np.nanmedian(sd_row)) else 0.03
    sd_row = np.where(np.isfinite(sd_row), sd_row, _fb)
    sd = _fb                                       # 仅用于报告/兼容
    ev = {}
    for name in ("top_rev", "bottom_rev", "break_up", "fade"):
        ev[name] = np.full(N, np.nan)

    past = np.full(N, np.nan)
    okp = didx - W >= 0
    past[okp] = d.Lg[didx[okp], jidx[okp]] - d.Lg[didx[okp] - W, jidx[okp]]
    fut_hi = np.full(N, np.nan)
    fut_lo = np.full(N, np.nan)
    fut_end = np.full(N, np.nan)
    win_max = np.full(N, -np.inf)
    for t in range(1, H + 1):
        ok = didx + t < T
        cur = np.full(N, np.nan)
        cur[ok] = d.Lg[didx[ok] + t, jidx[ok]]
        fut_hi = np.fmax(fut_hi, cur)
        fut_lo = np.fmin(fut_lo, cur)
    okend = didx + H < T
    fut_end[okend] = d.Lg[didx[okend] + H, jidx[okend]]
    base_now = d.Lg[didx, jidx]
    # 阶段窗口内的高/低（用于"从阶段高点回撤"）
    for t in range(0, W + 1):
        ok = didx - t >= 0
        cur = np.full(N, np.nan)
        cur[ok] = d.Lg[didx[ok] - t, jidx[ok]]
        win_max = np.fmax(win_max, cur)
    win_max[~np.isfinite(win_max)] = np.nan

    su = sd_row * np.sqrt(W)
    sh = sd_row * np.sqrt(H)
    up = past > 0.7 * su
    down = past < -0.7 * su
    flat = np.abs(past) < 0.5 * su
    with np.errstate(invalid="ignore"):
        chg = fut_end - base_now
        # 顶部反转：在涨 → 未来确实转跌，且从阶段高点**回撤** ≥0.7σ√H
        # （原来写 `win_max - fut_lo`：那是"过去最高→未来最低"的整段振幅，
        #  只要未来某天低于过去高点就算数，等于没有回撤条件）
        ev["top_rev"] = np.where(up & np.isfinite(fut_end),
                                 1.0 * ((chg <= -0.3 * sh) & ((win_max - fut_end) >= 0.7 * sh)),
                                 np.nan)
        # 底部反转：在跌 → 未来确实转涨，且从当前价**反弹** ≥0.7σ√H
        # （原来写 `fut_hi - fut_lo`：那是未来 H 期的振幅，几乎恒 ≥0.7σ√H，
        #  实测 97.7% 为真 → 这个条件什么都没筛掉；应是"涨上去多少"，以当前价为起点）
        ev["bottom_rev"] = np.where(down & np.isfinite(fut_end),
                                    1.0 * ((chg >= 0.3 * sh) & ((fut_hi - base_now) >= 0.7 * sh)),
                                    np.nan)
        # 震荡转上涨：震荡 + 涨够多 + 创窗口新高
        ev["break_up"] = np.where(flat & np.isfinite(fut_end),
                                  1.0 * ((chg >= 1.0 * sh) & (fut_hi >= win_max)), np.nan)
        # 上涨衰减：在涨 + 未来转跌（不要求深回撤，衰减比反转轻）
        ev["fade"] = np.where(up & np.isfinite(fut_end),
                              1.0 * (chg <= -0.3 * sh), np.nan)
    return ev, dict(sd=float(sd), su=float(np.nanmedian(su)), sh=float(np.nanmedian(sh)),
                    su_n=int(np.isfinite(su).sum()), kind="per_row_trailing_sigma")


def run(period="w", W=13, H=13, folds=3, seed=0, n_jobs=4, rounds=120, save=True):
    t0 = time.time()
    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, max(H, 26), {"d": 10, "w": 3, "m": 1}.get(period, 3),
                            min(80, max(40, H)))
    X, didx, jidx, dates = P["X"], P["didx"], P["jidx"], P["dates"]
    ev, meta = build_events(d, didx, jidx, W, H)
    ud = sorted(set(int(x) for x in didx.tolist()))     # 用整型下标切分（dates 是字符串）
    n = len(ud)
    test_size = max(2, int(round(n / (folds + 1))))
    res = {"period": period, "W": W, "H": H, "meta": meta,
           "events": {k: dict(base=round(float(np.nanmean(v)) * 100, 1),
                              n=int(np.isfinite(v).sum()))
                      for k, v in ev.items()},
           "folds": []}
    print(f"[reversal] {period} W={W} H={H}：样本 {len(didx)} 行", flush=True)
    for k, v in ev.items():
        print(f"  事件 {k:<11} 基准发生率 {res['events'][k]['base']:.1f}%（有效 {res['events'][k]['n']} 行）", flush=True)

    import xgboost as xgb
    from sklearn.metrics import average_precision_score
    params = dict(objective="binary:logistic", eval_metric="logloss", tree_method="hist",
                  max_bin=64, eta=0.12, max_depth=5, subsample=0.9,
                  colsample_bytree=0.8, nthread=n_jobs, seed=seed, device="cpu")

    for f in range(folds):
        te_start = n - (folds - f) * test_size
        te_end = te_start + test_size
        if te_start < 5:
            continue
        te_dates = ud[te_start:te_end]
        te_m = np.isin(didx, te_dates)
        te_i = int(didx[te_m].min())
        tr = didx + H <= te_i
        row = {"fold": f + 1,
               "test_dates": [str(d.dates[te_dates[0]]), str(d.dates[te_dates[-1]])],
               "events": {}}
        for name, y in ev.items():
            s = tr & np.isfinite(y)
            if s.sum() < 20000 or len(np.unique(y[s])) < 2:
                continue
            dm = xgb.QuantileDMatrix(X[s], label=y[s], max_bin=params["max_bin"])
            bst = xgb.train(params, dm, num_boost_round=rounds)
            p = np.asarray(bst.predict(xgb.DMatrix(X[te_m])), dtype=np.float64)
            a = y[te_m]
            ok = np.isfinite(a)
            if ok.sum() < 500:
                continue
            p, a = p[ok], a[ok]
            base = float(a.mean() * 100)
            try:
                ap = float(average_precision_score(a.astype(int), p) * 100)
            except Exception:
                ap = np.nan
            k10 = max(1, int(len(p) * 0.1))
            top = np.argsort(-p)[:k10]
            prec10 = float(a[top].mean() * 100)
            rec10 = float(a[top].sum() / max(1, a.sum()) * 100)
            row["events"][name] = dict(base=round(base, 1), pr_auc=round(ap, 1),
                                       prec10=round(prec10, 1), rec10=round(rec10, 1),
                                       lift=round(prec10 - base, 1))
        res["folds"].append(row)
        print(f"\n折 {f+1}（{d.dates[te_dates[0]]} ~ {d.dates[te_dates[-1]]}）", flush=True)
        print(f"  {'事件':<11}{'基准%':>7}{'PR-AUC':>8}{'准确率@10%':>11}{'召回@10%':>10}{'提升':>7}", flush=True)
        for name, m in row["events"].items():
            print(f"  {name:<11}{m['base']:>7.1f}{m['pr_auc']:>8.1f}{m['prec10']:>11.1f}"
                  f"{m['rec10']:>10.1f}{m['lift']:>+7.1f}", flush=True)

    # 汇总：每个事件是否三折都跑赢基准
    summ = {}
    for name in ev:
        base = [fd["events"][name]["base"] for fd in res["folds"] if name in fd["events"]]
        pr = [fd["events"][name]["pr_auc"] for fd in res["folds"] if name in fd["events"]]
        lift = [fd["events"][name]["lift"] for fd in res["folds"] if name in fd["events"]]
        if not base:
            continue
        summ[name] = dict(base_mean=round(float(np.mean(base)), 1),
                          pr_auc_mean=round(float(np.mean(pr)), 1),
                          lift_mean=round(float(np.mean(lift)), 1),
                          per_fold_pr_auc=[round(float(x), 1) for x in pr],
                          all_above_base=bool(all(p > b for p, b in zip(pr, base))))
    res["summary"] = summ
    print("\n=== 汇总（PR-AUC 是否每折都高于基准率） ===", flush=True)
    for k, v in summ.items():
        flag = "有信息" if v["all_above_base"] else "不成立"
        print(f"  {k:<11} 基准 {v['base_mean']}%　PR-AUC {v['pr_auc_mean']}%"
              f"　逐折 {v['per_fold_pr_auc']}　→ {flag}", flush=True)
    if save:
        fp = os.path.join(OUT, f"reversal_{period}_W{W}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"已写入 {fp}", flush=True)
    print(f"用时 {time.time()-t0:.0f}s", flush=True)
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--W", type=int, default=13)
    ap.add_argument("--H", type=int, default=13)
    ap.add_argument("--folds", type=int, default=3)
    a = ap.parse_args()
    run(a.period, a.W, a.H, a.folds)
