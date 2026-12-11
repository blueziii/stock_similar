# -*- coding: utf-8 -*-
"""生成"同行业强弱分位"快照：给页面上每只股票一个可执行的强弱结论。

产出
----
`data/trend/strength/{period}.json`：
    as_of      快照日期（数据最后一根 K 线）
    H          13 / 26 / 52 三档
    deciles    该档位的十分位标定（每一组的已实现平均收益，%，训练段得出）
    stocks     {code: {13:{score,decile,ind_pct,exp_pct}, 26:{...}, 52:{...}}}

口径（全部因果）
----------------
  · 训练：`i < cutoff - H`（cutoff = T-1，purge H 期），标签 = 同日截面未来 H 期收益最强 30%;
  · 特征：量价 42 维 + 基本面 22 维 + 事件 16 维（全部 `<= as_of - 1 个交易日`）；
  · 打分：对**最后一根 K 线**的全部股票打分（没有未来收益也能打）；
  · 标定：训练段十分位 → 每组的已实现 H 期平均收益（这就是"同排位历史上跑赢多少"）；
  · 行业分位：同一天、同行业内按分数排位（`ind_pct`，0~100，越大越强）。

实测（V3.42，样本外）：十分位单调性 0.930/0.948/0.941；多空 D10−D1
+8.03%/+12.52%/+16.90%；只做多（D10−全市场）+2.55%/+4.25%/+5.47%，p 全部 0.0000。

用法：
    python scripts/build_strength.py                 # w / d 两个周期，三档全算
    python scripts/build_strength.py --period w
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
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData  # noqa: E402
from prediction_v2.experiments.fund_lab import (  # noqa: E402
    build, prep, rank01, FUND_FIELDS, load_fund)
from prediction_v2.experiments.alt_lab import build_alt, load_alt, ALT_FIELDS  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend", "strength")


def _model():
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, num_leaves=15,
                              min_child_samples=80, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=0, n_jobs=4, verbose=-1)


def one_horizon(period, H, lag=1):
    d, rows = build(period, H, lag=lag, include_last=True)
    if len(rows) < 5000:
        return None
    i = np.array([r["i"] for r in rows])
    T = int(d.T)
    live_i = T - 1
    train = i < live_i - H            # purge：标签不能伸到 cut 之后
    liveset = i == live_i
    if liveset.sum() < 200 or train.sum() < 3000:
        print("  H=%d：训练 %d / 当日 %d，样本不足" % (H, train.sum(), liveset.sum()))
        return None

    Xf, y, _, ind = prep(rows, FUND_FIELDS)
    Xp = np.vstack([r["_xp"] for r in rows])
    alt = load_alt()
    Xa = build_alt(d, rows, alt, load_fund()) if alt else np.zeros((len(rows), 0))
    Xa2 = np.full_like(Xa, np.nan)
    for dt in np.unique(i):
        m = i == dt
        for c in range(Xa.shape[1]):
            r0 = rank01(Xa[m, c])
            ii = ind[m]
            for g in np.unique(ii):
                mg = ii == g
                if mg.sum() >= 5:
                    r0[mg] = r0[mg] - np.nanmean(r0[mg])
                else:
                    r0[mg] = 0.0
            Xa2[m, c] = r0 + 0.5
    X = np.hstack([Xf, Xp, Xa2])

    top, bot = y >= 0.7, y <= 0.3
    lab = np.where(top, 1.0, np.where(bot, 0.0, np.nan))
    fwd_all = np.array([r["fwd"] for r in rows]) * 100

    # ---- ① 样本外十分位标定（必须是 purged 折的 OOS 预测，不能用训练段自评）----
    from prediction_v2.experiments.fund_lab import folds_by_date
    oos_p, oos_y, oos_t = [], [], []
    for (lo, hi) in folds_by_date(i, 3, H):
        tr = i < lo - H
        te = (i >= lo) & (i < hi)
        if tr.sum() < 3000 or te.sum() < 500:
            continue
        sel_f = tr & np.isfinite(lab)
        med_f = np.nanmedian(X[sel_f], axis=0)
        mf = _model()
        mf.fit(np.where(np.isfinite(X[sel_f]), X[sel_f], med_f), lab[sel_f])
        Xte = np.where(np.isfinite(X[te]), X[te], med_f)
        oos_p.append(mf.predict_proba(Xte)[:, 1])
        oos_y.append(fwd_all[te])
        oos_t.append(i[te])
    if not oos_p:
        print("  H=%d：折样本不足，跳过" % H)
        return None
    P_o = np.concatenate(oos_p)
    Y_o = np.concatenate(oos_y)
    T_o = np.concatenate(oos_t)
    g_o = np.full(P_o.size, -1)
    for dt in np.unique(T_o):
        mm = T_o == dt
        if mm.sum() < 100:
            continue
        q = np.quantile(P_o[mm], np.linspace(0, 1, 11))
        q[0], q[-1] = -np.inf, np.inf
        g_o[mm] = np.clip(np.digitize(P_o[mm], q[1:-1]), 0, 9)
    deciles = []
    for g in range(10):
        vals = []
        for dt in np.unique(T_o):
            mm = (T_o == dt) & (g_o == g)
            if mm.sum() >= 5:
                v = float(np.nanmean(Y_o[mm]))
                if np.isfinite(v):          # 当天那一行没有未来收益，跳过
                    vals.append(v)
        deciles.append(round(float(np.mean(vals)), 2) if vals else None)
    _mk = [float(np.nanmean(Y_o[T_o == dt])) for dt in np.unique(T_o)]
    _mk = [v for v in _mk if np.isfinite(v)]
    mkt = float(np.mean(_mk)) if _mk else float("nan")

    # ---- ② 用全部训练段重新训练，给"今天"打分 ----
    sel = train & np.isfinite(lab)
    med = np.nanmedian(X[sel], axis=0)
    Xtr = np.where(np.isfinite(X[sel]), X[sel], med)
    m = _model()
    m.fit(Xtr, lab[sel])
    # 今日打分的分组阈值：沿用训练段分数的十分位（保证与标定口径一致）
    p_tr = m.predict_proba(Xtr)[:, 1]
    qs = np.nanquantile(p_tr, np.linspace(0, 1, 11))
    qs[0], qs[-1] = -np.inf, np.inf
    Xlv = np.where(np.isfinite(X[liveset]), X[liveset], med)
    p_lv = m.predict_proba(Xlv)[:, 1]
    b_lv = np.clip(np.digitize(p_lv, qs[1:-1]), 0, 9)
    codes_lv = [r["code"] for r, ok in zip(rows, liveset) if ok]
    ind_lv = ind[liveset]
    pct = rank01(p_lv) * 100
    out = {}
    for n, code in enumerate(codes_lv):
        g = int(b_lv[n])
        same = ind_lv == ind_lv[n]
        ipct = float(rank01(p_lv[same])[np.flatnonzero(same) == n][0] * 100) \
            if same.sum() > 1 else float(pct[n])
        out[str(code)] = dict(score=round(float(p_lv[n]), 4), decile=g + 1,
                              ind_pct=round(ipct, 1), pct=round(float(pct[n]), 1),
                              exp_pct=deciles[g])
    return dict(as_of=str(d.dates[live_i]), horizon=H, deciles=deciles,
                mkt_mean_pct=round(mkt, 2), stocks=out,
                oos_n=int(P_o.size), calibration="样本外（purged 3 折）")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default=None)
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    for period in ([a.period] if a.period else ["w", "d"]):
        res, t0 = {}, time.time()
        for H in (13, 26, 52) if period == "w" else (20, 60):
            r = one_horizon(period, H)
            if r:
                res[str(H)] = r
                print("  %s H=%2d 就绪：%d 只，as_of %s（%.0fs）" % (
                    period, H, len(r["stocks"]), r["as_of"], time.time() - t0), flush=True)
        if res:
            fp = os.path.join(OUT, period + ".json")
            json.dump(dict(period=period, built_at=time.strftime("%Y-%m-%d %H:%M"),
                           horizons=res), open(fp, "w", encoding="utf-8"), ensure_ascii=False)
            print("写入 %s" % fp)


if __name__ == "__main__":
    main()

