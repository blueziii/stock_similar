# -*- coding: utf-8 -*-
"""用基本面信号去预测**价格路径**：能不能比"平线"更准？（V3.40）

背景
----
V3.39 证明：加入季度财务指标后，横截面 RankIC 从 0.1071 提到 0.1594（周线 52 周，
每一折都更好、显著）。但那是"谁比谁强"，不是"价格到多少"。用户要的是**价格质变**，
所以这一节把新信号真的接到价格路径上，用和紫线同一套 MAE 验收。

做法
----
1. 每个折：用训练段（purged）训练 F+P 模型（价格 42 维 + 基本面 22 维），给检验段打分；
2. 在**训练段**把分数按十分位分箱，算每箱的**已实现 H 期平均对数收益**（不偷看检验段）；
3. 检验段的路径中心 = 起点价 × exp(该箱平均收益 × k/H)，外面可按需要加形态；
4. 用逐期 MAE 对比三个基准：
       B  零漂移（平线，项目一贯的基准）
       M  市场腿（同时点全市场平均，作为"只靠大盘"的参照）
       F  本节：基本面条件漂移
5. **选择性预测**：既然平均信号弱，那就只在"模型最有把握"的样本上给路径
   （按 |条件收益| 排序取前 20% / 33%），看那部分能不能稳定赢 B。
   这是"价格预测"在实务上唯一可能成立的形式：不是每只都猜，而是知道什么时候敢说。

理论标尺（为什么"质变"很难）
--------------------------
若路径收益与预测的相关系数为 IC，则逐期 MAE 的相对改善约为 `1 − √(1 − IC²) ≈ IC²/2`。
  IC=0.16 → 改善 1.3%；IC=0.23 → 2.6%；IC=0.30 → 4.4%；**IC=0.50 才有 12%**。
周线 26 / 52 周的价格波动 σ≈17% / 23%，所以：
  改善 1.3% ≈ 0.22pt，2.6% ≈ 0.45pt，12% ≈ 2.1pt（这才叫质变）。
本节就是把这个标尺**实测一遍**：拿现有最好的信号，看它到底能兑现几分。

用法：
    python -m prediction_v2.experiments.fund_price_path --period w --H 26
"""
import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from prediction_v2.experiments.fund_lab import (build, prep, FUND_FIELDS,  # noqa: E402
                                                folds_by_date, boot_diff)


def _model():
    import lightgbm as lgb
    return lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                              min_child_samples=80, subsample=0.8, subsample_freq=1,
                              colsample_bytree=0.8, random_state=0, n_jobs=4, verbose=-1)


def run(period="w", H=26, lag=1, folds=3, selective=(0.2, 0.33)):
    d, rows = build(period, H, lag=lag)
    if len(rows) < 5000:
        print("样本不足 %d" % len(rows))
        return None
    Xf, y, i, ind = prep(rows, FUND_FIELDS)
    Xp = np.vstack([r["_xp"] for r in rows])
    X = np.hstack([Xf, Xp])
    fwd = np.array([r["fwd"] for r in rows])          # H 期对数收益
    jj = np.array([r["j"] for r in rows])
    print("[价格路径] %s H=%d lag=%d：%d 行 / %d 只 / %d 日期" % (
        period, H, lag, len(rows), len(set(r["code"] for r in rows)), len(set(i))), flush=True)

    # 真实价格路径（相对起点）+ 零漂移基准
    Lg = np.asarray(d.Lg, dtype=np.float64)
    ks = np.arange(1, H + 1)
    per_date = {k: {} for k in ["B", "M", "F"]}
    for tag in ("B", "M", "F"):
        for s in selective:
            per_date["%s|sel%.0f" % (tag, s * 100)] = {}
    recs = []
    for (lo, hi) in folds_by_date(i, folds, H):
        tr = i < lo - H          # purge
        te = (i >= lo) & (i < hi)
        if tr.sum() < 3000 or te.sum() < 500:
            continue
        # 训练 F+P
        top, bot = y[tr] >= 0.7, y[tr] <= 0.3
        lab = np.where(top, 1.0, np.where(bot, 0.0, np.nan))
        sel = np.isfinite(y[tr]) & np.isfinite(lab)
        med = np.nanmedian(X[tr][sel], axis=0)
        Xtr = np.where(np.isfinite(X[tr][sel]), X[tr][sel], med)
        Xte = np.where(np.isfinite(X[te]), X[te], med)
        m = _model()
        m.fit(Xtr, lab[sel])
        score = m.predict_proba(Xte)[:, 1]
        # 训练段：分数十分位 → 平均已实现 H 期收益（只用训练段，不偷看）
        str_ = m.predict_proba(Xtr)[:, 1]
        qs = np.nanquantile(str_, np.linspace(0, 1, 11))
        qs[0], qs[-1] = -np.inf, np.inf
        bin_tr = np.clip(np.digitize(str_, qs[1:-1]), 0, 9)
        exp_tr = np.array([np.nanmean(fwd[tr][sel][bin_tr == g])
                           if np.isfinite(fwd[tr][sel][bin_tr == g]).sum() >= 20 else 0.0
                           for g in range(10)])
        bin_te = np.clip(np.digitize(score, qs[1:-1]), 0, 9)
        exp_te = exp_tr[bin_te]
        # 市场腿（同时点全市场平均 H 期收益），只作参照
        mkt = {}
        for dt in np.unique(i[te]):
            mm = (i == dt)
            mkt[int(dt)] = float(np.nanmean(fwd[mm]))
        for n, r in enumerate(np.flatnonzero(te)):
            j, t = int(jj[r]), int(i[r])
            if not np.isfinite(Lg[t, j]):
                continue
            act = Lg[t + ks, j] - Lg[t, j]
            if not np.isfinite(act).all():
                continue
            recs.append(dict(t=t, act=act, f=float(exp_te[n]), m=float(mkt.get(t, 0.0))))
    if len(recs) < 2000:
        print("可用样本不足 %d" % len(recs))
        return None

    def mae(pred_paths, keys):
        out = {}
        for dt in np.unique([r["t"] for r in recs]):
            vals = []
            for r in recs:
                if r["t"] != dt:
                    continue
                p0 = 0.0
                base = r["act"]
                vals.append(float(np.mean(np.abs(pred_paths(r) - base)) * 100))
            if vals:
                out[int(dt)] = float(np.mean(vals))
        return out

    zero = lambda r: np.zeros(H)                       # noqa: E731
    mk = lambda r: r["m"] * ks / H                     # noqa: E731
    fu = lambda r: r["f"] * ks / H                     # noqa: E731
    ic = float(np.corrcoef([r["f"] for r in recs], [r["act"][-1] for r in recs])[0, 1])
    print("  条件收益 vs 实际终点收益 的相关系数 IC ≈ %.4f（全样本）" % ic, flush=True)

    res = {}
    b = mae(zero, None)
    for tag, fn in (("B 零漂移", zero), ("M 市场腿", mk), ("F 基本面条件漂移", fu)):
        e = mae(fn, None)
        res[tag] = dict(mae=round(float(np.mean(list(e.values()))), 3), per_date=e)
        print("  %-16s 逐期 MAE %.2f pt" % (tag, res[tag]["mae"]), flush=True)
    for tag in ("M 市场腿", "F 基本面条件漂移"):
        bt = boot_diff(b, res[tag]["per_date"])
        if bt:
            res[tag]["vs_B"] = bt
            print("  %s 减 B：%+.2f pt  CI [%+.2f, %+.2f]  p=%.3f（%d 个日期）" % (
                tag, bt["mean"], bt["lo"], bt["hi"], bt["p"], bt["n_dates"]), flush=True)

    # 选择性预测：只在 |条件收益| 最大的那部分样本上给路径
    af = np.abs(np.array([r["f"] for r in recs]))
    for s in selective:
        thr = np.quantile(af, 1 - s)
        keep = set(np.flatnonzero(af >= thr).tolist())
        sel_recs = [r for n, r in enumerate(recs) if n in keep]
        if len(sel_recs) < 300:
            continue
        mB = np.mean([np.mean(np.abs(zero(r) - r["act"])) * 100 for r in sel_recs])
        mF = np.mean([np.mean(np.abs(fu(r) - r["act"])) * 100 for r in sel_recs])
        # 按日期配对
        pb, pf = {}, {}
        for r in sel_recs:
            pb.setdefault(r["t"], []).append(np.mean(np.abs(zero(r) - r["act"])) * 100)
            pf.setdefault(r["t"], []).append(np.mean(np.abs(fu(r) - r["act"])) * 100)
        pb = {k: float(np.mean(v)) for k, v in pb.items()}
        pf = {k: float(np.mean(v)) for k, v in pf.items()}
        bt = boot_diff(pb, pf)
        print("  选择性前 %2.0f%%（n=%d）：B %.2f  F %.2f  → 差 %+.2f pt  CI [%+.2f, %+.2f] p=%.3f" % (
            s * 100, len(sel_recs), mB, mF, (mF - mB), bt["lo"], bt["hi"], bt["p"]), flush=True)
        res["sel%.0f" % (s * 100)] = dict(n=len(sel_recs), B=round(float(mB), 3),
                                          F=round(float(mF), 3), vs_B=bt)

    # 理论标尺
    for name, v in (("IC=0.16", 0.16), ("IC=0.23", 0.23), ("IC=0.30", 0.30), ("IC=0.50", 0.50)):
        print("  标尺 %s → 逐期 MAE 理论改善 %.1f%%" % (name, (1 - np.sqrt(1 - v ** 2)) * 100))
    out = dict(period=period, H=H, lag=lag, n=len(recs), ic=ic,
               result={k: {kk: vv for kk, vv in v.items() if kk != "per_date"}
                       for k, v in res.items()},
               produced_at=time.strftime("%Y-%m-%d %H:%M"))
    os.makedirs(os.path.join(ROOT, "data", "trend", "market_state"), exist_ok=True)
    fp = os.path.join(ROOT, "data", "trend", "market_state",
                      "fund_price_%s_H%d.json" % (period, H))
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("  写入 %s" % fp)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--lag", type=int, default=1)
    a = ap.parse_args()
    run(a.period, a.H, a.lag)
