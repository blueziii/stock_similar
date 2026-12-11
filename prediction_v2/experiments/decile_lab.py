# -*- coding: utf-8 -*-
"""把 RankIC 换算成**可交易**的数字：十分位组的实际收益差（V3.42）。

为什么需要这一步
----------------
IC 0.18 听起来抽象。真正能用的是："按模型打分把当天全市场分成十组，
最强那组和最弱那组，未来 H 期平均收益差多少个百分点？"
这个数字才是组合能不能赚钱的直接依据，也便于判断"堆数据"值不值。

同时也给出**分组单调性**（V3.27 的验收口径）：如果十组收益基本单调，
说明模型学到的是连续信号而不是噪声。

用法：
    python -m prediction_v2.experiments.decile_lab --period w --H 26
"""
import os
import sys
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from prediction_v2.experiments.fund_lab import (  # noqa: E402
    build, prep, FUND_FIELDS, folds_by_date, load_fund)
from prediction_v2.experiments.alt_lab import (  # noqa: E402
    build_alt, load_alt, ALT_FIELDS)


def run(period="w", H=26, lag=1, folds=3):
    d, rows = build(period, H, lag=lag)
    Xf, y, i, ind = prep(rows, FUND_FIELDS)
    Xp = np.vstack([r["_xp"] for r in rows])
    Xa = build_alt(d, rows, load_alt(), load_fund())
    # 事件特征做同样的 rank + 行业去均值
    from prediction_v2.experiments.fund_lab import rank01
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
    fwd = np.array([r["fwd"] for r in rows]) * 100      # 转成 %
    print("[十分位] %s H=%d：%d 行" % (period, H, len(rows)), flush=True)

    import lightgbm as lgb
    all_p, all_y, all_t = [], [], []
    for (lo, hi) in folds_by_date(i, folds, H):
        tr = i < lo - H
        te = (i >= lo) & (i < hi)
        if tr.sum() < 3000 or te.sum() < 500:
            continue
        top, bot = y[tr] >= 0.7, y[tr] <= 0.3
        lab = np.where(top, 1.0, np.where(bot, 0.0, np.nan))
        sel = np.isfinite(y[tr]) & np.isfinite(lab)
        med = np.nanmedian(X[tr][sel], axis=0)
        Xtr = np.where(np.isfinite(X[tr][sel]), X[tr][sel], med)
        Xte = np.where(np.isfinite(X[te]), X[te], med)
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                               min_child_samples=80, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=0, n_jobs=4, verbose=-1)
        m.fit(Xtr, lab[sel])
        p = m.predict_proba(Xte)[:, 1]
        all_p.append(p)
        all_y.append(fwd[te])
        all_t.append(i[te])
    if not all_p:
        print("样本不足")
        return None
    p = np.concatenate(all_p)
    yy = np.concatenate(all_y)
    tt = np.concatenate(all_t)

    # 逐日十分位：每组当天的平均收益，再对所有日期取平均（等权，避免样本多的日子主导）
    g = np.full(p.size, -1)
    for dt in np.unique(tt):
        m = tt == dt
        if m.sum() < 100:
            continue
        q = np.quantile(p[m], np.linspace(0, 1, 11))
        q[0], q[-1] = -np.inf, np.inf
        g[m] = np.clip(np.digitize(p[m], q[1:-1]), 0, 9)
    means = []
    for k in range(10):
        vals = []
        for dt in np.unique(tt):
            m = (tt == dt) & (g == k)
            if m.sum() >= 5:
                vals.append(float(np.nanmean(yy[m])))
        means.append(float(np.mean(vals)) if vals else np.nan)
    print("  十分位组（D1 最弱 → D10 最强）未来 %d 周平均收益（%%，跨日期等权）" % H)
    for k in range(10):
        bar = "█" * max(0, int(round(means[k] * 1.5))) if np.isfinite(means[k]) else ""
        print("    D%-2d %+7.2f%%  %s" % (k + 1, means[k], bar))
    spread = means[-1] - means[0]
    mono = float(np.corrcoef(np.arange(10), means)[0, 1])
    print("  D10 − D1 = %+.2f%%　单调性（组序与收益相关）= %+.3f" % (spread, mono))

    # 逐日口径 + 按日期 bootstrap（重叠窗口 → 只有 60~80 个独立日期，必须给 CI）
    per_spread, per_long, per_mkt = {}, {}, {}
    for dt in np.unique(tt):
        m = tt == dt
        d10 = m & (g == 9)
        d1 = m & (g == 0)
        if d10.sum() < 5 or d1.sum() < 5:
            continue
        per_spread[int(dt)] = float(np.nanmean(yy[d10]) - np.nanmean(yy[d1]))
        per_mkt[int(dt)] = float(np.nanmean(yy[m]))
        per_long[int(dt)] = float(np.nanmean(yy[d10]) - np.nanmean(yy[m]))
    rng = np.random.default_rng(0)
    def boot(dic):
        v = np.array(list(dic.values()))
        if v.size < 10:
            return None
        bs = np.array([v[rng.integers(0, v.size, v.size)].mean() for _ in range(2000)])
        return dict(mean=float(v.mean()), lo=float(np.percentile(bs, 2.5)),
                    hi=float(np.percentile(bs, 97.5)),
                    p=float(np.mean(bs <= 0)), n=int(v.size))
    bs_sp = boot(per_spread)
    bs_lo = boot(per_long)
    if bs_sp:
        print("  多空（D10−D1）%+.2f%%　95%%CI [%+.2f, %+.2f]　p=%.4f　%d 个独立日期" % (
            bs_sp["mean"], bs_sp["lo"], bs_sp["hi"], bs_sp["p"], bs_sp["n"]))
    if bs_lo:
        print("  **只做多**（D10 − 同期全市场）%+.2f%%　95%%CI [%+.2f, %+.2f]　p=%.4f"
              "　← A 股做空受限，这个才是可执行口径" % (
                  bs_lo["mean"], bs_lo["lo"], bs_lo["hi"], bs_lo["p"]))
    out = dict(period=period, H=H, deciles=means, spread=spread, mono=mono, n=int(p.size),
               boot_spread=bs_sp, boot_longonly=bs_lo,
               mkt_mean=float(np.mean(list(per_mkt.values()))) if per_mkt else None)
    import json
    fp = os.path.join(ROOT, "data", "trend", "market_state", "decile_%s_H%d.json" % (period, H))
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("  写入 %s" % fp)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    a = ap.parse_args()
    run(a.period, a.H)
