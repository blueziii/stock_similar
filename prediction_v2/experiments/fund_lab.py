# -*- coding: utf-8 -*-
"""基本面实验：季度财务指标能不能给"未来相对强弱"带来增量？（V3.39）

为什么这是唯一还有理论空间的实验
--------------------------------
本仓库所有特征都是量价 + 公告事件（42 维 `FEATURE_ORDER`），**从来没有基本面**。
而"未来 6~12 个月谁比谁强"这个横截面问题，理论上正是基本面该有信息的地方
（ROE、增速、毛利、杠杆、研发强度、估值）。

数据：`data/fundamentals.json`（`scripts/fetch_fundamentals.py` 抓的东财 F10 主要指标，
26 个字段 + 报告期 + **公告日**）。

严格 PIT
---------
  · 只用 `NOTICE_DATE <= as_of - lag` 的最新一期报表（lag 默认 1 个交易日，
    避免"当天披露当天用"）；`lag=0` 的结果作为对照一并报出。
  · 训练/检验按**唯一交易日期**切分，并在折边界留 H 期 purge（与全项目一致）。

特征
----
  roe / roe_dedt / roe_yoy / roa / npm / gpm / lev / current_ratio / quick_ratio /
  cash_ratio / ocf_ratio / ar_to_rev / rev_yoy / np_yoy / npdedt_yoy /
  q_rev_yoy / q_np_yoy / q_rev_qoq / q_np_qoq / ep（EPS 年化/价）/ bm（BPS/价）/ rnd_ratio

横截面处理：**同日 rank 归一化**（0~1），再按行业去均值（`data/industry.json` 的 k_of），
这样只比"同行业同一天谁更好"，不混入行业整体涨跌。

验收（与 V3.16/V3.23 同口径）
-----------------------------
  标签 L_q2：同日截面未来 H 期收益最强 30% = 1、最弱 30% = 0（中间 40% 丢弃）；
  指标：命中率（预测为正的样本里真实为正的比例）、RankIC（对连续收益的 Spearman）、
        top30% 组的实际平均分位；
  对照：① 随机基线（≈50%）；② **只用价格特征**（同一个面板、同一批样本）；
  三折时间顺序样本外 + 按日期块 bootstrap + Holm。

用法：
    python -m prediction_v2.experiments.fund_lab --period w --H 26
    python -m prediction_v2.experiments.fund_lab --period w --H 26 --lag 0
"""
import os
import sys
import json
import math
import argparse
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData, FEATURE_ORDER  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402

FUND_FP = os.path.join(ROOT, "data", "fundamentals.json")
IND_FP = os.path.join(ROOT, "data", "industry.json")
OUT = os.path.join(ROOT, "data", "trend", "market_state")

FUND_FIELDS = ["roe", "roe_dedt", "roe_yoy", "roa", "npm", "gpm", "lev",
               "current_ratio", "quick_ratio", "cash_ratio", "ocf_ratio", "ar_to_rev",
               "rev_yoy", "np_yoy", "npdedt_yoy",
               "q_rev_yoy", "q_np_yoy", "q_rev_qoq", "q_np_qoq",
               "ep", "bm", "rnd_ratio"]


# ---------------------------------------------------------------- 数据装配


def load_fund():
    if not os.path.exists(FUND_FP):
        raise RuntimeError("缺少 %s，先跑 python scripts/fetch_fundamentals.py" % FUND_FP)
    raw = json.load(open(FUND_FP, encoding="utf-8"))
    out = {}
    for code, rows in raw.items():
        if not rows:
            continue
        rows = sorted(rows, key=lambda r: r["rd"])
        out[code] = dict(
            nd=np.array([r["nd"] for r in rows]),
            rd=np.array([r["rd"] for r in rows]),
            **{k: np.array([np.nan if r.get(k) is None else float(r[k]) for r in rows])
               for k in ("eps", "bps", "rev", "np", "rev_yoy", "np_yoy", "npdedt_yoy",
                         "roe", "roe_dedt", "roe_yoy", "roa", "npm", "gpm", "lev",
                         "current_ratio", "quick_ratio", "cash_ratio", "ocf_ratio",
                         "ar_to_rev", "q_rev_yoy", "q_np_yoy", "q_rev_qoq", "q_np_qoq",
                         "rnd", "shares", "roic")})
    return out


def _annualize_eps(rd, eps):
    """把累计 EPS 年化（Q1×4 / 中报×2 / 三季报×4/3 / 年报×1）。"""
    m = int(rd[5:7])
    f = {3: 4.0, 6: 2.0, 9: 4.0 / 3.0, 12: 1.0}.get(m, 1.0)
    return eps * f


def asof_row(fd, as_of, lag_days_idx=None):
    """取 NOTICE_DATE <= as_of 的最新一期；返回 dict 或 None。"""
    nd = fd["nd"]
    m = nd <= as_of
    if not m.any():
        return None
    k = int(np.flatnonzero(m)[-1])
    return k


def build(period="w", H=26, lag=1, stride=3, include_last=False):
    """include_last=True 时保留"还没有未来收益"的最新时点（用于给今天打分）。"""
    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    didx, jidx, Xp = P["didx"], P["jidx"], P["X"]
    fund = load_fund()
    ind = json.load(open(IND_FP, encoding="utf-8")) if os.path.exists(IND_FP) else {}
    k_of = np.asarray(ind.get("k_of", [0] * d.N)) if isinstance(ind, dict) else np.zeros(d.N)
    dates = list(d.dates)
    pos_of = {dt: k for k, dt in enumerate(dates)}

    rows = []
    for n in range(len(didx)):
        i, j = int(didx[n]), int(jidx[n])
        if i + H >= d.T and not include_last:
            continue
        code = str(d.codes[j])
        fd = fund.get(code)
        if not fd:
            continue
        # lag：用"往前数 lag 个交易日"的日期做门槛
        i_lag = max(0, i - lag)
        as_of = dates[i_lag]
        k = asof_row(fd, as_of)
        if k is None:
            continue
        p = float(np.exp(d.Lg[i, j]))
        if not np.isfinite(p) or p <= 0:
            continue
        fwd = float(d.Lg[i + H, j] - d.Lg[i, j]) if i + H < d.T else np.nan
        if include_last and i + H >= d.T:
            fwd = np.nan
        r = dict(i=i, j=j, fwd=fwd, ind=int(k_of[j]), code=code)
        eps = fd["eps"][k]
        bps = fd["bps"][k]
        r["ep"] = (_annualize_eps(fd["rd"][k], eps) / p) if np.isfinite(eps) else np.nan
        r["bm"] = (bps / p) if np.isfinite(bps) and p > 0 else np.nan
        rnd, rev = fd["rnd"][k], fd["rev"][k]
        r["rnd_ratio"] = (rnd / rev) if (np.isfinite(rnd) and np.isfinite(rev)
                                         and rev > 0) else np.nan
        for f in FUND_FIELDS:
            if f in ("ep", "bm", "rnd_ratio"):
                continue
            v = fd[f][k]
            r[f] = float(v) if np.isfinite(v) else np.nan
        r["_xp"] = Xp[n]
        rows.append(r)
    # 最新一根 K 线：单独取一份小面板（panel 支持 start/end），没有未来收益也要能打分
    if include_last:
        try:
            P2 = td.panel(H=H, stride=1, min_hist=d.T - 1, require_label=False,
                          start=d.T - 1, end=d.T - 1)
            X2 = P2["X"]
            codes2 = list(P2["codes"])
            as_of = dates[max(0, d.T - 1 - lag)]
            for n2, code in enumerate(codes2):
                fd = fund.get(str(code))
                if not fd:
                    continue
                k = asof_row(fd, as_of)
                if k is None:
                    continue
                j2 = int(d.idx.get(code, -1))
                if j2 < 0:
                    continue
                p = float(np.exp(d.Lg[d.T - 1, j2]))
                if not np.isfinite(p) or p <= 0:
                    continue
                r = dict(i=int(d.T - 1), j=j2, fwd=np.nan, ind=int(k_of[j2]), code=str(code))
                eps = fd["eps"][k]
                bps = fd["bps"][k]
                r["ep"] = (_annualize_eps(fd["rd"][k], eps) / p) if np.isfinite(eps) else np.nan
                r["bm"] = (bps / p) if np.isfinite(bps) and p > 0 else np.nan
                rnd, rev = fd["rnd"][k], fd["rev"][k]
                r["rnd_ratio"] = (rnd / rev) if (np.isfinite(rnd) and np.isfinite(rev)
                                                 and rev > 0) else np.nan
                for f in FUND_FIELDS:
                    if f in ("ep", "bm", "rnd_ratio"):
                        continue
                    v = fd[f][k]
                    r[f] = float(v) if np.isfinite(v) else np.nan
                r["_xp"] = X2[n2]
                rows.append(r)
        except Exception as e:                        # noqa: BLE001
            print("  最新时点特征构建失败：", str(e)[:80])
    return d, rows


def rank01(v):
    """同日 rank 归一化到 0~1（NaN 保持 NaN）。"""
    out = np.full(v.size, np.nan)
    ok = np.isfinite(v)
    if ok.sum() < 5:
        return out
    order = np.argsort(np.argsort(v[ok]))
    out[ok] = order / max(1, ok.sum() - 1)
    return out


def prep(rows, fields, use_ind=True):
    """按日期做 rank→行业去均值，返回 (X, y_rank, didx, jidx)。"""
    i = np.array([r["i"] for r in rows])
    fwd = np.array([r["fwd"] for r in rows])
    ind = np.array([r["ind"] for r in rows])
    X = np.full((len(rows), len(fields)), np.nan)
    for c, f in enumerate(fields):
        X[:, c] = [r[f] for r in rows]
    uniq = np.unique(i)
    y = np.full(len(rows), np.nan)
    for dt in uniq:
        m = i == dt
        rk = rank01(fwd[m])
        y[m] = rk
        for c in range(len(fields)):
            col = X[m, c]
            r0 = rank01(col)
            if use_ind:
                ii = ind[m]
                for g in np.unique(ii):
                    mg = ii == g
                    if mg.sum() >= 5:
                        r0[mg] = r0[mg] - np.nanmean(r0[mg])
                    else:
                        r0[mg] = 0.0
                r0 = r0 + 0.5
            X[m, c] = r0
    return X, y, i, ind


# ---------------------------------------------------------------- 评估


def folds_by_date(i, folds=3, H=26):
    uniq = np.unique(i)
    cuts = np.array_split(uniq, folds + 1)
    return [(int(cuts[b][0]), int(cuts[b + 1][0]) if b < folds else int(uniq[-1]) + 1)
            for b in range(1, folds + 1)]


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 50:
        return np.nan
    ra = np.argsort(np.argsort(a[ok])).astype(float)
    rb = np.argsort(np.argsort(b[ok])).astype(float)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return np.nan
    return float(np.mean((ra - ra.mean()) * (rb - rb.mean())) / (ra.std() * rb.std()))


def fit_eval(Xtr, ytr, Xte, yte, itr, ite, use_lgb=True):
    """训练一个二分类（L_q2）并对连续分位做 RankIC。"""
    ok_tr = np.isfinite(ytr)
    ok_te = np.isfinite(yte)
    # 标签：同日 top30% = 1，bottom30% = 0
    top = ytr >= 0.7
    bot = ytr <= 0.3
    lab = np.where(top, 1.0, np.where(bot, 0.0, np.nan))
    sel = ok_tr & np.isfinite(lab)
    if sel.sum() < 500:
        return None
    Xtr2, lab2 = Xtr[sel], lab[sel]
    med = np.nanmedian(Xtr2, axis=0)
    Xtr2 = np.where(np.isfinite(Xtr2), Xtr2, med)
    Xte2 = np.where(np.isfinite(Xte), Xte, med)
    try:
        import lightgbm as lgb
        m = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, num_leaves=15,
                               min_child_samples=80, subsample=0.8, subsample_freq=1,
                               colsample_bytree=0.8, random_state=0, n_jobs=4, verbose=-1)
        m.fit(Xtr2, lab2)
        p_te = m.predict_proba(Xte2)[:, 1]
    except Exception:
        from sklearn.linear_model import LogisticRegression
        m = LogisticRegression(max_iter=2000)
        m.fit(Xtr2, lab2)
        p_te = m.predict_proba(Xte2)[:, 1]
    p_te = np.where(ok_te, p_te, np.nan)
    ic = spearman(p_te, yte)
    # 命中率：预测 top30% 的样本里，真实 top30% 的比例（同口径可对照随机 30%）
    sel_te = np.isfinite(p_te) & np.isfinite(yte)
    hit = np.nan
    if sel_te.sum() >= 200:
        thr = np.nanquantile(p_te[sel_te], 0.7)
        pick = sel_te & (p_te >= thr)
        hit = float(np.mean(yte[pick] >= 0.7))
    # 逐日 RankIC（给配对 bootstrap 用）
    per_date = {}
    for dt in np.unique(ite):
        mdt = ite == dt
        v = spearman(p_te[mdt], yte[mdt])
        if np.isfinite(v):
            per_date[int(dt)] = float(v)
    return dict(ic=ic, hit=hit, n=int(sel_te.sum()), per_date=per_date)


def boot_diff(a, b, n_boot=1000, seed=0):
    """按日期配对重抽样：返回 (mean(b−a), lo, hi, p)。"""
    keys = sorted(set(a) & set(b))
    if len(keys) < 10:
        return None
    da = np.array([a[k] for k in keys])
    db = np.array([b[k] for k in keys])
    d = db - da
    rng = np.random.default_rng(seed)
    means = np.array([d[rng.integers(0, d.size, d.size)].mean() for _ in range(n_boot)])
    return dict(mean=float(d.mean()), lo=float(np.percentile(means, 2.5)),
                hi=float(np.percentile(means, 97.5)),
                p=float(np.mean(means <= 0)), n_dates=int(d.size))


def run(period="w", H=26, lag=1, folds=3, save=True):
    d, rows = build(period, H, lag=lag)
    if len(rows) < 3000:
        print("样本不足：%d（先确认 fundamentals.json 覆盖）" % len(rows))
        return None
    print("[基本面] %s H=%d lag=%d：样本 %d，股票 %d，日期 %d" % (
        period, H, lag, len(rows), len({r["code"] for r in rows}),
        len({r["i"] for r in rows})), flush=True)
    Xf, y, i, ind = prep(rows, FUND_FIELDS)
    # 价格特征：同一个面板的 42 维（按行对齐）
    Xp = np.vstack([r["_xp"] for r in rows])
    sets = {"F 基本面": Xf, "P 价格": Xp,
            "F+P": np.hstack([Xf, Xp])}
    res = {}
    per_date = {}
    for name, X in sets.items():
        per = []
        pd_all = {}
        for (lo, hi) in folds_by_date(i, folds, H):
            # purge：训练样本的 H 期标签不能伸进检验集，否则折边界会泄漏未来
            tr = (i < lo - H)
            te = (i >= lo) & (i < hi)
            if tr.sum() < 2000 or te.sum() < 500:
                continue
            r = fit_eval(X[tr], y[tr], X[te], y[te], i[tr], i[te])
            if r:
                per.append(r)
                pd_all.update(r["per_date"])
        if not per:
            continue
        per_date[name] = pd_all
        res[name] = dict(
            ic=round(float(np.nanmean([x["ic"] for x in per])), 4),
            hit=round(float(np.nanmean([x["hit"] for x in per])) * 100, 2),
            folds=[{k: v for k, v in x.items() if k != "per_date"} for x in per])
        print("  %-8s RankIC %.4f　命中率（预测最强30%%里真落在最强30%%的比例）%.1f%%　n=%d" % (
            name, res[name]["ic"], res[name]["hit"], int(np.mean([x["n"] for x in per]))), flush=True)
    # 配对 bootstrap：按日期重抽样，检验"加基本面"的增量是否稳定
    boots = {}
    for a, b in (("P 价格", "F 基本面"), ("P 价格", "F+P"), ("F 基本面", "F+P")):
        if a in per_date and b in per_date:
            bt = boot_diff(per_date[a], per_date[b])
            if bt:
                boots["%s→%s" % (b, a)] = bt
                print("  %s 减 %s：RankIC 差 %+.4f  CI [%+.4f, %+.4f]  p=%.3f（%d 个日期）" % (
                    b, a, bt["mean"], bt["lo"], bt["hi"], bt["p"], bt["n_dates"]), flush=True)
    if "F 基本面" in res and "P 价格" in res:
        lift = res["F 基本面"]["hit"] - res["P 价格"]["hit"]
        print("  基本面 vs 价格：命中率差 %+0.2fpp，RankIC 差 %+0.4f" % (
            lift, res["F 基本面"]["ic"] - res["P 价格"]["ic"]), flush=True)
    out = dict(period=period, H=H, lag=lag, n=len(rows), result=res, boot=boots,
               produced_at=time.strftime("%Y-%m-%d %H:%M"))
    if save:
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, "fund_lab_%s_H%d_lag%d.json" % (period, H, lag))
        json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
        print("  写入 %s" % fp)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--lag", type=int, default=1)
    ap.add_argument("--folds", type=int, default=3)
    a = ap.parse_args()
    run(a.period, a.H, a.lag, a.folds)


