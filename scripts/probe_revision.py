# -*- coding: utf-8 -*-
"""V4.0 P0 存在性检验：**盈利预期修正（研报 EPS 预测的变化）有没有横截面预测力**。

数据：
  · `scripts/fetch_reports.py` 抓的东财研报库（`data/analyst/reports_*.jsonl`）：
    每篇带 `publishDate` + 相对发布年的 EPS 预测（this / next / next2）+ 评级与评级变化；
  · 价格用 `TrendData('d')`（2019-01 起，与本项目其它实验同一份数据）。

特征（全部 PIT：只用发布日在 t 之前的研报）：
  · `rev_cur`  当前财年 EPS 预测的修正：近 90 天中位数 vs 前 90 天中位数（相对变化）
  · `rev_next` 下一财年 EPS 预测的修正（同上）—— 市场最盯的就是这一列
  · `cov`      近 90 天覆盖机构数
  · `up_share` 近 90 天评级上调占比（`ratingChange == 1`）
  · 对照 `mom60` = 过去 60 个交易日收益（确认 IC 计算本身没问题）

标签：未来 20 / 60 个交易日的对数收益（`Lg[i+h] − Lg[i]`）。

检验（与项目既有纪律一致）：
  · 每个**月末交易日**做一个横截面，要求当日至少有 10 只股票有该特征；
  · 逐日横截面 Spearman IC → 均值；
  · 按日期分块 bootstrap（块长 3 个调仓日）给 95% CI；
  · 把调仓日按时间顺序切 3 折，**每折都要同号**才算稳。

判据（预注册）：`rev_next` 对 60 日收益的**平均 IC > 0.03**、**三折同为正**、**CI 下界 > 0**。
不通过 → 这条路直接淘汰，不进任何架构。

用法：
    python scripts/probe_revision.py
    python scripts/probe_revision.py --horizons 20,60 --min-cov 2
"""
import argparse
import glob
import json
import os
import sys
from collections import defaultdict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, HERE)

from trend.data import TrendData  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402

REPORTS = os.path.join(ROOT, "data", "analyst")


def load_reports():
    """读全部月份文件 → [(code6, date, org, rating_chg, eps0, eps1, eps2)]"""
    rows = []
    for fp in sorted(glob.glob(os.path.join(REPORTS, "reports_*.jsonl"))):
        with open(fp, encoding="utf-8") as f:
            for ln in f:
                try:
                    d = json.loads(ln)
                except Exception:
                    continue
                rows.append((str(d.get("code")), str(d.get("date")), d.get("org"),
                             d.get("rating_chg"),
                             d.get("eps0"), d.get("eps1"), d.get("eps2")))
    return rows


def build_year_series(rows, code_to_j):
    """按 (列号, 财年) 聚合：series[(j, Y)] = [(date, eps, org, rating_chg), ...] 已排序。"""
    ser = defaultdict(list)
    skipped = 0
    for code, date, org, rchg, e0, e1, e2 in rows:
        j = code_to_j.get(code)
        y = int(date[:4]) if len(date) >= 4 and date[:4].isdigit() else None
        if j is None or y is None:
            skipped += 1
            continue
        for off, v in ((0, e0), (1, e1), (2, e2)):
            if v is None:
                continue
            ser[(j, y + off)].append((date, float(v), org, rchg))
    for k in ser:
        ser[k].sort(key=lambda x: x[0])
    return ser, skipped


def build_any_series(rows, code_to_j):
    """不看 EPS 的原始序列：series_any[j] = [(date, org, rating, rating_chg), ...]。

    为什么需要它：研报接口的 `predict*Eps` 字段**不回填历史**（实测 2024-03 之前全为 null、
    次年 EPS 到 2025-03 才有），所以"预期修正"最长只能到 2024-07 起（23 个横截面）。
    而 `rating` / `ratingChange` 从 2021 年就有 → 用"评级结构变化 + 覆盖度"做**长历史**版本。
    """
    ser = defaultdict(list)
    for code, date, org, rchg, _e0, _e1, _e2 in rows:
        j = code_to_j.get(code)
        if j is None:
            continue
        ser[j].append((date, org, rchg))
    for k in ser:
        ser[k].sort(key=lambda x: x[0])
    return ser


def _med(vals):
    a = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.median(a)) if a else None


def _rev(ser_k, rec_lo, rec_hi, prv_lo, prv_hi, min_rep=1):
    """近窗 vs 前窗的中位数相对变化；两窗各要求 ≥min_rep 篇。"""
    rec = [v for (d, v, _o, _r) in ser_k if rec_lo < d <= rec_hi]
    prv = [v for (d, v, _o, _r) in ser_k if prv_lo < d <= prv_hi]
    if len(rec) < min_rep or len(prv) < min_rep:
        return None, len(rec), len(prv)
    m1, m0 = _med(rec), _med(prv)
    if m0 is None or m1 is None or abs(m0) < 1e-6:
        return None, len(rec), len(prv)
    return float(np.clip((m1 - m0) / abs(m0), -1.0, 1.0)), len(rec), len(prv)


def _shift_date(dates, t, days):
    """t（'YYYY-MM-DD'）往前 days 个自然日的日期字符串。"""
    import datetime as dt
    d = dt.date.fromisoformat(t) - dt.timedelta(days=days)
    return d.isoformat()


def spearman(a, b):
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return None
    a, b = a[ok], b[ok]

    def rk(x):
        order = np.argsort(x, kind="stable")
        r = np.empty_like(order, dtype=float)
        r[order] = np.arange(len(x), dtype=float)
        return r
    ra, rb = rk(a), rk(b)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 1e-12 else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--horizons", default="20,60")
    ap.add_argument("--win", type=int, default=90, help="修正窗口（自然日）")
    ap.add_argument("--min-cov", type=int, default=1, help="近窗最少研报篇数（筛股票）")
    ap.add_argument("--min-rep", type=int, default=1, help="两个窗口各需的最少篇数")
    ap.add_argument("--min-n", type=int, default=10, help="单个横截面最少股票数")
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "analyst", "revision_ic.json"))
    a = ap.parse_args()
    horizons = [int(x) for x in a.horizons.split(",")]

    rows = load_reports()
    if not rows:
        print("没有研报数据，先跑 scripts/fetch_reports.py")
        return 1
    td = TrendData("d")
    d = td.d
    T = int(d.T)
    dates = [str(x) for x in d.dates]
    code_to_j = {}
    for j, c in enumerate(d.codes):
        code_to_j[str(c)[-6:]] = j
    print("研报 %d 篇，价格矩阵 T=%d N=%d" % (len(rows), T, d.N), flush=True)

    ser, skipped = build_year_series(rows, code_to_j)
    ser_any = build_any_series(rows, code_to_j)
    n_stocks = len({k[0] for k in ser})
    print("可匹配到价格、且至少有一条预测的股票 %d 只；落到 (股票, 财年) 序列 %d 条（未匹配 %d 篇）"
          % (n_stocks, len(ser), skipped), flush=True)

    # ---- 调仓日：每个月最后一个交易日，留出 60 日标签 ----
    hmax = max(horizons)
    reb = []
    seen = set()
    for i, ds in enumerate(dates):
        ym = ds[:7]
        if ym in seen:
            continue
        seen.add(ym)
        # 该月最后一个交易日
        k = i
        while k + 1 < T and dates[k + 1][:7] == ym:
            k += 1
        if k + hmax < T and k >= 260:
            reb.append(k)
    print("调仓日 %d 个（%s ~ %s）" % (len(reb), dates[reb[0]], dates[reb[-1]]), flush=True)

    feats = ["rev_cur", "rev_next", "cov", "up_share", "n_rep", "up_share_all", "mom60"]
    ic = {(f, h): [] for f in feats for h in horizons}
    per_date_n = []
    pg = Progress(total=len(reb), label="进度", every=max(1, len(reb) // 20))
    for i in reb:
        t = dates[i]
        t_prev = _shift_date(dates, t, a.win)
        t_prev2 = _shift_date(dates, t, 2 * a.win)
        y0 = int(t[:4])
        cur, nxt, cov, ups, mom, nrep, upall = [], [], [], [], [], [], []
        js = []
        for j in range(d.N):
            if not np.isfinite(d.Lg[i, j]):
                continue
            # ---- 长历史口径：只看"近窗有没有研报"（rating 从 2021 年就有，不依赖 EPS） ----
            rep_all = ser_any.get(j, [])
            rec_all = [x for x in rep_all if t_prev < x[0] <= t]
            prv_all = [x for x in rep_all if t_prev2 < x[0] <= t_prev]
            # ---- 预期修正口径：需要同一财年、两个窗口都有 EPS 预测 ----
            s_cur = ser.get((j, y0), [])
            s_nxt = ser.get((j, y0 + 1), [])
            r_cur, n1, _n0 = _rev(s_cur, t_prev, t, t_prev2, t_prev, a.min_rep)
            r_nxt, m1, _m0 = _rev(s_nxt, t_prev, t, t_prev2, t_prev, a.min_rep)
            # 两种口径任一成立就进横截面（各自缺的部分留 NaN，Spearman 会自己屏蔽）
            if not rec_all and r_cur is None and r_nxt is None:
                continue
            rec = [x for x in (s_nxt or s_cur) if t_prev < x[0] <= t]
            cov_n = len({x[2] for x in rec if x[2]}) if rec else np.nan
            up_n = (np.mean([1.0 if str(x[3]) == "1" else 0.0 for x in rec])
                    if len(rec) >= a.min_cov else np.nan)
            mom_v = (float(d.Lg[i, j]) - float(d.Lg[i - 60, j])
                     if np.isfinite(d.Lg[i - 60, j]) else np.nan)
            cur.append(r_cur if r_cur is not None else np.nan)
            nxt.append(r_nxt if r_nxt is not None else np.nan)
            cov.append(cov_n)
            ups.append(up_n)
            mom.append(mom_v)
            nrep.append(float(len(rec_all)))
            if rec_all and prv_all:
                upall.append(float(np.mean([1.0 if str(x[2]) == "1" else 0.0 for x in rec_all])
                                    - np.mean([1.0 if str(x[2]) == "1" else 0.0 for x in prv_all])))
            else:
                upall.append(np.nan)
            js.append(j)
        if len(js) < a.min_n:
            pg.tick()
            continue
        vals = dict(rev_cur=np.array(cur), rev_next=np.array(nxt), cov=np.array(cov, dtype=float),
                    up_share=np.array(ups, dtype=float), mom60=np.array(mom),
                    n_rep=np.array(nrep, dtype=float), up_share_all=np.array(upall, dtype=float))
        per_date_n.append(len(js))
        for h in horizons:
            fwd = np.array([float(d.Lg[i + h, j]) - float(d.Lg[i, j]) for j in js])
            for f in feats:
                v = spearman(vals[f], fwd)
                if v is not None:
                    ic[(f, h)].append((i, v))
        pg.tick()
    pg.finish("横截面算完")

    # ---- 汇总 ----
    print("\n每日平均股票数：%.1f（最少 %d）" % (np.mean(per_date_n), np.min(per_date_n)))
    out = dict(n_dates=len(reb), mean_n=float(np.mean(per_date_n)), ic={})
    print("\n%-10s %5s %8s %18s %8s %8s %10s" %
          ("特征", "期限", "平均IC", "95%CI(按日块)", "正日期占比", "折1/折2/折3", "结论"))
    for f in feats:
        for h in horizons:
            arr = ic[(f, h)]
            if len(arr) < 8:
                print("%-10s %5d  不可用（有效横截面只有 %d 个）" % (f, h, len(arr)))
                continue
            v = np.array([x[1] for x in arr])
            idx = [x[0] for x in arr]
            mean = float(v.mean())
            # 按调仓日分块（块长 3）
            rng = np.random.default_rng(0)
            nb = int(np.ceil(len(v) / 3))
            means = []
            for _ in range(1000):
                pick = rng.integers(0, max(1, len(v) - 3 + 1), size=nb)
                sel = np.concatenate([np.arange(p, p + 3) for p in pick])
                sel = sel[sel < len(v)]
                if sel.size:
                    means.append(v[sel].mean())
            lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
            cuts = np.array_split(np.arange(len(v)), 3)
            folds = [float(v[c].mean()) if len(c) else float("nan") for c in cuts]
            dr = (dates[min(idx)], dates[max(idx)])
            pos = float((v > 0).mean())
            ok = (mean > 0.03 and min(folds) > 0 and lo > 0 and len(v) >= 24)
            print("%-10s %5d %8.3f  [%+7.3f, %+7.3f] %8.0f%% %5.2f/%5.2f/%5.2f %8s n=%3d %s~%s"
                  % (f, h, mean, lo, hi, pos * 100, folds[0], folds[1], folds[2],
                     "✔通过" if ok else "不通过", len(v), dr[0], dr[1]))
            out["ic"]["%s_%d" % (f, h)] = dict(mean=mean, lo=lo, hi=hi, folds=folds,
                                               pos_share=pos, n=len(v))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n结果写入 %s" % a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
