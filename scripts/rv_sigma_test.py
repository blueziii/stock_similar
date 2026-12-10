# -*- coding: utf-8 -*-
"""分钟级已实现波动（RV）能不能把区间压窄？——"更窄又不漏"的最后一试。

前情（`scripts/band_sigma_test.py`）：
  · 只降名义覆盖率 → 窄多少漏多少；
  · 按波动分档条件化 → 宽度不变（Winkler 略差）；
  · HAR 型波动模型 → 窄 4.7% 但 Winkler 2.81→6.72（尾巴漏得狠）；
  · Parkinson / Garman–Klass（用当日最高/最低）→ 窄 3~4%，Winkler 略差。
所以只剩下一个可能的来源：**用当天全部价格路径**（5 分钟线）算已实现波动，
而不是用收盘价两点或当日区间。

口径
----
    当日方差 v_t = Σ_i r_{t,i}²  +  gap_t²
        r_{t,i} = 当天相邻 5 分钟收盘的对数收益
        gap_t   = ln(当日首个 5 分钟开盘 / 上一交易日收盘)
    σ_t = sqrt(EWMA_λ(v_t))            λ = 0.94（日线）
    带宽 = 中心 × exp(z_k · σ_t · √k)，z_k 用训练段分位标定到名义 80%

对照对象（**同一批 (股票, 日期) 样本**，同一批未来收益）：
    A  EWMA（收盘价-收盘价）——现在线上用的
    D  Parkinson（OHLC 区间）
    R  RV（5 分钟已实现波动）——本文新增
    R+ A、R + Parkinson 的组合（用 EWMA 再平滑一层）

用法：
    python scripts/rv_sigma_test.py --H 20
    python scripts/rv_sigma_test.py --H 20 --period d
"""
import os
import sys
import json
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData  # noqa: E402

MIN_DIR = os.path.join(ROOT, "data", "minute_sample")
LAM = 0.94


def daily_rv(minute):
    """从 5 分钟线算每日方差（日内 Σr² + 隔夜跳空²）。返回 {date: v}。"""
    ts = minute["ts"]
    o, c = minute["o"], minute["c"]
    days = np.array([t[:10] for t in ts])
    out = {}
    uniq = np.unique(days)
    prev_close = np.nan
    for day in uniq:
        m = days == day
        if m.sum() < 5:
            prev_close = c[m][-1] if m.sum() else prev_close
            continue
        cc = c[m]
        oc = o[m]
        lr = np.diff(np.log(np.maximum(cc, 1e-9)))
        rv = float(np.sum(lr ** 2))
        gap = np.log(max(oc[0], 1e-9) / max(prev_close, 1e-9)) if np.isfinite(prev_close) and prev_close > 0 else 0.0
        out[day] = rv + float(gap) ** 2
        prev_close = cc[-1]
    return out


def ewma_series(values_by_index, T, lam=LAM, min_n=40):
    """按时间顺序的 EWMA 方差 → σ。values_by_index: dict{t: v_t}"""
    cur, n = 0.0, 0
    sig = np.full(T, np.nan)
    for t in range(T):
        v = values_by_index.get(t)
        if v is not None and np.isfinite(v) and v > 0:
            cur = lam * cur + (1 - lam) * v
            n += 1
        if n >= min_n:
            sig[t] = np.sqrt(max(cur, 1e-14))
    return sig


def parkinson_sigma(d, j, lam=LAM):
    H = np.asarray(d.ohlc[j, :, 1], dtype=float)
    L = np.asarray(d.ohlc[j, :, 2], dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        v = np.log(np.maximum(H, 1e-9) / np.maximum(L, 1e-9)) ** 2 / (4.0 * np.log(2.0))
    cur, n = 0.0, 0
    out = np.full(d.T, np.nan)
    for t in range(d.T):
        if np.isfinite(v[t]) and v[t] > 0:
            cur = lam * cur + (1 - lam) * v[t]
            n += 1
        if n >= 40:
            out[t] = np.sqrt(max(cur, 1e-14))
    return out


def close_sigma(d, j, lam=LAM):
    lg = np.asarray(d.Lg[:, j], dtype=float)
    r = np.full(d.T, np.nan)
    r[1:] = np.diff(lg)
    cur, n = 0.0, 0
    out = np.full(d.T, np.nan)
    for t in range(d.T):
        if np.isfinite(r[t]):
            cur = lam * cur + (1 - lam) * r[t] ** 2
            n += 1
        if n >= 40:
            out[t] = np.sqrt(max(cur, 1e-14))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="d")
    ap.add_argument("--H", type=int, default=20)
    a = ap.parse_args()
    period, H = a.period, a.H
    td = TrendData(period)
    d = td.d
    T = int(d.T)
    dates = list(d.dates)
    idx_of = {str(x): k for k, x in enumerate(dates)}
    codes = [f[:-4] for f in sorted(os.listdir(MIN_DIR)) if f.endswith(".npz")]
    if not codes:
        print("没有分钟数据，先跑 scripts/fetch_minute_sample.py")
        return
    print("分钟样本 %d 只，日线 T=%d，H=%d" % (len(codes), T, H))

    recs = []
    used = 0
    for code in codes:
        if code not in d.idx:
            continue
        j = int(d.idx[code])
        b = dict(np.load(os.path.join(MIN_DIR, code + ".npz")))
        rv = daily_rv(b)
        vidx = {}
        for day, v in rv.items():
            t = idx_of.get(day)
            if t is not None:
                vidx[t] = v
        if len(vidx) < 100:
            continue
        s_close = close_sigma(d, j)
        s_park = parkinson_sigma(d, j)
        s_rv = ewma_series(vidx, T)
        used += 1
        lg = np.asarray(d.Lg[:, j], dtype=float)
        for t in sorted(vidx):
            if t < 60 or t + H >= T:
                continue
            if not (np.isfinite(s_close[t]) and np.isfinite(s_park[t]) and np.isfinite(s_rv[t])):
                continue
            fut = []
            ok = True
            for k in range(1, H + 1):
                if not np.isfinite(lg[t + k]):
                    ok = False
                    break
                fut.append(lg[t + k] - lg[t])
            if not ok:
                continue
            recs.append(dict(t=int(t), j=j, fut=np.array(fut),
                             sc=float(s_close[t]), sp=float(s_park[t]), sr=float(s_rv[t])))
    print("可用样本（股票-日期）%d 条，覆盖 %d 只股票" % (len(recs), used))
    if len(recs) < 2000:
        print("样本太少，无法结论")
        return

    ts = np.array([r["t"] for r in recs])
    cut = np.quantile(ts, 0.6)          # 时间顺序切：前 60% 标定 z，后 40% 检验
    tr = ts < cut
    te = ~tr
    print("标定段 %d 条 / 检验段 %d 条（按时间切）" % (tr.sum(), te.sum()))

    rows = []
    for k in sorted({1, 2, 4, 8, 13, 20} & set(range(1, H + 1)) | {H}):
        y = np.array([r["fut"][k - 1] for r in recs])
        res = {}
        for tag in ("A_EWMA", "D_Parkinson", "R_RV", "R+Parkinson"):
            if tag == "A_EWMA":
                s = np.array([r["sc"] for r in recs])
            elif tag == "D_Parkinson":
                s = np.array([r["sp"] for r in recs])
            elif tag == "R_RV":
                s = np.array([r["sr"] for r in recs])
            else:
                s = np.sqrt(np.array([r["sr"] for r in recs]) * np.array([r["sp"] for r in recs]))
            u = y / (s * np.sqrt(k))
            ok = np.isfinite(u)
            zlo, zhi = np.quantile(u[ok & tr], [0.1, 0.9])
            okte = ok & te
            cov = float(np.mean((u[okte] >= zlo) & (u[okte] <= zhi)))
            over = np.maximum(u[okte] - zhi, 0) + np.maximum(zlo - u[okte], 0)
            wink = float(np.mean((zhi - zlo) + 2.0 / 0.8 * over))
            width = float(np.mean(s[okte] * np.sqrt(k) * (zhi - zlo)) * 100)
            mae = float(np.mean(np.abs(np.log(np.maximum(s[okte] * np.sqrt(k), 1e-9))
                                       - np.log(np.maximum(np.abs(y[okte]) / np.sqrt(k), 1e-9)))))
            res[tag] = dict(cov=cov * 100, width=width, winkler=wink, sigma_mae=mae)
        rows.append((k, res))

    print("\n=== %s H=%d（名义 80%%，时间顺序样本外）===" % (period, H))
    print("  %-3s %-12s %8s %10s %9s %8s" % ("k", "σ 口径", "覆盖率", "平均带宽%", "Winkler", "σ误差"))
    for k, res in rows:
        for tag, v in res.items():
            print("  %-3d %-12s %7.1f%% %9.2f %9.3f %8.3f" % (
                k, tag, v["cov"], v["width"], v["winkler"], v["sigma_mae"]))
    print("\n  合计（各 k 平均）：")
    for tag in ("A_EWMA", "D_Parkinson", "R_RV", "R+Parkinson"):
        cov = np.mean([res[tag]["cov"] for _, res in rows])
        wid = np.mean([res[tag]["width"] for _, res in rows])
        wink = np.mean([res[tag]["winkler"] for _, res in rows])
        mae = np.mean([res[tag]["sigma_mae"] for _, res in rows])
        print("    %-12s 覆盖 %5.1f%%　带宽 %6.2f%%　Winkler %6.3f　σ误差 %5.3f" % (
            tag, cov, wid, wink, mae))
    out = dict(period=period, H=H, n=len(recs), stocks=used,
               rows=[dict(k=k, **{t: v for t, v in res.items()}) for k, res in rows])
    fp = os.path.join(ROOT, "data", "trend", "regime", "rv_sigma_test_%s%d.json" % (period, H))
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("\n写入 %s" % fp)


if __name__ == "__main__":
    main()
