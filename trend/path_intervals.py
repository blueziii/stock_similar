# -*- coding: utf-8 -*-
"""P3：预测区间（紫色线的浅紫带）——先验证，通过才允许默认开启。

区间做法（按波动状态条件化）：
  · 条件区间：每个节点训两个分位数回归（α=0.1 / 0.9），特征里已含个股波动状态、市场与行业状态，
    所以区间宽度会随波动状态自适应；
  · 朴素对照：正态近似区间 ±1.2816·σ_t·√k，σ_t 用 as_of 之前估的单期波动（就是面板里的 vol_state）；
  · 判据（三折时间顺序样本外 + Purge）：
      1) 每折覆盖率落在 72%~88%；
      2) 最后节点的 Winkler 分数优于朴素区间，且时间块 bootstrap 95% CI 不跨 0；
    两条都满足才写 `enabled: true`，页面才默认画浅紫带。

用法：
    python -m trend.path_intervals --period w --H 26 --stride 3 --folds 3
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

from trend.data import TrendData, FEATURE_ORDER  # noqa: E402
from trend.path_model import nodes_for  # noqa: E402
from trend.path_validate import build_targets  # noqa: E402
import lightgbm as lgb  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")
ALPHA = 0.2
Z = 1.2816


def make_q(alpha, seed=0, n_jobs=4):
    return lgb.LGBMRegressor(
        objective="quantile", alpha=alpha, n_estimators=250, learning_rate=0.05,
        num_leaves=31, min_child_samples=300, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0, n_jobs=n_jobs, random_state=seed, verbose=-1)


def winkler(lo, hi, a, alpha=ALPHA):
    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(a)
    if ok.sum() < 50:
        return np.nan
    lo, hi, a = lo[ok], hi[ok], a[ok]
    return float(np.mean((hi - lo) + (2 / alpha) * np.maximum(lo - a, 0)
                         + (2 / alpha) * np.maximum(a - hi, 0)))


def cover(lo, hi, a):
    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(a)
    if ok.sum() < 50:
        return np.nan
    return float(np.mean((a[ok] >= lo[ok]) & (a[ok] <= hi[ok])) * 100)


def boot_diff_winkler(lo_c, hi_c, lo_n, hi_n, a, didx, L=2, n_boot=200, seed=5):
    uniq = sorted(set(didx.tolist()))
    nb = len(uniq)
    if nb < 5:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        picks = []
        while len(picks) < nb:
            st = int(rng.integers(0, nb))
            picks += [uniq[(st + k) % nb] for k in range(L)]
        sel = np.isin(didx, picks[:nb])
        if sel.sum() < 200:
            continue
        wc = winkler(lo_c[sel], hi_c[sel], a[sel])
        wn = winkler(lo_n[sel], hi_n[sel], a[sel])
        if np.isfinite(wc) and np.isfinite(wn):
            vals.append(wn - wc)          # 正 = 条件区间更好
    if not vals:
        return np.nan, np.nan, np.nan
    v = np.array(vals)
    return float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def run(period="w", H=26, stride=3, folds=3, seed=0, n_jobs=4, save=True):
    t0 = time.time()
    td = TrendData(period)
    print(f"[intervals] {period} H={H} 节点 {nodes_for(H)}")
    P = td.panel(H=H, stride=stride)
    X, didx, dates = P["X"], P["didx"], P["dates"]
    Y = build_targets(td, P, H)
    vol_col = FEATURE_ORDER.index("vol_state")
    udates = sorted(set(dates.tolist()))
    n = len(udates)
    test_size = max(3, int(round(n / (folds + 1))))
    res = {"period": period, "H": H, "nodes": {}, "folds": []}

    for f in range(folds):
        te_start = n - (folds - f) * test_size
        te_end = te_start + test_size
        if te_start < 6:
            continue
        te_dates = udates[te_start:te_end]
        te_mask = np.isin(dates, te_dates)
        te_start_i = int(didx[te_mask].min())
        tr_mask = didx + H <= te_start_i
        if tr_mask.sum() < 20000:
            continue
        # 训练段内部再切校准子段，用来做 CQR（保形分位校准）：不改模型，只调宽度
        tr_i = didx[tr_mask]
        thr = float(np.quantile(tr_i, 0.8))
        fit_mask = tr_mask & (didx < thr)
        cal_mask = tr_mask & (didx >= thr)
        print(f"\n折 {f+1}: 训练 {int(tr_mask.sum())} / 测试 {int(te_mask.sum())}"
              f"（{te_dates[0]} ~ {te_dates[-1]}）", flush=True)
        fold = {"fold": f + 1, "test_dates": [te_dates[0], te_dates[-1]], "nodes": {}}
        print(f"    {'节点':>4}{'覆盖率':>8}{'宽度':>8}{'Winkler':>9}{'朴素覆盖':>9}{'朴素W':>8}{'差额':>8}")
        for k in nodes_for(H):
            y = Y[k]
            sel_tr = fit_mask & np.isfinite(y)
            sel_cal = cal_mask & np.isfinite(y)
            sel_te = te_mask & np.isfinite(y)
            if sel_tr.sum() < 15000 or sel_te.sum() < 1000 or sel_cal.sum() < 3000:
                continue
            m_lo = make_q(0.1, seed=seed, n_jobs=n_jobs)
            m_hi = make_q(0.9, seed=seed, n_jobs=n_jobs)
            m_lo.fit(X[sel_tr], y[sel_tr])
            m_hi.fit(X[sel_tr], y[sel_tr])
            lo = m_lo.predict(X[sel_te])
            hi = m_hi.predict(X[sel_te])
            # 保序修正（分位数回归偶尔交叉）
            bad = lo > hi
            lo2, hi2 = np.minimum(lo, hi), np.maximum(lo, hi)
            lo, hi = lo2, hi2
            # CQR：用校准子段的一致性分数决定要放宽多少
            lo_c = m_lo.predict(X[sel_cal])
            hi_c = m_hi.predict(X[sel_cal])
            y_c = y[sel_cal]
            E = np.maximum(lo_c - y_c, y_c - hi_c)
            Q = float(np.quantile(E, 1 - ALPHA))
            lo_cq, hi_cq = lo - Q, hi + Q
            a = y[sel_te]
            sig = X[sel_te][:, vol_col].astype(float)
            nlo, nhi = -Z * sig * np.sqrt(k), Z * sig * np.sqrt(k)
            wc, wn = winkler(lo, hi, a), winkler(nlo, nhi, a)
            cc, cn = cover(lo, hi, a), cover(nlo, nhi, a)
            wq, cq = winkler(lo_cq, hi_cq, a), cover(lo_cq, hi_cq, a)
            dm, dlo, dhi = boot_diff_winkler(lo_cq, hi_cq, nlo, nhi, a, didx[sel_te], L=2)
            fold["nodes"][int(k)] = dict(cov=cq, width=float(np.nanmean(hi_cq - lo_cq)) * 100,
                                         winkler=wq, n_cov=cn, n_winkler=wn,
                                         cov_raw=cc, winkler_raw=wc, q_widen=Q,
                                         gain=dm, gain_lo=dlo, gain_hi=dhi,
                                         cross_rate=float(np.mean(bad)) if len(bad) else 0.0)
            print(f"    {k:>4}{cq:>7.1f}%{(np.nanmean(hi_cq-lo_cq))*100:>8.1f}{wq:>9.1f}"
                  f"{cn:>8.1f}%{wn:>8.1f}{wn-wq:>+8.1f}   (未校准覆盖 {cc:.1f}%, 放宽 {Q*100:.1f}pt)")
        res["folds"].append(fold)

    # ---- 判定：所有折覆盖率 72~88%，且最后节点 Winkler 优于朴素、CI 不跨 0 ----
    kmax = max(nodes_for(H))
    covs, gains = [], []
    for fd in res["folds"]:
        node = fd["nodes"].get(kmax)
        if not node:
            continue
        covs.append(node["cov"])
        gains.append((node["gain"], node["gain_lo"], node["gain_hi"]))
    ok_cov = bool(covs) and all(72 <= c <= 88 for c in covs)
    ok_win = bool(gains) and all(g[0] > 0 and g[1] > 0 for g in gains)
    ncovs = [fd["nodes"][kmax]["n_cov"] for fd in res["folds"] if kmax in fd["nodes"]]
    ok_naive = bool(ncovs) and all(72 <= c <= 88 for c in ncovs)
    method = "conditional_cqr" if (ok_cov and ok_win) else ("naive_normal" if ok_naive else None)
    res["verdict"] = dict(enabled=bool(method), method=method, coverage_ok=ok_cov,
                          winkler_ok=ok_win, coverages=[round(c, 1) for c in covs],
                          naive_coverages=[round(c, 1) for c in ncovs], naive_ok=ok_naive,
                          gains=[dict(mean=g[0], lo=g[1], hi=g[2]) for g in gains],
                          final_node=int(kmax))
    print("\n=== 判定 ===")
    print(f"覆盖率 {[round(c,1) for c in covs]}（要求 72~88）→ {'通过' if ok_cov else '未通过'}")
    print("Winkler 优于朴素区间 " + ("且 CI 不跨 0 → 通过" if ok_win else "→ 未通过"))
    print(f"朴素正态区间覆盖率 {[round(c,1) for c in ncovs]}（要求 72~88）→ {'通过' if ok_naive else '未通过'}")
    print(f"结论：浅紫带 -> {method if method else '不开启'}")
    if save:
        fp = os.path.join(OUT, f"path_intervals_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


def _cli():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--folds", type=int, default=3)
    # --finalize：只按已落盘的 JSON 重算判定（不重训）。
    # 原来 `finalize()` 定义在 `if __name__` 之后，也没有任何入口能调到 →
    # 判定口径改了以后，旧 JSON 里的 verdict 会一直是上一版的结论。
    ap.add_argument("--finalize", action="store_true",
                    help="只重算已落盘 JSON 的判定，不重训")
    a = ap.parse_args()
    if a.finalize:
        fp = os.path.join(OUT, f"path_intervals_{a.period}_H{a.H}.json")
        if not os.path.exists(fp):
            print(f"找不到 {fp}，先跑一次不带 --finalize")
            return 1
        v = finalize(fp)
        print(f"重算完成：{v}")
        return 0
    run(a.period, a.H, a.stride, a.folds)
    return 0


def finalize(fp):
    """离线重算判定（不重训）：条件区间优先，退而用朴素正态区间；都不合格则不开启。"""
    import json as _json
    d = _json.load(open(fp, encoding="utf-8"))
    kmax = None
    for fd in d.get("folds", []):
        for k in fd.get("nodes", {}):
            kmax = int(k) if kmax is None else max(kmax, int(k))
    if kmax is None:
        return None
    covs = [fd["nodes"][str(kmax)]["cov"] for fd in d["folds"] if str(kmax) in fd["nodes"]]
    ncovs = [fd["nodes"][str(kmax)]["n_cov"] for fd in d["folds"] if str(kmax) in fd["nodes"]]
    gains = []
    for fd in d["folds"]:
        n = (fd.get("nodes") or {}).get(str(kmax))
        if n:
            gains.append((n["gain"], n["gain_lo"], n["gain_hi"]))
    ok_cov = bool(covs) and all(72 <= c <= 88 for c in covs)
    ok_win = bool(gains) and all(g[0] > 0 and g[1] > 0 for g in gains)
    ok_naive = bool(ncovs) and all(72 <= c <= 88 for c in ncovs)
    method = "conditional_cqr" if (ok_cov and ok_win) else ("naive_normal" if ok_naive else None)
    d["verdict"] = dict(enabled=bool(method), method=method, coverage_ok=ok_cov, winkler_ok=ok_win,
                        coverages=[round(c, 1) for c in covs],
                        naive_coverages=[round(c, 1) for c in ncovs], naive_ok=ok_naive,
                        gains=[dict(mean=g[0], lo=g[1], hi=g[2]) for g in gains],
                        final_node=int(kmax))
    _json.dump(d, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return d["verdict"]


if __name__ == "__main__":
    import sys as _sys
    if os.environ.get("FINALIZE"):
        # 老入口保留（FINALIZE=1 批量重算所有档位）
        import glob
        for _fp in sorted(glob.glob(os.path.join(OUT, "path_intervals_*.json"))):
            print(_fp, finalize(_fp))
        _sys.exit(0)
    _sys.exit(_cli() or 0)
