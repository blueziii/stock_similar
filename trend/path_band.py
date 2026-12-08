# -*- coding: utf-8 -*-
"""P1-b：只预测"不确定性范围"，不预测中心（`R_{t,k}` 的中心已被探针否决）。

上次探针的结论：中心路径 P50 在每个 k 上都输给零漂移（日线 −0.33pt、周线 −1.76pt），
这套趋势特征对"收益往哪走"没有信号。但波动是可预测的（V2.5：EWMA 打败相似案例；
V2.6：日线 60 天档区间是唯一通过验收的）。所以这里只做一件事：

    给定今天的特征，预测未来第 k 期的"分布宽度"，中心固定为 0

三条候选路径：

    A 常数分位区间     [q10_k, q90_k]，训练集算一次，忽略特征（"没有条件信息"的下限）
    B EWMA 固定衰减     ±z_k · σ_i,t · √k，个股自身 EWMA(λ=0.94) 波动线性放大到 k 期
                       （V2.5 里唯一站住的波动估计，作为"有波动信息但没有模型"的对照）
    C 尺度模型          LightGBM(L1) 学 E|R_{t,k}| → 用训练集标准化残差分位数定 z 分位
                       → 区间 = z_q · m̂；宽度随特征变化，覆盖由构造保证、由样本外检验

验收（多折时间顺序样本外，扩展窗口，purge 到标签成熟）：
    逐 k 报 覆盖率 / 区间宽 / Winkler；跨折汇总，判定"是否每折都比 A 好"。

输出 data/trend/path_band_{period}_H{H}.json
"""
import os
import sys
import json
import time
import hashlib

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, "data", "trend")
LAM = 0.94                  # EWMA 衰减（与 prediction_v2/baseline.py 一致）
ALPHA = 0.2                 # 名义覆盖率 80%
Z_SMOOTH = 5                # z 序列滑动平均窗口（只平滑参数，不动数据）
# 标定口径版本：z 的算法、平滑窗口、口径常量任一改动都要 bump
BAND_VERSION = "band-v2.0-2026-12"


def band_payload(td, H, stride=None):
    """z 标定结果能不能复用的全部输入。"""
    from trend import ENGINE_VERSION
    from trend.path_predict import data_sig
    from trend.data import FEATURE_ORDER
    stride = stride or {"d": 10, "w": 3, "m": 1}.get(td.period, 3)
    return "|".join([BAND_VERSION, ENGINE_VERSION, td.period, str(int(H)),
                     "stride=%d" % int(stride), "alpha=%s" % ALPHA, "lam=%s" % LAM,
                     "smooth=%d" % Z_SMOOTH, ",".join(FEATURE_ORDER), data_sig(td)])


def band_sig(td, H, stride=None):
    return hashlib.md5(band_payload(td, H, stride).encode("utf-8")).hexdigest()


def winkler(y, lo, hi, alpha=ALPHA):
    """区间分数（越小越好）。"""
    w = hi - lo
    pen = np.where(y < lo, lo - y, np.where(y > hi, y - hi, 0.0))
    return float(np.mean(w + (2.0 / alpha) * pen))


def ewma_vol(d, lam=LAM):
    """个股自身 EWMA 波动（只用 t 及之前的收益）：返回 (T, N)，与 d.Lg 对齐。"""
    r = np.diff(d.Lg, axis=0)                       # (T-1, N)，Lg 是 ln 价
    T, N = d.Lg.shape
    var = np.full(N, np.nan)
    out = np.full((T, N), np.nan)
    for t in range(T - 1):
        rr = r[t]
        ok = np.isfinite(rr)
        fresh = ~np.isfinite(var) & ok
        var = np.where(fresh, rr ** 2, var)
        var = np.where(ok & np.isfinite(var), lam * var + (1 - lam) * rr ** 2, var)
        out[t + 1] = np.sqrt(var)
    return out


def _fit_band_model(Xtr, ytr, Xte, seed=0, trees=80, max_train=250000):
    """L1 回归学 E|R|（尺度），再用训练集标准化残差分位定分位。返回 (lo, hi, extra)。"""
    import lightgbm as lgb
    y_abs = np.abs(ytr)
    if max_train and len(Xtr) > max_train:
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(Xtr), size=max_train, replace=False)
        sel.sort()
        Xtr, ytr, y_abs = Xtr[sel], ytr[sel], y_abs[sel]
    m = lgb.LGBMRegressor(objective="regression_l1", n_estimators=trees, learning_rate=0.06,
                          num_leaves=31, min_child_samples=200, subsample=0.8, subsample_freq=1,
                          colsample_bytree=0.7, reg_lambda=1.0, n_jobs=6, verbose=-1, seed=seed)
    m.fit(Xtr, y_abs)
    mtr = np.maximum(m.predict(Xtr), 1e-6)
    u = ytr / mtr                                    # 标准化后的符号残差
    q_lo, q_hi = np.percentile(u, [ALPHA * 100 / 2, 100 - ALPHA * 100 / 2])
    mte = np.maximum(m.predict(Xte), 1e-6)
    return q_lo * mte, q_hi * mte, dict(q_lo=float(q_lo), q_hi=float(q_hi),
                                        mean_scale=float(np.mean(mte)))


def run(period="d", H=60, stride=10, ks=None, folds=3, seed=0, save=True):
    t0 = time.time()
    from trend.data import TrendData
    from trend.path_quantile import build_targets
    td = TrendData(period)
    P = build_targets(td, H=H, stride=stride, ks=ks, max_rows=None)
    X, Y, didx, ks = P["X"], P["Y"], P["didx"], P["ks"]
    d = td.d
    # 与面板行对齐的 EWMA 波动（panel 已经给了股票列下标，不用再建一次面板）
    VOL = ewma_vol(d)
    vol_row = VOL[P["didx"], P["jidx"]]
    print(f"[band] {period} H={H} stride={stride}：{len(X):,} 行，k = {ks}，折数 {folds}")

    uniq = np.unique(didx)
    n = len(uniq)
    res = {"period": period, "H": H, "stride": stride, "ks": [int(k) for k in ks],
           "folds": [], "alpha": ALPHA, "lam": LAM}
    for f in range(folds):
        # 扩展窗口：训练段 = 前 (folds-f) 段之前，测试段 = 紧随其后的一段
        te_lo = int(round(n * (0.4 + 0.2 * f)))
        te_hi = int(round(n * (0.4 + 0.2 * (f + 1))))
        if te_hi <= te_lo:
            continue
        test_start = uniq[te_lo]
        tr = didx + H < test_start
        lo_date = uniq[te_lo]
        if te_hi >= n:
            te = didx >= lo_date
            hi_date = None
        else:
            hi_date = uniq[te_hi]
            te = (didx >= lo_date) & (didx < hi_date)
        if tr.sum() < 20000 or te.sum() < 2000:
            res["folds"].append(dict(fold=f + 1, skipped=True,
                                     n_train=int(tr.sum()), n_test=int(te.sum())))
            continue
        Xtr, Xte = X[tr], X[te]
        rows = []
        for c, k in enumerate(ks):
            ytr, yte = Y[tr, c], Y[te, c]
            vtr, vte = vol_row[tr], vol_row[te]
            oktr = np.isfinite(ytr) & np.isfinite(Xtr).any(1)
            okte = np.isfinite(yte) & np.isfinite(Xte).any(1)
            if oktr.sum() < 5000 or okte.sum() < 500:
                continue
            ytr, yte = ytr[oktr], yte[okte]
            # A 常数分位区间
            a_lo, a_hi = np.percentile(ytr, [10, 90])
            A = (np.full(okte.sum(), a_lo), np.full(okte.sum(), a_hi))
            # B EWMA ±z·σ·√k（z 用训练集标准化残差分位定，保证口径一致）
            vb = np.sqrt(np.maximum(vtr[oktr], 1e-12)) * np.sqrt(k)
            ub = ytr / vb
            zb_lo, zb_hi = np.percentile(ub, [10, 90])
            vbe = np.sqrt(np.maximum(vte[okte], 1e-12)) * np.sqrt(k)
            B = (zb_lo * vbe, zb_hi * vbe)
            # C 尺度模型
            C_lo, C_hi, extra = _fit_band_model(Xtr[oktr], ytr, Xte[okte], seed=seed)
            rows.append(dict(k=int(k), n=int(okte.sum()),
                             cov_A=round(float(np.mean((yte >= A[0]) & (yte <= A[1]))) * 100, 2),
                             w_A=round(float(np.mean(A[1] - A[0])) * 100, 2),
                             wink_A=round(winkler(yte, *A) * 100, 3),
                             cov_B=round(float(np.mean((yte >= B[0]) & (yte <= B[1]))) * 100, 2),
                             w_B=round(float(np.mean(B[1] - B[0])) * 100, 2),
                             wink_B=round(winkler(yte, *B) * 100, 3),
                             cov_C=round(float(np.mean((yte >= C_lo) & (yte <= C_hi))) * 100, 2),
                             w_C=round(float(np.mean(C_hi - C_lo)) * 100, 2),
                             wink_C=round(winkler(yte, C_lo, C_hi) * 100, 3),
                             z=extra))
        if not rows:
            continue
        mean = {m: round(float(np.mean([r["wink_" + m] for r in rows])), 3) for m in "ABC"}
        cov = {m: round(float(np.mean([r["cov_" + m] for r in rows])), 2) for m in "ABC"}
        res["folds"].append(dict(fold=f + 1, n_train=int(tr.sum()), n_test=int(te.sum()),
                                 test_from=str(d.dates[lo_date]),
                                 test_to=str(d.dates[uniq[min(te_hi, n) - 1]]),
                                 mean_wink=mean, mean_cov=cov,
                                 k_better=dict(C_vs_A=int(sum(r["wink_C"] < r["wink_A"] for r in rows)),
                                               C_vs_B=int(sum(r["wink_C"] < r["wink_B"] for r in rows)),
                                               n=len(rows)),
                                 rows=rows))
        print(f"\n折 {f+1}（{d.dates[uniq[te_lo]]} ~ {d.dates[uniq[te_hi-1]]}，"
              f"训练 {int(tr.sum()):,} 行 / 测试 {int(te.sum()):,} 行）")
        print("   k     A常数区间            B EWMA              C 尺度模型")
        print("        cov%  宽   Winkler   cov%  宽   Winkler   cov%  宽   Winkler")
        for r in rows:
            print(f" {r['k']:>3}  {r['cov_A']:5.1f}{r['w_A']:6.2f}{r['wink_A']:9.2f}"
                  f"  {r['cov_B']:5.1f}{r['w_B']:6.2f}{r['wink_B']:9.2f}"
                  f"  {r['cov_C']:5.1f}{r['w_C']:6.2f}{r['wink_C']:9.2f}")
        print(f"  平均 Winkler：A {mean['A']:.2f} / B {mean['B']:.2f} / C {mean['C']:.2f}；"
              f"C 更优的 k 数：vs A {res['folds'][-1]['k_better']['C_vs_A']}/{len(rows)}、"
              f"vs B {res['folds'][-1]['k_better']['C_vs_B']}/{len(rows)}")

    good = [fd for fd in res["folds"] if not fd.get("skipped")]
    if not good:
        res["verdict"] = dict(status="insufficient", note="没有可用的折")
    else:
        c_beats_a = all(fd["mean_wink"]["C"] < fd["mean_wink"]["A"] for fd in good)
        c_beats_b = all(fd["mean_wink"]["C"] < fd["mean_wink"]["B"] for fd in good)
        cov = float(np.mean([fd["mean_cov"]["C"] for fd in good]))
        res["verdict"] = dict(
            status="ok",
            c_beats_const_all_folds=bool(c_beats_a),
            c_beats_ewma_all_folds=bool(c_beats_b),
            mean_cov_C=round(cov, 2),
            enabled=bool(c_beats_a and c_beats_b),
            note=("尺度模型在每一折都优于常数区间与 EWMA → 不确定性范围可以做成条件区间"
                  if (c_beats_a and c_beats_b) else
                  "尺度模型没有在每一折都优于基线 → 分位带不应上线（画出来会误导）"))
        print("\n=== 判定 ===")
        print(f"  {res['verdict']['note']}")
        print(f"  C 平均覆盖 {cov:.1f}%（名义 80%）；每折都胜常数区间 = {c_beats_a}；"
              f"每折都胜 EWMA = {c_beats_b}")
    if save:
        fp = os.path.join(OUT, f"path_band_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


def _zfile(period, H):
    return os.path.join(OUT, f"path_band_{period}_H{H}.json")


def calibrate_z(period="d", H=60, stride=None, seed=0, verbose=True):
    """把 z_k 标定出来并存盘：z_k = 训练集上 R_{t,k} / (σ_EWMA·√k) 的 10%/90% 分位。

    这一步不需要模型：只有 λ 和两个分位点。窗口用"所有标签已成熟的时点"，
    不做样本内外切分——切分已在 path_band 的折里验过。

    面板走 `load_or_build_panel` 的落盘缓存（且 require_label=False，不截断最新行情），
    所以数据更新后重新标定只要几秒，而不是重跑一遍特征工程。
    """
    from trend.data import TrendData
    from trend.path_quantile import build_targets
    from trend.path_predict import load_or_build_panel, PANEL_H
    td = TrendData(period)
    stride = stride or {"d": 10, "w": 3, "m": 1}.get(period, 3)
    panel = load_or_build_panel(td, PANEL_H.get(period, H), stride,
                               min(80, max(40, H)), verbose=verbose, require_label=False)
    P = build_targets(td, H=H, stride=stride, ks=list(range(1, H + 1)), panel=panel)
    d = td.d
    VOL = ewma_vol(d)
    i, j = P["didx"], P["jidx"]
    # 只用标签成熟的时点（t+H 有真实数据）
    mature = i + H < d.T
    sig = VOL[i[mature], j[mature]]
    ok = np.isfinite(sig) & (sig > 0)
    sig, ii, jj = sig[ok], i[mature][ok], j[mature][ok]
    base = d.Lg[ii, jj]
    z = []
    for k in range(1, H + 1):
        r = d.Lg[ii + k, jj].astype(np.float64) - base.astype(np.float64)
        u = r / (sig * np.sqrt(k))
        u = u[np.isfinite(u)]
        lo, hi = np.percentile(u, [ALPHA * 100 / 2, 100 - ALPHA * 100 / 2])
        z.append(dict(k=k, z_lo=float(lo), z_hi=float(hi), n=int(u.size)))
    # 逐 k 的 z 是抽样估出来的，会有 ±0.05 级别的抖动，画成边界会出小台阶。
    # 对 z 序列做窗口 5 的滑动平均（只平滑参数，不动任何一期数据），原始值一并留着。
    zl = np.array([q["z_lo"] for q in z], dtype=float)
    zh = np.array([q["z_hi"] for q in z], dtype=float)

    def _smooth(a, w=5):
        if len(a) <= w:
            return a.copy()
        pad = np.r_[np.full(w // 2, a[0]), a, np.full(w // 2, a[-1])]
        return np.convolve(pad, np.ones(w) / w, mode="valid")

    zl_s, zh_s = _smooth(zl), _smooth(zh)
    for q, a, b in zip(z, zl_s, zh_s):
        q["z_lo_raw"], q["z_hi_raw"] = q["z_lo"], q["z_hi"]
        q["z_lo"], q["z_hi"] = float(a), float(b)
    out = dict(period=period, H=H, stride=stride, alpha=ALPHA, lam=LAM,
               z_smooth=Z_SMOOTH, version=BAND_VERSION,
               sig=band_sig(td, H, stride), sig_payload=band_payload(td, H, stride),
               fitted_rows=int(sig.size),
               fitted_from=str(d.dates[int(i.min())]), fitted_to=str(d.dates[int(i.max())]),
               calibrated_at=time.strftime("%Y-%m-%d %H:%M"), z=z)
    fp = _zfile(period, H)
    old = {}
    if os.path.exists(fp):
        try:
            old = json.load(open(fp, encoding="utf-8"))
        except Exception:
            old = {}
    old["production_z"] = out
    tmp = fp + ".tmp"                      # 先写 .tmp 再替换：不留半个 JSON 给在线请求
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(old, fh, ensure_ascii=False, indent=1, default=float)
    os.replace(tmp, fp)
    if verbose:
        ks = [1, max(1, H // 4), max(1, H // 2), H]
        print(f"[band] 标定 {period} H={H}：{sig.size:,} 行；z（10%/90% 分位）")
        for r in out["z"]:
            if r["k"] in ks:
                print(f"  k={r['k']:>3}  z_lo {r['z_lo']:+.3f}  z_hi {r['z_hi']:+.3f}"
                      f"  → 80% 区间约 ±{abs(r['z_lo'])*100:.1f}%·σ√k")
        print(f"  已写入 {fp}")
    return out


def try_z(period, H, td=None, stride=None):
    """只读已标定的 z：签名对不上（数据更新过/口径变过）就返回 None，不在请求里现标。"""
    fp = _zfile(period, H)
    if not os.path.exists(fp):
        return None
    try:
        z = (json.load(open(fp, encoding="utf-8")) or {}).get("production_z")
    except Exception:
        return None
    if not z or len(z.get("z") or []) != int(H):
        return None
    try:
        if td is None:
            from trend.data import TrendData
            td = TrendData(period)
        if z.get("sig") != band_sig(td, H, stride):
            return None
        if z.get("version") != BAND_VERSION:
            return None
    except Exception:
        return None
    return z


def ensure_z(period, H, td=None, stride=None):
    """取已标定的 z；没有或已过期就现标（几秒，面板走落盘缓存），保证接口随时可用。"""
    z = try_z(period, H, td=td, stride=stride)
    if z is not None:
        return z
    return calibrate_z(period, H, stride, verbose=False)


def ewma_band(td, code, H=60, as_of_index=None):
    """给一只股票、一个时点，算出"零漂移中心 + EWMA 波动带"的价格路径。

    中心 = 当前价（不涨不跌）；边界 = 当前价 × exp(z_k · σ · √k)，
    σ 是该股自己的 EWMA(λ=0.94) 波动（只用 as_of 及之前的收益）。
    """
    d = td.d
    j = int(d.idx[code])
    ok = np.where(np.isfinite(d.Lg[:, j]))[0]
    i = int(ok[-1] if as_of_index is None else min(int(as_of_index), ok[-1]))
    p0 = float(np.exp(d.Lg[i, j]))
    # 该股自己的 EWMA 波动（截到 i）
    r = np.diff(d.Lg[:i + 1, j]).astype(np.float64)
    var = np.nan
    for v in r:
        if not np.isfinite(v):
            continue
        var = v ** 2 if not np.isfinite(var) else LAM * var + (1 - LAM) * v ** 2
    sigma = float(np.sqrt(var)) if np.isfinite(var) and var > 0 else np.nan
    z = ensure_z(td.period, H, td=td)
    zz = {(int(q["k"])): (float(q["z_lo"]), float(q["z_hi"])) for q in z["z"]}
    pts = []
    for k in range(1, H + 1):
        lo_z, hi_z = zz.get(k, (-1.2816, 1.2816))
        s = sigma * np.sqrt(k)
        pts.append(dict(step=k,
                        lo=round(float(p0 * np.exp(lo_z * s)), 2),
                        mid=round(p0, 2),
                        hi=round(float(p0 * np.exp(hi_z * s)), 2)))
    return dict(symbol=code, name=d.names[j], as_of=str(d.dates[i]), as_of_index=int(i),
                price=round(p0, 2),
                horizon=int(H), sigma_pct=round(sigma * 100, 2), lam=LAM, alpha=ALPHA,
                fitted_to=z.get("fitted_to"), n_fit=z.get("fitted_rows"),
                calibrated_at=z.get("calibrated_at"), basis="path_band:EwmaBand",
                points=pts,
                note="中心是零漂移（不预测涨跌）；上下界是该股自身 EWMA 波动放大到 k 期的 80% 分位")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="d")
    ap.add_argument("--H", type=int, default=60)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--ks", default="")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--calibrate", action="store_true", help="只标定 z 并存盘，不跑折")
    a = ap.parse_args()
    ptr = lambda s: [int(x) for x in s.split(",") if x.strip()] or None
    if a.calibrate:
        calibrate_z(a.period, a.H, a.stride)
    else:
        run(a.period, a.H, a.stride, ptr(a.ks), a.folds)
