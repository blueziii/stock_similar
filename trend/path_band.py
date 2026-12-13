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
# EWMA 衰减**按周期**（0.94 是日频口径；周线实测 0.988 最准，见 prediction_v2/baseline.py 注释）
LAM = 0.94                  # 兼容旧调用；实际取值走 LAM_BY_PERIOD
LAM_BY_PERIOD = {"d": 0.94, "w": 0.988, "m": 0.99}
ALPHA = 0.2                 # 名义覆盖率 80%
Z_SMOOTH = 5                # z 序列滑动平均窗口（只平滑参数，不动数据）
# 按时间分版本标定（因果）：每版只用 as_of 当时已成熟的样本
MIN_Z_ROWS = 5000           # 一版至少要这么多行成熟样本
MAX_Z_ROWS = 200000         # 单版抽样上限（分位数对样本量不敏感）
N_Z_VERSIONS = 6            # 版本数
# 标定口径版本：z 的算法、平滑窗口、分版本逻辑任一改动都要 bump
BAND_VERSION = "band-v3.0-2026-12"


def band_payload(td, H, stride=None):
    """z 标定结果能不能复用的全部输入。"""
    from trend import ENGINE_VERSION
    from trend.path_predict import data_sig
    from trend.data import FEATURE_ORDER
    stride = stride or {"d": 10, "w": 3, "m": 1}.get(td.period, 3)
    # λ 必须记**实际用的那个**（按周期取值）：签名里仍写常量 LAM 的话，
    # 把 λ 从 0.94 改成本周期的值之后旧标定会被判"还有效"，标签页继续用旧 σ（这正是"签名漏项"）
    lam = float(LAM_BY_PERIOD.get(td.period, LAM))
    return "|".join([BAND_VERSION, ENGINE_VERSION, td.period, str(int(H)),
                     "stride=%d" % int(stride), "alpha=%s" % ALPHA, "lam=%s" % lam,
                     "smooth=%d" % Z_SMOOTH, ",".join(FEATURE_ORDER), data_sig(td)])


def band_sig(td, H, stride=None):
    return hashlib.md5(band_payload(td, H, stride).encode("utf-8")).hexdigest()


def winkler(y, lo, hi, alpha=ALPHA):
    """区间分数（越小越好）。"""
    w = hi - lo
    pen = np.where(y < lo, lo - y, np.where(y > hi, y - hi, 0.0))
    return float(np.mean(w + (2.0 / alpha) * pen))


def ewma_vol(d, lam=None):
    """个股自身 EWMA 波动（只用 t 及之前的收益）：返回 (T, N)，与 d.Lg 对齐。

    `lam=None` → 按周期取 `LAM_BY_PERIOD`（周线 0.988 / 月线 0.99 / 日线 0.94）。
    """
    if lam is None:
        lam = float(LAM_BY_PERIOD.get(d.period, LAM))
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
    # σ 口径：收盘价 EWMA（V5.2 曾试过 close×Garman-Klass 混合 σ，
    # 实验口径下窄 2%~12%，但**生产口径实测反而宽 0.3%~6.3%**（同为 80% 覆盖），
    # 已回退，见 docs/experiments.md 的 V5.2 章节）
    VOL = ewma_vol(d)
    vol_row = VOL[P["didx"], P["jidx"]]
    print(f"[band] {period} H={H} stride={stride}：{len(X):,} 行，k = {ks}，折数 {folds}")

    uniq = np.unique(didx)
    n = len(uniq)
    res = {"period": period, "H": H, "stride": stride, "ks": [int(k) for k in ks],
           "folds": [], "alpha": ALPHA, "lam": LAM}
    for f in range(folds):
        # 扩展窗口：前 40% 时点留给初始训练，剩下的均分成 `folds` 段做滚动测试。
        # 原来写死 `0.4 + 0.2*f`（只对 folds=3 成立）：folds=4 时 te_lo 会算到 n → IndexError，
        # folds=2 时最近的那 20% 永远进不了测试段，verdict 却照报 status="ok"。
        nf = max(2, int(folds))
        step = (1.0 - 0.4) / nf
        te_lo = int(round(n * (0.4 + step * f)))
        te_hi = min(int(round(n * (0.4 + step * (f + 1)))), n - 1)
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
            # 注意：ewma_vol() 返回的已经是**每期 σ**（它内部做了 sqrt(var)），
            # 这里不能再开一次根号——原写成 np.sqrt(vtr) 得到的是 σ^0.5，
            # 与 calibrate_z 的 `u = r/(sig*√k)` 不是一个口径，且 √σ 会压缩截面波动差异
            # （高波动股带偏窄、低波动股偏宽），而聚合覆盖率看起来仍在 80% 附近，不会暴露。
            vb = np.maximum(vtr[oktr], 1e-12) * np.sqrt(k)
            ub = ytr / vb
            zb_lo, zb_hi = np.percentile(ub, [10, 90])
            vbe = np.maximum(vte[okte], 1e-12) * np.sqrt(k)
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
        # 覆盖率必须**单独**设闸门：Winkler 天然奖励更窄的区间，
        # 只看"每折 Winkler 更小"会让一条覆盖 71% 的"80% 带"通过验收
        # （存档里 d/H60 就是 status="ok" 而实测覆盖 76.97%）。
        cov_ok = bool(0.68 * 100 <= cov <= 0.92 * 100)
        res["verdict"] = dict(
            status="ok",
            c_beats_const_all_folds=bool(c_beats_a),
            c_beats_ewma_all_folds=bool(c_beats_b),
            mean_cov_C=round(cov, 2),
            coverage_ok=cov_ok,
            enabled=bool(c_beats_a and c_beats_b and cov_ok),
            note=("尺度模型在每一折都优于常数区间与 EWMA，且实测覆盖落在 68%~92% → "
                  "不确定性范围可以做成条件区间"
                  if (c_beats_a and c_beats_b and cov_ok) else
                  ("覆盖 %.1f%% 偏离名义 80%% 太多（或某折不胜基线）→ 分位带不应上线" % cov
                   if (c_beats_a and c_beats_b) else
                   "尺度模型没有在每一折都优于基线 → 分位带不应上线（画出来会误导）")))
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


def _smooth(a, w=Z_SMOOTH):
    if len(a) <= w:
        return a.copy()
    pad = np.r_[np.full(w // 2, a[0]), a, np.full(w // 2, a[-1])]
    return np.convolve(pad, np.ones(w) / w, mode="valid")


def _z_table(d, ii, jj, sig, H, rng=None):
    """用给定的一批 (时点, 股票, σ) 算 z_k 表（10%/90% 分位，逐 k 平滑）。

    `ii + H` 必须都已成熟（调用方保证）。样本超过 MAX_Z_ROWS 时抽样——分位数对
    样本量的敏感度很低，20 万行已经足够稳。
    """
    if rng is not None and ii.size > MAX_Z_ROWS:
        sel = rng.choice(ii.size, size=MAX_Z_ROWS, replace=False)
        sel.sort()
        ii, jj, sig = ii[sel], jj[sel], sig[sel]
    base = d.Lg[ii, jj].astype(np.float64)
    z = []
    for k in range(1, H + 1):
        r = d.Lg[ii + k, jj].astype(np.float64) - base
        u = r / (sig * np.sqrt(k))
        u = u[np.isfinite(u)]
        if u.size < 100:
            z.append(dict(k=k, z_lo=float("nan"), z_hi=float("nan"), n=int(u.size)))
            continue
        lo, hi = np.percentile(u, [ALPHA * 100 / 2, 100 - ALPHA * 100 / 2])
        z.append(dict(k=k, z_lo=float(lo), z_hi=float(hi), n=int(u.size)))
    zl = np.array([q["z_lo"] for q in z], dtype=float)
    zh = np.array([q["z_hi"] for q in z], dtype=float)
    ok = np.isfinite(zl) & np.isfinite(zh)
    if ok.any():                              # 只平滑有效段
        idx = np.flatnonzero(ok)
        zl_f = zl.copy()
        zh_f = zh.copy()
        zl_f[idx] = _smooth(zl[idx])
        zh_f[idx] = _smooth(zh[idx])
    else:
        zl_f, zh_f = zl, zh
    for q, a, b in zip(z, zl_f, zh_f):
        q["z_lo_raw"], q["z_hi_raw"] = q["z_lo"], q["z_hi"]
        q["z_lo"], q["z_hi"] = float(a), float(b)
    return z


def calibrate_z(period="d", H=60, stride=None, seed=0, verbose=True):
    """把 z_k 标定出来并存盘：z_k = R_{t,k} / (σ_EWMA·√k) 的 10%/90% 分位。

    **按时间分版本**（V3.4 起的口径）：
    第 v 版只用 `i + H <= as_of_max_v` 的样本标定，所以回看历史时点只能用"当时已成熟"的分位数。
    以前只存一版（用全量成熟样本），结果是 2024 年的波动带里混进了 2025/2026 的波动信息。

    版本切点从"能凑够 MIN_Z_ROWS 行的第一个成熟时刻"起等距取 N_Z_VERSIONS 个；
    查询走 `z_for(td, H, as_of_index)`，取 `as_of_max <= as_of` 的最后一版；
    as_of 早于第一版就返回 None——不拿全量 z 顶替。

    面板走 `load_or_build_panel` 的落盘缓存（require_label=False，不截断最新行情）。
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
    mature = i + H < d.T                      # 标签成熟
    sig = VOL[i[mature], j[mature]]
    ok = np.isfinite(sig) & (sig > 0)
    sig, ii, jj = sig[ok], i[mature][ok], j[mature][ok]
    if ii.size < MIN_Z_ROWS:
        raise RuntimeError("成熟样本太少（%d 行），无法标定波动带" % ii.size)
    rng = np.random.default_rng(seed)
    mature_at = ii + H                        # 每行的成熟时刻

    # 版本切点：从"够 MIN_Z_ROWS 行的第一个成熟时刻"到最后一期，等距取 N_Z_VERSIONS 个
    ms = np.sort(mature_at)
    first_ok = int(ms[min(MIN_Z_ROWS, ms.size) - 1])
    last = int(d.T - 1)
    if first_ok > last:
        first_ok = last
    cuts = sorted({int(round(c)) for c in np.linspace(first_ok, last, N_Z_VERSIONS)})
    versions = []
    for c in cuts:
        m = mature_at <= c
        if int(m.sum()) < MIN_Z_ROWS:
            continue
        zt = _z_table(d, ii[m], jj[m], sig[m], H, rng=rng)
        versions.append(dict(as_of_max=int(c), as_of_date=str(d.dates[min(c, d.T - 1)]),
                             n=int(m.sum()), z=zt))
    if not versions:
        raise RuntimeError("没有一个版本凑够 %d 行成熟样本" % MIN_Z_ROWS)

    latest = versions[-1]
    out = dict(period=period, H=H, stride=stride, alpha=ALPHA, lam=LAM,
               z_smooth=Z_SMOOTH, version=BAND_VERSION,
               sig=band_sig(td, H, stride), sig_payload=band_payload(td, H, stride),
               fitted_rows=int(sig.size),
               fitted_from=str(d.dates[int(i.min())]), fitted_to=str(d.dates[int(i.max())]),
               calibrated_at=time.strftime("%Y-%m-%d %H:%M"),
               versions=versions,                 # ← 按时间分版本（因果查询用这个）
               n_versions=len(versions),
               z=latest["z"])                     # 兼容字段：最新一版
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
        print(f"[band] 标定 {period} H={H}：成熟样本 {sig.size:,} 行，"
              f"{len(versions)} 个时间版本 {versions[0]['as_of_date']} ~ {versions[-1]['as_of_date']}")
        for r in latest["z"]:
            if r["k"] in ks:
                print(f"  k={r['k']:>3}  z_lo {r['z_lo']:+.3f}  z_hi {r['z_hi']:+.3f}"
                      f"  → 80% 区间约 ±{abs(r['z_lo'])*100:.1f}%·σ√k")
        print(f"  已写入 {fp}")
    return out


def try_z(period, H, td=None, stride=None):
    """只读已标定的 z（多版本）：签名对不上（数据更新过/口径变过）就返回 None。

    返回的 dict 里 `versions` 是**按时间分版本**的标定结果（见 calibrate_z），
    查询某个历史时点要用 `z_for()`，不要直接用最新那版。
    """
    fp = _zfile(period, H)
    if not os.path.exists(fp):
        return None
    try:
        obj = json.load(open(fp, encoding="utf-8")) or {}
    except Exception:
        return None
    z = obj.get("production_z")
    if not z:
        return None
    vers = z.get("versions")
    if not vers or len(vers[0].get("z") or []) != int(H):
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
    # cov_scale 存在文件顶层（与 production_z 同级），要随 z 一起交给调用方，
    # 否则 z_for 读不到 → 月线的带宽放大系数永远不生效（实测踩过这个坑）。
    try:
        cs = obj.get("cov_scale")
        if cs is not None:
            z = dict(z)
            z["cov_scale"] = float(cs)
    except (TypeError, ValueError):
        pass
    # 按"波动状态"的 σ 放大系数（V5.0 条件覆盖率修正，目前只有 d60 配了）
    vs = obj.get("cov_scale_vol")
    if vs:
        if not isinstance(z, dict) or "cov_scale" not in z:
            z = dict(z)
        z["cov_scale_vol"] = vs
    return z


def vol_scale_for(td, H, i, js=None):
    """按**该股当时的短周期波动状态**给出 σ 放大系数（只对标定文件里配了 `cov_scale_vol` 的档位生效）。

    为什么需要（V5.0 条件覆盖率实测）：d 60 这一档在**低波动状态**下覆盖率只有
    79.0% / 68.9% / 76.7%（三折），高波动状态 87.6% / 83.5% / 84.3%。
    原因是 EWMA σ 只看历史，而波动是均值回归的——低波之后常跟扩张，σ 系统性低估幅度。
    系数在 `scripts/solve_vol_scale.py` 里用**折 1+2 拟合、折 3 留出验证**
    （低波 73.8→79.9、中 79.5→80.4、高 85.7→80.2；留出折跨度 7.3pt→4.0pt）。

    返回标量（`js` 给单只股票）或与 `js` 等长的数组。
    """
    z = try_z(td.period, H, td=td)
    vs = (z or {}).get("cov_scale_vol")
    if not vs:
        return 1.0
    brk = [float(b) for b in (vs.get("breaks") or [])]
    sc = [float(s) for s in (vs.get("scales") or [])]
    if not sc or len(sc) != len(brk) + 1:
        return 1.0
    d = td.d
    lo = max(0, int(i) - 4)
    seg = np.asarray(d.Lg[lo:int(i) + 1, :], dtype=np.float64)
    if seg.shape[0] < 3:
        return 1.0 if js is None else np.ones(len(np.atleast_1d(js)))
    r = np.diff(seg, axis=0)
    rv5 = np.nanstd(r, axis=0)
    g = np.zeros(rv5.shape, dtype=np.int8)
    for b in brk:
        g = g + (rv5 > b).astype(np.int8)
    out = np.asarray([sc[int(x)] for x in g], dtype=np.float64)
    out = np.where(np.isfinite(rv5), out, 1.0)
    if js is None:
        return 1.0
    return out[np.asarray(js)]


def z_for(td, H, as_of_index, stride=None):
    """**因果**取 z：只用"标定截止时点 <= as_of"的那一版。

    以前 ewma_band() 不管 as_of 都拿最新一版 z（用全量成熟样本标定的），
    于是回看 2024 年的波动带时，边界分位数里混进了 2025、2026 才发生的波动。
    现在每版 z 只用 `i + H <= 标定截止时点` 的样本，取 `as_of_max <= as_of` 的最后一版。
    找不到合适的版本（as_of 太早、当时还凑不够成熟样本）就返回 None，**不拿全量 z 顶替**。

    `cov_scale`（V5.0-S4/A）：标定文件里可以带一个带宽放大系数，用来把**实测覆盖率**
    拉回名义值。目前只有月线需要（实测 m_1 76.9% / m_3 74.8% / m_6 73.7% / m_12 70.1% /
    m_24 65.3%，名义 80%——月线只有 96 个时点、标定样本太少导致 z 表系统性偏窄）。
    系数由 `scripts/solve_monthly_scale.py` 求解：m_1/3/6/12 拟合 s(H)=1.099+0.0198·H，
    **m_24 留出验证 65.3% → 80.9%**。日线/周线实测都在 ±2.1pt 内，不需要这个系数。
    """
    z = try_z(td.period, H, td=td, stride=stride)
    if not z:
        return None
    best = None
    for v in z.get("versions") or []:
        try:
            if int(v["as_of_max"]) <= int(as_of_index):
                best = v
        except Exception:
            continue
    if best is None:
        return None
    # 带宽放大系数随 z 版本一起走（没有就是 1.0）
    try:
        s = float(z.get("cov_scale") or 1.0)
    except (TypeError, ValueError):
        s = 1.0
    if abs(s - 1.0) > 1e-9 and best.get("z"):
        best = dict(best)
        best["z"] = [dict(q, z_lo=float(q["z_lo"]) * s, z_hi=float(q["z_hi"]) * s)
                     for q in best["z"]]
    best["cov_scale"] = s
    return best


def ensure_z(period, H, td=None, stride=None):
    """取已标定的 z；没有或已过期就现标（面板走落盘缓存，几秒），保证接口随时可用。"""
    z = try_z(period, H, td=td, stride=stride)
    if z is not None:
        return z
    return calibrate_z(period, H, stride, verbose=False)


def _verify_cov(td, H):
    """从验收产物里读该档位的**样本外**实测覆盖率（三折均值），读不到返回 (None, None)。

    标称 80% 只是名义值：审计实测 67%~74%。页面上必须能看见真实覆盖率，
    不能把"80% 区间"当成"80% 可靠"。这里只读 `path_band_*.json` 的 verdict，不重跑验收。
    """
    try:
        fp = os.path.join(OUT, f"path_band_{td.period}_H{int(H)}.json")
        if not os.path.exists(fp):
            return None, None
        with open(fp, encoding="utf-8") as fh:
            d = json.load(fh)
        v = d.get("verdict") or {}
        cov = v.get("mean_cov_C")
        if cov is None:
            return None, None
        cov = float(cov)
        # 闸门**本地重算**：老产物里没有 coverage_ok 字段，不能靠 `v.get(...)` 猜（None 会被当成 False）
        cov_ok = 68.0 <= cov <= 92.0
        beat = bool(v.get("c_beats_const_all_folds")) and bool(v.get("c_beats_ewma_all_folds"))
        note = (f"三折样本外实测覆盖率 {cov:.1f}%（名义 80%，"
                + ("在 68%~92% 内" if cov_ok else "**超出 68%~92%**")
                + ("；尺度模型每折都优于基线" if beat
                   else "；但尺度模型并非每折都优于基线 → 只作参考带，未获验收")
                + "）")
        return cov, note
    except Exception:
        return None, None


def ewma_band(td, code, H=60, as_of_index=None):
    """给一只股票、一个时点，算出"零漂移中心 + EWMA 波动带"的价格路径。

    中心 = 当前价（不涨不跌）；边界 = 当前价 × exp(z_k · σ · √k)，
    σ 是该股自己的 EWMA(λ=0.94) 波动（只用 as_of 及之前的收益），
    z_k 取**该时点当时能看到的那一版**标定（`z_for`）。
    拿不到因果版本时返回 None（调用方必须处理，不要用全量 z 兜底）。
    """
    d = td.d
    j = int(d.idx[code])
    from trend.path_predict import snap_index
    i = snap_index(d, j, as_of_index)      # 吸附到 ≤ as_of 的最后一根有效 K 线（停牌/次新股）
    if i is None:
        return None
    p0 = float(np.exp(d.Lg[i, j]))
    # 该股自己的 EWMA 波动（截到 i），λ 按周期取（与 calibrate_z 里的 ewma_vol 必须一致，
    # 否则标定与出带用的是两个不同的 σ）
    lam = float(LAM_BY_PERIOD.get(td.period, LAM))
    r = np.diff(d.Lg[:i + 1, j]).astype(np.float64)
    var = np.nan
    for v in r:
        if not np.isfinite(v):
            continue
        var = v ** 2 if not np.isfinite(var) else lam * var + (1 - lam) * v ** 2
    sigma = float(np.sqrt(var)) if np.isfinite(var) and var > 0 else np.nan
    zv = z_for(td, H, i)
    if zv is None:
        return None
    # 按波动状态的 σ 调整（只有配了 cov_scale_vol 的档位才不为 1）
    vs_scale = float(vol_scale_for(td, H, i, [j])[0]) if zv.get("cov_scale_vol") else 1.0
    if np.isfinite(sigma) and abs(vs_scale - 1.0) > 1e-9:
        sigma = sigma * vs_scale
    zz = {(int(q["k"])): (float(q["z_lo"]), float(q["z_hi"])) for q in zv["z"]}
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
                horizon=int(H), sigma_pct=round(sigma * 100, 2), lam=lam, alpha=ALPHA,
                z_version_date=zv.get("as_of_date"),      # 这次用的是哪一版标定
                z_version_max=int(zv.get("as_of_max")),
                z_version_rows=zv.get("n"),
                # 标称 80% ≠ 实际可靠程度：把该档位的**实测**覆盖率一起吐出来
                nominal_cov=80,
                measured_cov_pct=_verify_cov(td, H)[0],
                coverage_note=_verify_cov(td, H)[1],
                cov_scale=zv.get("cov_scale", 1.0),
                cov_vol_scale=round(float(vs_scale), 4),
                calibrated_at=time.strftime("%Y-%m-%d %H:%M"),
                basis="path_band:EwmaBand", points=pts,
                note=("中心是零漂移（不预测涨跌）；上下界是该股自身 EWMA 波动放大到 k 期的 "
                      "80% 分位，分位数只用 as_of 当时已成熟的样本标定。"
                      "标称 80% 不等于实测覆盖率，以 measured_cov_pct 为准"))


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
