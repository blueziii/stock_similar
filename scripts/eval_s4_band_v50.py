# -*- coding: utf-8 -*-
"""V5.0 S4：**按"预测的趋势剩余时长"给带宽分组标定**——只动带宽，不动中心与形态。

依据（V5.0 S4 可行性，`scripts/probe_s4_band_v50.py` 的结果）：
按预测剩余趋势时长三分组后，现有带宽的覆盖率三折同向偏离——长持续组覆盖不足、
短持续组过宽（90%+，名义 80%）。所以带宽应当随"趋势还能走多久"变化。

做法（全部因果）：
  1. 训练段拟合 S2 模型（预测剩余趋势时长 d̂）；
  2. 训练段按 **d̂ 的三分位** 分组，逐锚点在**每组建模残差** u = |实际超额| / (σ√h) 的
     TARGET 分位，得到分组带宽系数 γ_g(h)（这就是"分组标定"，只用训练段）；
  3. 测试段带宽 = γ_g(d̂) · σ · √h；
  4. 对照（baseline）：全训练段一个常数 γ(h)（即现在的做法）。

验收判据（预注册）：
  · **覆盖率校准误差**（各分组 |实际覆盖 − TARGET| 的均值）三折都要**低于 baseline**；
  · 配对块 bootstrap（按交易日期）的 Δ损失 = |1{覆盖} − TARGET| 差异，CI 上界 < 0；
  · 带宽 MAE（|带宽 − |实际||）**不恶化**（容差 +0.02pp）；
  · 逐折同向 + Holm。

只做实验，不改生产代码。若通过，再谈是否接 `trend/path_band.py`（开关默认关）。

用法：
    python scripts/eval_s4_band_v50.py --all
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "web")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import warnings  # noqa: E402
warnings.filterwarnings("ignore")

from trend.data import TrendData  # noqa: E402
from trend.path_predict import load_or_build_panel, PANEL_H  # noqa: E402
from trend.upside import struct_features  # noqa: E402
from trend.trajectory_forecast import ewma_sigma  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from eval_xs_path_v42 import _boot_diff, _holm, _mkt_index, _excess_labels  # noqa: E402
from eval_structure_v50 import build as build_struct, _lgbm_reg  # noqa: E402

CFG = [("w", 26, 3), ("d", 20, 10)]
ANCHORS = [1, 2, 3, 5, 8, 13, 20, 26]
TARGET = 0.80          # 名义覆盖率
RECENT_FRAC = 0.40     # 近窗标定：只用训练段最后 40% 的唯一时点（写死条数会因折不同而失效）
NG = 3                 # 分几组
MIN_G = 2000           # 每组最少样本（不够就退回全局 γ）


def run(period="w", H=26, stride=3, seed=0, verbose=True, pg=None):
    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, PANEL_H.get(period, H), stride, 40, require_label=False)
    X = np.asarray(P["X"], dtype=np.float32)
    didx, jidx = np.asarray(P["didx"]), np.asarray(P["jidx"])
    S, _ = struct_features(d, didx, jidx, H)
    XS = np.clip(np.nan_to_num(np.column_stack([X, S]), nan=0.0, posinf=0.0, neginf=0.0),
                 -1e6, 1e6)
    tb = build_struct(td, H, stride)
    dur = tb["dur"]
    Lg = np.asarray(d.Lg, dtype=np.float64)
    mkt = _mkt_index(Lg)
    anchors = [k for k in ANCHORS if k <= H]
    labs = _excess_labels(Lg, mkt, didx, jidx, anchors)
    sig = ewma_sigma(d, period)
    sig_v = sig[didx, jidx]
    dates = np.asarray([str(x) for x in d.dates], dtype=object)[didx]
    base_ok = np.isfinite(dur) & np.isfinite(sig_v) & (sig_v > 0)

    res = dict(period=period, H=H, stride=stride, target=TARGET, folds=[])
    if verbose:
        print("\n=== S4 %s H=%d（名义覆盖 %.0f%%，%d 组）==="
              % (period, H, TARGET * 100, NG), flush=True)

    for fd in _folds(td, H, folds=3, stride=stride, min_hist=max(80, 2 * H)):
        tr = (didx + H <= fd["cal_start"]) & base_ok
        te = (didx >= fd["start"]) & (didx < fd["end"]) & base_ok
        if tr.sum() < 20000 or te.sum() < 3000:
            print("  折%d 样本不足（%d/%d）" % (fd["idx"], tr.sum(), te.sum()), flush=True)
            continue
        te_rows = np.flatnonzero(te)

        # ---- 1) 预测剩余趋势时长（训练段拟合）----
        p_tr = _lgbm_reg(XS[tr], dur[tr], XS[tr], seed=seed)      # 训练段内预测（防泄漏只用训练段）
        p_te = _lgbm_reg(XS[tr], dur[tr], XS[te], seed=seed)
        cuts = np.quantile(p_tr, np.linspace(0, 1, NG + 1)[1:-1])
        g_tr = np.digitize(p_tr, cuts)
        g_te = np.digitize(p_te, cuts)

        # 带宽标定可以用**测试段之前的全部历史**（含标定段，标定段只是不能用于训练模型）——
        # 之前只用了 didx+H ≤ cal_start，周线折 1 只剩 11 个唯一时点，γ 估得极不稳。
        tr_all = (didx + H <= fd["start"]) & base_ok
        tr_dates = np.unique(didx[tr_all])
        kk = max(30, int(RECENT_FRAC * tr_dates.size))
        recent_dates = tr_dates[-kk:] if tr_dates.size > kk else tr_dates
        tr_recent = tr_all & np.isin(didx, recent_dates)
        out = dict(idx=int(fd["idx"]), n_tr=int(tr.sum()), n_te=int(te.sum()),
                   n_recent=int(tr_recent.sum()),
                   cuts=[float(x) for x in cuts],
                   test=(str(d.dates[int(fd["start"])]), str(d.dates[int(fd["end"]) - 1])),
                   per_anchor={}, agg={})
        L = {v: [] for v in ("v0", "v1", "v2", "v3")}
        W = {v: [] for v in ("v0", "v1", "v2", "v3")}
        DP = []
        calib = {v: [] for v in ("v0", "v1", "v2", "v3")}
        rng_grp = {v: [] for v in ("v0", "v1", "v2", "v3")}
        cov_all = {v: [] for v in ("v0", "v1", "v2", "v3")}

        for k in anchors:
            u_tr = np.abs(labs[k][tr]) / (sig_v[tr] * np.sqrt(k))
            ok_tr = np.isfinite(u_tr)
            if ok_tr.sum() < 5000:
                continue
            gam_all = float(np.quantile(u_tr[ok_tr], TARGET))
            gam_g = np.full(NG, np.nan)
            for g in range(NG):
                m = ok_tr & (g_tr == g)
                if m.sum() >= MIN_G:
                    gam_g[g] = float(np.quantile(u_tr[m], TARGET))
            if not np.isfinite(gam_g).all():
                gam_g = np.where(np.isfinite(gam_g), gam_g, gam_all)
            # 近窗常数 γ（同一口径，但只用训练段最后 RECENT_FRAC 比例的时点）
            u_re = np.abs(labs[k][tr_recent]) / (sig_v[tr_recent] * np.sqrt(k))
            ok_re = np.isfinite(u_re)
            gam_re = (float(np.quantile(u_re[ok_re], TARGET)) if ok_re.sum() >= 2000 else gam_all)

            act = np.abs(labs[k][te])
            ok = np.isfinite(act)
            if ok.sum() < 2000:
                continue
            sp = sig_v[te] * np.sqrt(k)
            bands = dict(
                v0=gam_all * sp,                                  # 现状：全训练常数
                v1=gam_g[np.clip(g_te, 0, NG - 1)] * sp,          # S4：分组
                v2=gam_re * sp,                                   # 只换近窗常数
                v3=gam_re * (gam_g[np.clip(g_te, 0, NG - 1)] / gam_all) * sp)  # 近窗 + 分组

            def _cov_by(mask_cov, mask_ok):
                o = []
                for g in range(NG):
                    m = mask_ok & (g_te == g)
                    o.append(float(np.mean(mask_cov[m])) if m.sum() >= 200 else float("nan"))
                return o

            per = dict(gamma_all=gam_all, gamma_grp=[float(x) for x in gam_g], gamma_recent=gam_re)
            for v, band in bands.items():
                cov = ok & (act <= band)
                cvg = _cov_by(cov, ok)
                fin = [c for c in cvg if np.isfinite(c)]
                calib[v].append(float(np.mean([abs(c - TARGET) for c in fin])) if fin else float("nan"))
                rng_grp[v].append(float(max(fin) - min(fin)) if len(fin) >= 2 else float("nan"))
                cov_all[v].append(float(np.mean(cov[ok])))
                L[v].append(np.abs(cov[ok].astype(float) - TARGET))
                W[v].append(band[ok])
                per["cov_" + v] = [float(x) for x in cvg]
                per["cov_all_" + v] = float(np.mean(cov[ok]))
                per["mae_w_" + v] = float(np.mean(np.abs(band[ok] - act[ok])))
            out["per_anchor"][str(k)] = per
            DP.append(dates[te_rows[ok]])

        if not DP:
            continue
        dd = np.concatenate(DP)
        L0 = np.concatenate(L["v0"])
        agg = dict()
        for v in ("v1", "v2", "v3"):
            Lv = np.concatenate(L[v])
            lo, hi, pv = _boot_diff(dd, Lv - L0, seed=seed)
            agg[v] = dict(delta_loss=float((Lv - L0).mean()), ci=[lo, hi], p=pv,
                          calib=float(np.nanmean(calib[v])),
                          range_grp=float(np.nanmean(rng_grp[v])),
                          cov=float(np.mean(cov_all[v])),
                          width=float(np.concatenate(W[v]).mean() * 100),
                          delta_width=float((np.concatenate(W[v]) - np.concatenate(W["v0"])).mean() * 100))
        agg["v0"] = dict(calib=float(np.nanmean(calib["v0"])), range_grp=float(np.nanmean(rng_grp["v0"])),
                         cov=float(np.mean(cov_all["v0"])),
                         width=float(np.concatenate(W["v0"]).mean() * 100))
        out["agg"] = agg
        res["folds"].append(out)
        if verbose:
            print("\n  ── S4 %s H=%d 折 %d：训练 %d / 测试 %d（%s~%s）分组切点 %s"
                  % (period, H, out["idx"], out["n_tr"], out["n_te"], out["test"][0],
                     out["test"][1], ["%.1f" % c for c in out["cuts"]]), flush=True)
            print("     %-6s %24s %24s %24s" % ("锚点", "V0 现状(常数)", "V1 分组(S4)", "V2 近窗常数"))
            for k in anchors:
                v = out["per_anchor"].get(str(k))
                if not v:
                    continue
                f = lambda key: "/".join("%.1f" % (x * 100) for x in v.get(key, []))
                print("     %-6d %24s %24s %24s" % (k, f("cov_v0"), f("cov_v1"), f("cov_v2")), flush=True)
            a = out["agg"]
            print("     汇总（名义 %.0f%%）：" % (TARGET * 100), flush=True)
            for v, name in (("v0", "现状 常数"), ("v1", "S4 分组"), ("v2", "近窗常数"), ("v3", "近窗+分组")):
                av = a[v]
                extra = "" if v == "v0" else ("  Δ损失 %+.4f CI[%+.4f,%+.4f] p=%.3f"
                                              % (av["delta_loss"], av["ci"][0], av["ci"][1], av["p"]))
                print("       %-10s 全局覆盖 %.1f%%  组间极差 %.2fpt  校准误差 %.4f  带宽 %.2f%%%s"
                      % (name, av["cov"] * 100, av["range_grp"] * 100, av["calib"], av["width"], extra),
                      flush=True)
        if pg is not None:
            pg.tick(extra="（S4 %s H=%d 折%d）" % (period, H, out["idx"]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = CFG if a.all else [(a.period, a.H, 3)]
    pg = Progress(total=len(cfg) * 3, label="进度")
    t0 = time.time()
    out = []
    for p, h, st in cfg:
        r = run(p, h, st, pg=pg)
        if r and r["folds"]:
            out.append(r)
    fp = a.out or os.path.join(ROOT, "data", "trend", "s4_band_v50.json")
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pg.finish("S4 跑完")

    print("\n" + "=" * 108)
    print("  S4 判据（预注册）：三折「校准误差 |实际−名义|」都更低 + CI 上界<0 + 带宽不恶化 + Holm")
    print("=" * 108)
    keys, pv = [], []
    for r in out:
        for v in ("v1", "v2", "v3"):
            keys.append((r["period"], r["H"], v))
            pv.append(float(np.median([f["agg"][v]["p"] for f in r["folds"]])))
    adj = _holm(np.array(pv)) if pv else np.array([])
    labels = {"v1": "S4分组", "v2": "近窗常数", "v3": "近窗+分组"}
    for i, (p, h, v) in enumerate(keys):
        r = [x for x in out if x["period"] == p and x["H"] == h][0]
        fs = [f["agg"] for f in r["folds"]]
        n = len(fs)
        ok_cal = sum(1 for a in fs if a[v]["calib"] < a["v0"]["calib"])
        ok_ci = sum(1 for a in fs if a[v]["ci"][1] < 0)
        ok_w = sum(1 for a in fs if a[v]["delta_width"] <= 0.02)
        passed = (n >= 2 and ok_cal == n and ok_ci == n and ok_w == n and adj[i] < 0.05)
        # 附：组间极差是否缩小（S4 自己的靶子）
        rng_better = sum(1 for a in fs if a[v]["range_grp"] < a["v0"]["range_grp"] - 0.002)
        print("  %s H=%-3d %-8s 校准更低 %d/%d  显著更低 %d/%d  带宽不恶化 %d/%d  组间极差缩小 %d/%d"
              "  Holm p=%.4f → %s"
              % (p, h, labels[v], ok_cal, n, ok_ci, n, ok_w, n, rng_better, n, adj[i],
                 "✔通过" if passed else "不通过"))
    print("\n结果写入 %s（用时 %s）" % (fp, fmt_sec(time.time() - t0)))


if __name__ == "__main__":
    main()
