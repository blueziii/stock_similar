# -*- coding: utf-8 -*-
"""V5.3：**换一种走势预测方法**——中心路径的方法擂台（同一折、同一 H 期 purge、同一指标）。

用户问"能不能换一种走势预测方法"。现有紫线是"逐期链式模型 + 500 条残差情景取 medoid"。
本脚本把几个**方法类别**放在同一口径下比（全部只用训练段信息，测试段不参与任何拟合）：

| 方法 | 类别 | 说明 |
|---|---|---|
| `zero` | 基准 | 全程不涨不跌（现有验收里最强的那条） |
| `mean` | 训练段均值路径 | "历史上这类日子之后平均怎么走" |
| `mom` | 动量漂移（收缩） | 用最近 20 期的漂移外推，乘收缩系数 0.3 |
| `ridge` | **直接多期线性** | 一次回归同时输出 k=1..H 整条路径（不是逐期链式） |
| `fpca` | **功能主成分（FPCA）** | 对训练段未来路径做 PCA，取前 3 个主成分，用特征预测主成分得分再重建路径 |
| `fpca_s` | FPCA + 收缩 | 主成分预测乘 0.3（缩到均值，降低方差） |
| `mean_s` | 均值路径 + 收缩 | 同上 |

为什么 FPCA 值得试：它把"整条路径"当成一个整体（平滑、低维），
不像逐期模型那样每期各猜一次、误差互相叠加；这是现有方法没有覆盖的类别。

判据（预注册）：要"换方法有效"，必须**三折逐期 MAE 与终点 MAE 都优于 zero**
（日期块 bootstrap + Holm 校正后仍显著）。

用法：
    python scripts/eval_path_methods_v53.py
    python scripts/eval_path_methods_v53.py --period w --H 26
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
from trend.dir_research import rank_transform  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from eval_xs_path_v42 import _boot_diff, _holm  # noqa: E402

GEARS = [("w", 26), ("w", 13), ("d", 20), ("d", 60)]
NPC = 3            # FPCA 保留的主成分数
SHRINK = 0.3
MAX_TR = 120000


def _ridge_multi(X, Y, lam=1.0):
    """直接多期：一次解 (X'X+λI)B = X'Y，B 是 (p, H)。"""
    p = X.shape[1]
    A = X.T @ X + lam * np.eye(p)
    B = np.linalg.solve(A, X.T @ Y)
    return B


def _pca_paths(Y, ncomp=NPC):
    """对训练段未来路径（已中心化）做 PCA，返回 (mean, basis( ncomp × H ))。"""
    mu = Y.mean(axis=0)
    Z = Y - mu
    # 用协方差矩阵的特征分解（H 很小，很快）
    C = np.cov(Z, rowvar=False)
    w, V = np.linalg.eigh(C)
    idx = np.argsort(w)[::-1][:ncomp]
    B = V[:, idx].T                        # (ncomp, H)
    return mu, B


def run(period="w", H=26, stride=3, seed=0, verbose=True, pg=None):
    td = TrendData(period)
    d = td.d
    T, N = int(d.T), int(d.N)
    P = load_or_build_panel(td, PANEL_H.get(period, H), stride, 60, verbose=False,
                            require_label=False)
    X = np.asarray(P["X"], dtype=np.float32)
    didx, jidx = np.asarray(P["didx"]), np.asarray(P["jidx"])
    Xr = np.clip(np.nan_to_num(rank_transform(X, didx), nan=0.0), -6, 6)
    Lg = np.asarray(d.Lg, dtype=np.float64)
    base = Lg[didx, jidx]
    Y = np.full((didx.size, H), np.nan)
    for k in range(1, H + 1):
        idx = didx + k
        ok = idx <= T - 1
        Y[ok, k - 1] = Lg[idx[ok], jidx[ok]] - base[ok]
    mat = np.isfinite(Y).all(axis=1)
    # 未来 20 期漂移（动量类方法用；因果）
    drift20 = np.full(didx.size, np.nan)
    j20 = didx - 20
    ok20 = j20 >= 0
    drift20[ok20] = base[ok20] - Lg[j20[ok20], jidx[ok20]]
    rng = np.random.default_rng(seed)

    out = dict(period=period, H=H, folds=[], methods=None)
    for fd in _folds(td, H, folds=3, stride=stride,
                     min_hist=max(24, int(1.5 * H)) if period == "m" else max(80, 2 * H)):
        tr = (didx + H <= fd["cal_start"]) & mat
        te = (didx >= fd["start"]) & (didx < fd["end"]) & mat
        if tr.sum() < 8000 or te.sum() < 1500:
            continue
        trr = np.flatnonzero(tr)
        if trr.size > MAX_TR:
            trr = rng.choice(trr, MAX_TR, replace=False)
            trr.sort()
        Xtr, Ytr = Xr[trr], Y[trr]
        Xte, Yte = Xr[te], Y[te]
        dte = didx[te]
        preds = {}
        preds["zero"] = np.zeros_like(Yte)
        mu = Ytr.mean(axis=0)
        preds["mean"] = np.tile(mu, (Yte.shape[0], 1))
        preds["mean_s"] = SHRINK * preds["mean"]
        mo = np.clip(np.nan_to_num(drift20[te], nan=0.0), -0.3, 0.3)
        preds["mom"] = SHRINK * mo[:, None] * (np.arange(1, H + 1) / 20.0)[None, :]
        # 直接多期线性
        B = _ridge_multi(np.column_stack([np.ones(len(Xtr)), Xtr]),
                         (Ytr - mu), lam=float(len(Xtr)) * 0.02)
        pr = np.column_stack([np.ones(len(Xte)), Xte]) @ B + mu
        preds["ridge"] = pr
        # FPCA
        mu_p, basis = _pca_paths(Ytr, NPC)
        scores = (Ytr - mu_p) @ basis.T                    # (n, NPC)
        A = np.column_stack([np.ones(len(Xtr)), Xtr])
        Ate = np.column_stack([np.ones(len(Xte)), Xte])
        Bs = _ridge_multi(A, scores, lam=float(len(Xtr)) * 0.02)
        sc_hat = Ate @ Bs
        preds["fpca"] = mu_p[None, :] + sc_hat @ basis
        preds["fpca_s"] = mu_p[None, :] + SHRINK * (sc_hat @ basis)

        # ---- 评估：逐期 MAE / 终点 MAE，相对 zero 的配对差 ----
        res = {}
        e_zero = np.abs(preds["zero"] - Yte)
        base_pw = e_zero.mean(axis=1)          # 每行的逐期平均误差
        base_end = e_zero[:, -1]
        lo_pw, hi_pw, p_pw = _boot_diff(dte, base_pw, seed=seed)
        for name, P_ in preds.items():
            if name == "zero":
                continue
            e = np.abs(P_ - Yte)
            dpw = e.mean(axis=1) - base_pw
            dend = e[:, -1] - base_end
            l1, h1, p1 = _boot_diff(dte, dpw, seed=seed)
            l2, h2, p2 = _boot_diff(dte, dend, seed=seed)
            res[name] = dict(mse_pw=float(e.mean()), d_pw=float(dpw.mean() * 100),
                             lo_pw=l1 * 100, hi_pw=h1 * 100, p_pw=p1,
                             d_end=float(dend.mean() * 100), lo_end=l2 * 100,
                             hi_end=h2 * 100, p_end=p2)
        names = [k for k in preds if k != "zero"]
        hol_pw = dict(zip(names, _holm(np.array([min(res[k]["p_pw"], 1.0) for k in names]))))
        hol_end = dict(zip(names, _holm(np.array([min(res[k]["p_end"], 1.0) for k in names]))))
        for k in names:
            res[k]["holm_pw"] = float(hol_pw.get(k, np.nan))
            res[k]["holm_end"] = float(hol_end.get(k, np.nan))
        zero_pw = float(e_zero.mean() * 100)
        zero_end = float(base_end.mean() * 100)
        out["folds"].append(dict(idx=int(fd["idx"]), n_te=int(te.sum()),
                                 test=(str(d.dates[int(fd["start"])]),
                                       str(d.dates[int(fd["end"]) - 1])),
                                 zero_pw=zero_pw, zero_end=zero_end, res=res))
        out["methods"] = names
        if verbose:
            print("\n  ── %s H=%d 折%d（%s~%s）测试 %d 行；zero 逐期 %.2fpp / 终点 %.2fpp"
                  % (period, H, fd["idx"], d.dates[int(fd["start"])],
                     d.dates[int(fd["end"]) - 1], te.sum(), zero_pw, zero_end), flush=True)
            print("     %-8s %9s %9s %8s %10s %9s %8s"
                  % ("方法", "逐期Δ", "CI", "p(Holm)", "终点Δ", "CI", "p(Holm)"))
            for k in names:
                v = res[k]
                print("     %-8s %+9.3f [%+7.3f,%+7.3f] %8.3f %+10.3f [%+7.3f,%+7.3f] %8.3f"
                      % (k, v["d_pw"], v["lo_pw"], v["hi_pw"], v["holm_pw"],
                         v["d_end"], v["lo_end"], v["hi_end"], v["holm_end"]), flush=True)
        if pg is not None:
            pg.tick(extra="（%s H=%d 折%d）" % (period, H, fd["idx"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="")
    ap.add_argument("--H", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    gears = [(a.period, a.H)] if (a.period and a.H) else GEARS
    pg = Progress(total=len(gears) * 3, label="进度")
    t0 = time.time()
    outs = []
    for p, h in gears:
        r = run(p, h, 3 if p != "d" else 10, pg=pg)
        if r["folds"]:
            outs.append(r)
    fp = a.out or os.path.join(ROOT, "data", "trend", "path_methods_v53.json")
    json.dump(outs, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pg.finish("方法擂台跑完")

    print("\n" + "=" * 100)
    print("  V5.3 判据：逐期 MAE 与终点 MAE **三折都优于 zero** 且 Holm<0.05，才算「换方法有效」")
    print("=" * 100)
    for r in outs:
        for name in r["methods"]:
            dpw = [f["res"][name]["d_pw"] for f in r["folds"]]
            den = [f["res"][name]["d_end"] for f in r["folds"]]
            ok = (len(dpw) >= 2 and all(x < 0 for x in dpw) and all(x < 0 for x in den)
                  and all(f["res"][name]["holm_pw"] < 0.05 and f["res"][name]["holm_end"] < 0.05
                          for f in r["folds"]))
            print("  %s H=%-3d %-8s 逐期Δ %s | 终点Δ %s  %s"
                  % (r["period"], r["H"], name,
                     " ".join("%+.2f" % x for x in dpw),
                     " ".join("%+.2f" % x for x in den),
                     "✔ 比 zero 更好" if ok else ""))
    print("\n结果写入 %s（用时 %s）" % (fp, fmt_sec(time.time() - t0)))


if __name__ == "__main__":
    main()
