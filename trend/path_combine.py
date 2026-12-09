# -*- coding: utf-8 -*-
"""V2.7 P1–P3：紫线的 A~E 五组对照 + 全路径验收 + 分数标定。

    A 随机游走            R̂ = 0
    B 只预测大盘          R̂ = β_i · R̂_m,k      （β 用个股对市场的历史敏感度；市场模型见 path_market）
    C 只预测个股超额      R̂ = α̂_k              （现有紫线的口径）
    D 市场 + 个股超额     R̂ = β_i R̂_m,k + α̂_k   （核心改造方案）
    E D + 分数标定        α 先按"分数→实际超额"的单调映射校准，再加市场项

要点：
  · 市场项必须单独通过验收（path_market 的判定），否则强制为 0 —— 不允许人为加趋势；
  · 分数标定只能用**已成熟的历史样本外预测**（拟合段训模型、校准段预测，两段不重叠）；
  · 指标不只报终点：终点 MAE、**全路径 MAE**、方向命中、Rank IC、转折点识别率、相对基准 Skill。

用法：
    python -m trend.path_combine --period w --H 26 --folds 3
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

from trend.data import TrendData  # noqa: E402
from trend.path_model import dense_nodes, make_regressor  # noqa: E402
from trend.path_neutral import xsec_mean, xsec_ic  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")


def _mae(p, a):
    ok = np.isfinite(p) & np.isfinite(a)
    return float(np.mean(np.abs(p[ok] - a[ok])) * 100) if ok.any() else np.nan


def _hit(p, a):
    ok = np.isfinite(p) & np.isfinite(a)
    return float(np.mean((p[ok] > 0) == (a[ok] > 0)) * 100) if ok.any() else np.nan


def _turn_recall(pmat, amat):
    """转折点识别率：实际发生符号切换的节点上，预测也在同一节点切换的比例。"""
    num = den = 0
    for j in range(1, pmat.shape[1]):
        a_prev, a_now = amat[:, j - 1], amat[:, j]
        p_prev, p_now = pmat[:, j - 1], pmat[:, j]
        ok = np.isfinite(a_prev) & np.isfinite(a_now) & np.isfinite(p_prev) & np.isfinite(p_now)
        if ok.sum() < 100:
            continue
        act_turn = (np.sign(a_now) != np.sign(a_prev)) & ok
        pre_turn = (np.sign(p_now) != np.sign(p_prev)) & ok
        num += int((act_turn & pre_turn).sum())
        den += int(act_turn.sum())
    return float(num / den * 100) if den else np.nan


def _iso_fit(p, a):
    """分数→超额收益的单调映射（isotonic），带收缩：样本少时向 0 收缩。"""
    from sklearn.isotonic import IsotonicRegression
    ok = np.isfinite(p) & np.isfinite(a)
    if ok.sum() < 5000:
        return None
    ir = IsotonicRegression(out_of_bounds="clip", increasing=True)
    ir.fit(p[ok], a[ok])
    return ir


def run(period="w", H=26, stride=3, folds=3, seed=0, n_jobs=6, save=True):
    t0 = time.time()
    td = TrendData(period)
    d = td.d
    mh = min(80, max(40, H))
    P = load_or_build_panel(td, H, stride, mh)
    X, didx, jidx, dates = P["X"], P["didx"], P["jidx"], P["dates"]

    # 市场项：读 path_market 的判定，未通过就强制 0
    mk_fp = os.path.join(OUT, f"path_market_{period}_H{H}.json")
    mk = {}
    if os.path.exists(mk_fp):
        mk = json.load(open(mk_fp, encoding="utf-8")).get("verdict") or {}
    market_on = bool(mk.get("enabled"))
    print(f"[combine] {period} H={H} 市场项：{'启用（' + str(mk.get('method')) + '）' if market_on else '未通过验收 → 强制 0'}")

    nodes = [k for k in dense_nodes(H) if 1 <= k <= H]
    Y = {}
    for k in nodes:
        y = np.full(len(didx), np.nan)
        ok = didx + k < d.T
        y[ok] = d.Lg[didx[ok] + k, jidx[ok]] - d.Lg[didx[ok], jidx[ok]]
        Y[k] = y
    Mkt = {k: xsec_mean(Y[k], didx) for k in nodes}
    ud = sorted(set(dates.tolist()))
    n = len(ud)
    test_size = max(2, int(round(n / (folds + 1))))
    res = {"period": period, "H": H, "nodes": nodes, "market_on": market_on, "folds": []}

    for f in range(folds):
        te_start = n - (folds - f) * test_size
        te_end = te_start + test_size
        if te_start < 5:
            continue
        te_dates = ud[te_start:te_end]
        te_m = np.isin(dates, te_dates)
        te_i = int(didx[te_m].min())
        tr_all = didx + H <= te_i
        thr = float(np.quantile(didx[tr_all], 0.8))
        fit_m = tr_all & (didx < thr)
        cal_m = tr_all & (didx >= thr)

        # 逐节点训练（超额目标），并对校准段做单调映射
        pred = {g: np.full((int(te_m.sum()), len(nodes)), np.nan) for g in "ACDE"}
        pred["B"] = np.zeros_like(pred["A"])
        actual = np.full((int(te_m.sum()), len(nodes)), np.nan)
        for ci_, k in enumerate(nodes):
            y = Y[k]
            yneu = y - Mkt[k]
            s = fit_m & np.isfinite(yneu)
            if s.sum() < 20000:
                continue
            mdl = make_regressor(seed=seed, n_jobs=n_jobs)
            mdl.fit(X[s], yneu[s])
            p_te = mdl.predict(X[te_m])
            p_cal = mdl.predict(X[cal_m])
            actual[:, ci_] = y[te_m]
            pred["C"][:, ci_] = p_te
            # 标定：拟合段训的模型 → 校准段预测（样本外）拟合单调映射 → 应用到测试段
            a_cal = yneu[cal_m]
            ir = _iso_fit(p_cal, a_cal)
            pred["E"][:, ci_] = ir.predict(p_te) if ir is not None else p_te
            pred["D"][:, ci_] = p_te        # 市场项为 0，D == C（市场未通过验收）
        # A 随机游走；B 仅大盘。
        # 注意：模型学的是**超额**（个股 − 大盘），而"仅大盘"意味着超额恒为 0，
        # 所以 B 与 A 在数值上必然完全相同（同理 D 与 C：市场项没通过验收，等于不加）。
        # 原来把它们打印成五个不同的模型，读者会以为"加了大盘项有信息"。这里明确标出。
        pred["A"][:] = 0.0

        row = {}
        # 评估口径统一到**超额**：预测是超额，实际也必须先减掉大盘。
        # 原来 `am = actual`（绝对收益），于是 C 的 MAE 里混进了"这只票本身涨了多少"，
        # 与 A（超额=0）不可比，`skill_vs_A` 等于拿超额模型去打绝对基线。
        ex_act = actual - np.array([Mkt[k][te_m] for k in nodes]).T
        for g in "ABCDE":
            pm = pred[g]
            am = ex_act
            ep_mae = _mae(pm[:, -1], am[:, -1])
            full = float(np.nanmean([_mae(pm[:, j], am[:, j]) for j in range(pm.shape[1])]))
            row[g] = dict(endpoint_mae=ep_mae, fullpath_mae=full,
                          hit=_hit(pm[:, -1], am[:, -1]),
                          ex_hit=_hit(pm[:, -1], am[:, -1]),
                          ic=xsec_ic(pm[:, -1], am[:, -1], didx[te_m])[0],
                          turn=_turn_recall(pm, am))
        # 参照：绝对收益口径的零漂移 MAE（只说明"超额 vs 绝对"差多少，不参与 skill）
        row["A"]["abs_mae"] = _mae(np.zeros_like(actual[:, -1]), actual[:, -1])
        for g in "BCDE":
            row[g]["skill_vs_A"] = (1 - row[g]["fullpath_mae"] / row["A"]["fullpath_mae"]) * 100
        res["folds"].append(dict(fold=f + 1, test_dates=[te_dates[0], te_dates[-1]],
                                 n_test=int(te_m.sum()), rows=row))
        print(f"\n折 {f+1}（{te_dates[0]} ~ {te_dates[-1]}）")
        print(f"  {'组':<4}{'终点MAE':>9}{'全路径MAE':>11}{'方向命中':>9}{'超额命中':>9}"
              f"{'RankIC':>8}{'转折识别':>9}{'Skill/A':>9}")
        for g, nm in (("A", "随机游走(超额=0)"), ("B", "仅大盘(超额=0，与 A 同值)"),
                      ("C", "仅超额"), ("D", "大盘+超额(市场项未过验收 → = C)"),
                      ("E", "D+分数标定")):
            r = row[g]
            print(f"  {g:<4}{r['endpoint_mae']:>9.2f}{r['fullpath_mae']:>11.2f}"
                  f"{r['hit']:>8.1f}%{r['ex_hit']:>8.1f}%{r['ic']:>8.3f}{r['turn']:>8.1f}%"
                  + (f"{r['skill_vs_A']:>8.1f}%" if "skill_vs_A" in r else f"{'—':>9}"))

    # 汇总裁定：C/D/E 是否稳定优于 A
    if res["folds"]:
        print("\n=== 汇总 ===")
        for g in "CDE":
            sk = [fd["rows"][g]["skill_vs_A"] for fd in res["folds"]]
            ics = [fd["rows"][g]["ic"] for fd in res["folds"] if np.isfinite(fd["rows"][g]["ic"])]
            print(f"  {g}: 全路径 Skill vs 随机游走 " + " / ".join(f"{x:+.1f}%" for x in sk)
                  + f"　RankIC 均值 {np.mean(ics):+.3f}" if ics else "")
        res["summary"] = {g: dict(skill=[fd["rows"][g]["skill_vs_A"] for fd in res["folds"]],
                                  ic=[fd["rows"][g]["ic"] for fd in res["folds"]]) for g in "CDE"}
    if save:
        fp = os.path.join(OUT, f"path_combine_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--stride", type=int, default=3)
    ap.add_argument("--folds", type=int, default=3)
    a = ap.parse_args()
    run(a.period, a.H, a.stride, a.folds)
