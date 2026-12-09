# -*- coding: utf-8 -*-
"""方向/路径验收面板（用户复核 P0）。

把"紫线准不准"拆成两个**互不替代**的指标，分别验收：

  一、方向准确率 —— 预测期末方向（相对起点涨/跌）是否正确
      · 全样本准确率（单独公布，不设门槛）
      · **高置信度准确率**：只统计模型最有把握的一部分，同时报**覆盖率**
      · 阶段目标：高置信度准确率 ≥ 70% **且** 覆盖率 ≥ 30%
      · 判定必须在**三个时间折**上分别成立，不允许"牛市 85% / 熊市 35% 合成 70%"
        → 附带按市场环境（牛/熊/震荡 × 高/低波动）分组

  二、路径误差 —— 未来每个时点的紫线与真实收盘价的偏差
      · 必须优于**零漂移**（flat）与**历史均值**两个基准
      · 由 `trend/path_sim_eval.py` 与 `scripts/validate_oos.py` 负责（本脚本只做方向）

为什么必须按覆盖率报：股票走势大部分时间不可预测，模型"有把握时才算"是正当做法，
但那样准确率会随覆盖率上升而下降 —— 只报 70% 不报覆盖率等于没说。

切分与统计（与 docs/dir-research-protocol.md 一致）：
  · 按**唯一观测日**切扩展窗口，训练只用 `didx + H <= 折起点`（H 期 purge）
  · 置信度阈值只用**训练段之后、测试段之前**的标定段选（不看测试段）
  · 准确率的置信区间按**时点整块** bootstrap（同一天几千只股票高度相关）

用法：
    python scripts/eval_trend_path.py --periods w,d --horizons 5,13,20,26,60 --folds 3
    python scripts/eval_trend_path.py --period w --horizons 13 --folds 3 --save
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
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402
from trend.validate import fit_predict  # noqa: E402
from trend.dir_research import build_labels, rank_transform  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")
COVS = (0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 1.00)


def _folds(td, H, folds=3, stride=4, min_hist=80):
    ud = np.unique(np.arange(min_hist, td.T - H - 1))
    ud = ud[::stride]
    if len(ud) < (folds + 2) * 5:
        return []
    cuts = np.array_split(ud, folds + 2)          # 第 0 段训练、第 1 段标定、其后测试
    out = []
    for b in range(2, folds + 2):
        out.append(dict(idx=b - 1, cal_start=int(cuts[1][0]),
                        start=int(cuts[b][0]),
                        end=int(cuts[b + 1][0]) if b < folds + 1 else int(td.T)))
    return out


def _boot_ci(didx, correct, n_boot=300, L=2, seed=7):
    """按时点整块 bootstrap 的准确率 95% 区间。"""
    uniq = sorted(set(didx.tolist()))
    if len(uniq) < 5:
        return None, None
    idx_of = {u: np.flatnonzero(didx == u) for u in uniq}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        picks = []
        while len(picks) < len(uniq):
            st = int(rng.integers(0, len(uniq)))
            picks += [uniq[(st + k) % len(uniq)] for k in range(L)]
        rows = np.concatenate([idx_of[p] for p in picks if p in idx_of])
        if rows.size:
            vals.append(float(np.mean(correct[rows])))
    if not vals:
        return None, None
    return round(float(np.percentile(vals, 2.5)) * 100, 1), round(float(np.percentile(vals, 97.5)) * 100, 1)


def _regime(td, didx):
    """给每个时点打"市场环境"标签：牛/熊/震荡（20 期动量）+ 高/低波动（市场波动分位）。"""
    mkt = getattr(td.p2, "mkt_lg", None)
    if mkt is None:
        return {}
    uniq = np.unique(didx)
    mom, vol = {}, {}
    r = np.diff(mkt)
    for dt in uniq:
        i = int(dt)
        if i < 60:
            mom[dt] = np.nan
            vol[dt] = np.nan
            continue
        mom[dt] = float(mkt[i] - mkt[max(0, i - 20)])
        vol[dt] = float(np.nanstd(r[max(0, i - 60):i]))
    mv = np.array([v for v in mom.values() if np.isfinite(v)])
    vv = np.array([v for v in vol.values() if np.isfinite(v)])
    thr = np.quantile(mv, [1 / 3, 2 / 3]) if mv.size > 6 else (0, 0)
    vmed = np.median(vv) if vv.size else np.nan
    out = {}
    for dt in uniq:
        m, v = mom.get(dt, np.nan), vol.get(dt, np.nan)
        tag_m = "震荡" if not np.isfinite(m) else ("牛" if m > thr[1] else ("熊" if m < thr[0] else "震荡"))
        tag_v = "未知" if not np.isfinite(v) else ("高波动" if v > vmed else "低波动")
        out[dt] = (tag_m, tag_v)
    return out


def eval_one(period="w", H=13, folds=3, stride=4, label="L_q2", feat="F42r",
             seed=0, target_acc=70.0, min_cov=30.0, verbose=True):
    td = TrendData(period)
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    X, didx, jidx = P["X"], P["didx"], P["jidx"]
    if feat == "F42r":
        X = rank_transform(X, didx)
    labs = build_labels(td, didx, jidx, H)
    y = labs[label]
    up = 1 if label == "L_q2" else 2
    reg = _regime(td, didx)
    per_fold = []
    for fd in _folds(td, H, folds=folds, stride=stride):
        tr = (didx + H <= fd["cal_start"]) & (y >= 0)
        cal = (didx >= fd["cal_start"]) & (didx < fd["start"]) & (y >= 0)
        te = (didx >= fd["start"]) & (didx < fd["end"]) & (y >= 0)
        m_te = (y[te] >= 0) if label == "L_q2" else (y[te] != 1)
        if tr.sum() < 20000 or cal.sum() < 3000 or te.sum() < 3000 or m_te.sum() < 500:
            continue
        _, p_cal = fit_predict("lgbm", X[tr], y[tr], X[cal], seed=seed)
        _, p_te = fit_predict("lgbm", X[tr], y[tr], X[te], seed=seed)
        if label == "L_q2":
            p_cal, p_te = p_cal[:, [0, 1]], p_te[:, [0, 1]]
        yt = y[te]
        pred = p_te.argmax(axis=1)
        conf = p_te.max(axis=1)
        ok = m_te & np.isfinite(conf)
        correct = (pred == yt)
        base = max(float(np.mean(yt[ok] == up)), float(np.mean(yt[ok] == 0)))
        curve = {}
        for c in COVS:
            k = max(1, int(round(ok.sum() * c)))
            idx = np.argsort(-np.where(ok, conf, -np.inf))[:k]
            curve[f"{int(round(c*100))}%"] = round(float(np.mean(correct[idx])) * 100, 1)
        # 置信度门槛：**在标定段上**选出满足 target & min_cov 的最小阈值，再原样用到测试段
        thr_used, cov_used, acc_used = None, None, None
        cal_pred = p_cal.argmax(axis=1)
        cal_ok = ((y[cal] >= 0) if label == "L_q2" else (y[cal] != 1))
        cal_conf = p_cal.max(axis=1)
        cal_ok &= np.isfinite(cal_conf)
        if cal_ok.sum() > 500:
            # 逐步收紧阈值，找到"标定段上覆盖率仍 ≥ min_cov 且准确率最高"的那个
            qs = np.linspace(0, 0.95, 20)
            best = None
            for q in qs:
                t = float(np.quantile(cal_conf[cal_ok], q))
                sel = cal_ok & (cal_conf >= t)
                if sel.sum() / max(1, cal_ok.sum()) * 100 < min_cov:
                    continue
                acc_c = float(np.mean((cal_pred[sel] == y[cal][sel])))
                if best is None or acc_c > best[2]:
                    best = (t, sel.sum() / max(1, cal_ok.sum()) * 100, acc_c)
            if best:
                thr_used = best[0]
                sel = ok & (conf >= thr_used)
                if sel.sum() > 300:
                    cov_used = round(float(sel.sum() / max(1, ok.sum())) * 100, 1)
                    acc_used = round(float(np.mean(correct[sel])) * 100, 1)
        blk = max(2, int(np.ceil(H / max(1, stride))) + 1)   # 块长覆盖预测窗口重叠
        lo, hi = _boot_ci(didx[te][ok], correct[ok].astype(float), L=blk)
        # 体制分组
        by_reg = {}
        for dt in np.unique(didx[te]):
            m0 = (didx[te] == dt) & ok
            if m0.sum() < 100:
                continue
            tag = reg.get(int(dt), ("未知", "未知"))
            for tg in tag:
                d = by_reg.setdefault(tg, [0, 0])
                d[0] += int(correct[m0].sum())
                d[1] += int(m0.sum())
        by_reg = {k: round(v[0] / v[1] * 100, 1) for k, v in by_reg.items() if v[1] >= 2000}
        per_fold.append(dict(fold=fd["idx"], n=int(ok.sum()),
                             acc=round(float(np.mean(correct[ok])) * 100, 1),
                             base=round(base * 100, 1), ci95=[lo, hi],
                             curve=curve,
                             thr_used=None if thr_used is None else round(float(thr_used), 4),
                             cov_pct=cov_used, acc_at_thr=acc_used,
                             by_regime=by_reg))
        if verbose:
            print(f"  折{fd['idx']}  n={ok.sum():>6}  全样本 {per_fold[-1]['acc']:>5.1f}%"
                  f"（基线 {per_fold[-1]['base']:.1f}%，CI {lo}~{hi}）"
                  f"  高置信 {per_fold[-1]['acc_at_thr']}%@覆盖 {cov_used}%")
    # ---- 判定 ----
    gate_ok = [f for f in per_fold if f["acc_at_thr"] is not None
               and f["acc_at_thr"] >= target_acc and f["cov_pct"] >= min_cov]
    reg_vals = {}
    for f in per_fold:
        for k, v in f["by_regime"].items():
            reg_vals.setdefault(k, []).append(v)
    res = dict(period=period, H=H, label=label, features=feat, folds=per_fold,
               n_folds=len(per_fold),
               target=dict(acc_pct=target_acc, min_cov_pct=min_cov),
               passed_all_folds=bool(per_fold and len(gate_ok) == len(per_fold)),
               by_regime={k: dict(folds=v, mean=round(float(np.mean(v)), 1))
                          for k, v in reg_vals.items() if len(v) >= 1},
               produced_at=time.strftime("%Y-%m-%d %H:%M"))
    return res


def main(periods=("w",), horizons=(13,), folds=3, stride=4, save=False):
    allres = []
    for p in periods:
        for H in horizons:
            print(f"\n=== {p} H={H}（{folds} 折，stride {stride}）===", flush=True)
            try:
                r = eval_one(p, H, folds=folds, stride=stride, seed=0)
            except Exception as e:
                print(f"  跳过：{e!r}")
                continue
            if not r["folds"]:
                print("  数据不足，未产出折")
                continue
            allres.append(r)
    if not allres:
        print("\n没有可用结果")
        return None
    print(f"\n{'='*22} 方向验收面板 {'='*22}")
    print(f"  {'周期/档位':<12}{'折数':>4}{'全样本':>9}{'高置信':>9}{'覆盖率':>8}{'过线':>6}"
          f"{'各折高置信':>22}")
    for r in allres:
        tag = f"{r['period']} H={r['H']}"
        accs = [f["acc_at_thr"] for f in r["folds"]]
        covs = [f["cov_pct"] for f in r["folds"]]
        mean_all = np.mean([f["acc"] for f in r["folds"]])
        txt = "  ".join("—" if a is None else f"{a:.1f}" for a in accs)
        cv = "—" if any(c is None for c in covs) else f"{np.mean(covs):.0f}%"
        print(f"  {tag:<12}{r['n_folds']:>4}{mean_all:>8.1f}%{np.mean([a for a in accs if a] or [np.nan]):>8.1f}%"
              f"{cv:>8}{'是' if r['passed_all_folds'] else '否':>6}{txt:>22}")
    print("\n  ★ 阶段目标：高置信度准确率 ≥70% 且 覆盖率 ≥30%，且**每一折**都成立")
    print("    注：全样本准确率单独公布，不作为通过条件（本表基线=50%，标签是同日截面强弱各 30%）")
    print("\n  === 按市场环境分组（各折合并，样本 ≥2000 的子集）===")
    keys = ["牛", "震荡", "熊", "高波动", "低波动"]
    print(f"  {'周期/档位':<12}" + "".join(f"{k:>10}" for k in keys))
    for r in allres:
        row = f"  {r['period']} H={r['H']:<8}"
        for k in keys:
            v = (r["by_regime"].get(k) or {}).get("mean")
            row += f"{(f'{v:.1f}%' if v is not None else '—'):>10}"
        print(row)
    print("  注：分组准确率必须**不出现**\"牛市很高、熊市很低、合成刚好过线\"的情形")
    if save:
        os.makedirs(OUT, exist_ok=True)
        tag = "_".join(f"{r['period']}H{r['H']}" for r in allres)
        fp = os.path.join(OUT, f"dir_acceptance_{tag}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(dict(runs=allres, produced_at=time.strftime("%Y-%m-%d %H:%M")),
                      fh, ensure_ascii=False, indent=1, default=float)
        print(f"\n已写入 {fp}")
    return allres


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--periods", default="w")
    ap.add_argument("--horizons", default="13")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--save", action="store_true")
    a = ap.parse_args()
    main(tuple(x.strip() for x in a.periods.split(",")),
         tuple(int(x) for x in a.horizons.split(",")),
         a.folds, a.stride, a.save)
