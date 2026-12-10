# -*- coding: utf-8 -*-
"""预测分数 → 未来超额收益的**校准映射**（用户复核 P0-1）。

动机：模型已被证明有**排序**能力（RankIC 0.09~0.14，三折同向），但它的回归输出不能直接当
"未来涨多少"用。这里不再相信模型的绝对数值，而是只用它的**排序**，再用历史样本外结果把
"排序分位"映射成"条件期望超额收益"。

流程（全部因果，映射只用**测试段之前**的标定段估计）：

    1. 模型给出每只股票的分数 s（用 L_q2 分类器的 P(最强30%)，已验证有排序能力）
    2. s 转成**当日截面百分位** → 分 10 组（decile）
    3. 在标定段统计每组未来 H 期的**实际超额收益**均值 μ_d
    4. **收缩**：μ̃_d = n_d·μ_d / (n_d + k)，把它拉向 0（小样本/极端值不该被全信）
    5. 测试段每行取自己所在组的 μ̃_d 作为"条件期望超额收益"

验收（用户指定口径）：
    · **MAE 必须优于零漂移**（零漂移 = 期望超额收益 0），配对块 bootstrap 95%CI 下界 < 0
    · 分组的**单调性**（decile 越高，实际超额收益是否越大）
    · 多空价差（最强 10% − 最弱 10%）在测试段的实现值 + CI
    · RankIC（分数本身的排序能力，作对照）

用法：
    python -m prediction_v2.experiments.score_to_return --period w --H 13 --folds 3 --stride 4
"""
import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402
from trend.dir_research import build_labels, rank_transform  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds, _rank_ic  # noqa: E402
from prediction_v2.experiments.path_regression_benchmark import _paired_boot  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend", "score_cal")
NDEC = 10


def _pct_rank(x):
    """当日截面百分位（0~1）。NaN 保持 NaN。"""
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    if ok.sum() == 0:
        return out
    v = x[ok]
    order = np.argsort(np.argsort(v))
    out[ok] = order / max(1, len(v) - 1)
    return out


def _decile_of(score, didx):
    """按**当日截面**把分数分 10 档（0=最弱 … 9=最强）。"""
    d = np.full(len(score), -1, dtype=np.int8)
    for dt in np.unique(didx):
        m = didx == dt
        s = score[m]
        pr = _pct_rank(s)
        dec = np.floor(pr * NDEC)
        dec = np.clip(dec, 0, NDEC - 1)
        dv = np.full(int(m.sum()), -1, dtype=np.int8)
        ok = np.isfinite(pr)
        dv[ok] = dec[ok].astype(np.int8)
        d[m] = dv
    return d


def _fit_map(dec_cal, ret_cal, k=500.0):
    """标定段：每档的实际超额收益均值，并向 0 收缩（伪计数 k 行）。"""
    mu, n = {}, {}
    for g in range(NDEC):
        m = (dec_cal == g) & np.isfinite(ret_cal)
        n[g] = int(m.sum())
        mu[g] = float(np.mean(ret_cal[m])) if n[g] > 0 else 0.0
    shrunk = {g: (n[g] * mu[g] / (n[g] + k)) if n[g] else 0.0 for g in range(NDEC)}
    return mu, shrunk, n


def _apply_map(dec_te, shrunk):
    out = np.zeros(len(dec_te))
    for g in range(NDEC):
        m = dec_te == g
        if m.any():
            out[m] = shrunk[g]
    return out


def run(period="w", H=13, folds=3, stride=4, seed=0, k_shrink=500.0, save=True):
    t0 = time.time()
    td = TrendData(period)
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    X, didx, jidx = P["X"], P["didx"], P["jidx"]
    Xr = rank_transform(X, didx)
    labs = build_labels(td, didx, jidx, H)
    y_cls = labs["L_q2"]              # 训练用的分类标签（最强/最弱 30%）
    ret = labs["_R_ex"]               # 未来 H 期**超额**收益（映射目标）
    valid = np.isfinite(ret) & (y_cls >= 0)
    print(f"[分数→收益校准] {period} H={H} 面板 {len(didx):,} 行"
          f"（可用 {int(valid.sum()):,}）折={folds} stride={stride} 收缩 k={k_shrink:.0f}",
          flush=True)

    from trend.validate import fit_predict
    rows = []
    for fd in _folds(td, H, folds=folds, stride=stride, min_hist=max(80, 2 * H)):
        tr = (didx + H <= fd["cal_start"]) & valid
        cal = (didx >= fd["cal_start"]) & (didx < fd["start"]) & valid
        te = (didx >= fd["start"]) & (didx < fd["end"]) & valid
        if tr.sum() < 12000 or cal.sum() < 3000 or te.sum() < 2000:
            print(f"  折{fd['idx']} 样本不足（{tr.sum()}/{cal.sum()}/{te.sum()}）", flush=True)
            continue
        _, p_cal = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[cal], seed=seed)
        _, p_te = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[te], seed=seed)
        # 分数 = P(最强 30%)，二分类时 fit_predict 会补成 3 列，这里取列 1
        s_cal = p_cal[:, 1] if p_cal.shape[1] > 1 else p_cal[:, 0]
        s_te = p_te[:, 1] if p_te.shape[1] > 1 else p_te[:, 0]
        dec_cal = _decile_of(s_cal, didx[cal])
        dec_te = _decile_of(s_te, didx[te])
        mu, shrunk, n = _fit_map(dec_cal, ret[cal], k=k_shrink)
        exp_te = _apply_map(dec_te, shrunk)
        act_te = ret[te]
        ok = np.isfinite(act_te)
        err_model = np.abs(exp_te - act_te)[ok] * 100
        err_zero = np.abs(0.0 - act_te)[ok] * 100
        mn, lo, hi = _paired_boot(didx[te][ok], err_model - err_zero,
                                  block_dates=max(2, int(np.ceil(H / stride)) + 1))
        # 分组实现值（测试段）与多空价差
        by_dec = {}
        for g in range(NDEC):
            m = ok & (dec_te == g)
            if m.sum() >= 200:
                by_dec[g] = round(float(np.mean(act_te[m])) * 100, 2)
        top = by_dec.get(NDEC - 1)
        bot = by_dec.get(0)
        ls = None if (top is None or bot is None) else round(top - bot, 2)
        # 多空价差的块 bootstrap
        ls_lo = ls_hi = None
        if ls is not None:
            g_top, g_bot = dec_te == NDEC - 1, dec_te == 0
            if (g_top & ok).sum() > 300 and (g_bot & ok).sum() > 300:
                def _ls_stat(idx):
                    a = act_te[idx][g_top[idx]]
                    b = act_te[idx][g_bot[idx]]
                    if len(a) < 50 or len(b) < 50:
                        return np.nan
                    return (np.mean(a) - np.mean(b)) * 100
                ls_lo, ls_hi = _boot_stat(didx[te][ok], _ls_stat)
        ic = _rank_ic(s_te, act_te, didx[te])
        rows.append(dict(fold=fd["idx"], n=int(ok.sum()),
                         mae_model=round(float(np.mean(err_model)), 2),
                         mae_zero=round(float(np.mean(err_zero)), 2),
                         diff=round(mn, 2), lo=round(lo, 2), hi=round(hi, 2),
                         rank_ic=None if ic is None else round(float(ic), 4),
                         by_decile=by_dec, long_short=ls,
                         ls_lo=None if ls_lo is None else round(ls_lo, 2),
                         ls_hi=None if ls_hi is None else round(ls_hi, 2),
                         shrink=shrunk))
        sig = ("显著更好" if hi < 0 else ("显著更差" if lo > 0 else "不显著"))
        print(f"  折{fd['idx']}  MAE 模型 {rows[-1]['mae_model']:.2f}pp vs 零漂移 "
              f"{rows[-1]['mae_zero']:.2f}pp　差 {mn:+.2f}pp [{lo:+.2f},{hi:+.2f}] → {sig}"
              f"　RankIC {rows[-1]['rank_ic']}　多空 {ls}", flush=True)

    if not rows:
        print("没有可用结果")
        return None

    def g(k):
        vals = [r.get(k) for r in rows if r.get(k) is not None]
        return round(float(np.mean(vals)), 2) if vals else None

    print(f"\n{'='*18} 汇总（{period} H={H}，{len(rows)} 折） {'='*18}")
    better = sum(1 for r in rows if r["hi"] < 0)
    print(f"  MAE：模型 {g('mae_model')}pp vs 零漂移 {g('mae_zero')}pp　"
          f"配对差 {g('diff')}pp")
    print(f"  RankIC {g('rank_ic')}　多空价差 {g('long_short')}pp"
          f"（CI {g('ls_lo')}~{g('ls_hi')}）")
    print(f"  显著优于零漂移的折数：{better}/{len(rows)}")
    verdict = ("**通过**：多折同向优于零漂移" if better == len(rows)
               else "**未通过**：至少一折没有优于零漂移")
    print(f"  判定（协议：每一折 MAE 都要优于零漂移且 CI 下界 < 0）：{verdict}")

    # 各折分组实现值（看单调性）
    print("\n  === 测试段各 decile 的实际超额收益（%，0=最弱 9=最强）===")
    for r in rows:
        print(f"  折{r['fold']}: " + "  ".join(
            f"{g2}:{r['by_decile'][g2]:+.2f}" for g2 in sorted(r["by_decile"])))

    res = dict(period=period, H=H, folds=folds, stride=stride, k_shrink=k_shrink,
               rows=rows, n_folds_better=int(better), passed=bool(better == len(rows)),
               produced_at=time.strftime("%Y-%m-%d %H:%M"))
    if save:
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, f"score_cal_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"\n已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


def _boot_stat(didx, stat_fn, n_boot=300, L=3, seed=11):
    """按日期块 bootstrap 一个统计量（用于多空价差的 CI）。"""
    uniq = np.unique(didx)
    if len(uniq) < 5:
        return None, None
    pos = {int(u): np.flatnonzero(didx == u) for u in uniq}
    n = len(uniq)
    blocks = [np.concatenate([pos[int(uniq[(st + k) % n])] for k in range(L)])
              for st in range(n)]
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.integers(0, n, n)
        idx = np.concatenate([blocks[int(i)] for i in pick])
        v = stat_fn(idx)
        if np.isfinite(v):
            vals.append(v)
    if not vals:
        return None, None
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=13)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--k", type=float, default=500.0)
    a = ap.parse_args()
    run(a.period, a.H, a.folds, a.stride, k_shrink=a.k)
