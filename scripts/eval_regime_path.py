# -*- coding: utf-8 -*-
"""A/B/C/D 四种路径预测的同口径对照实验（用户 2026-12-10 复核要求的验收）。

四种方法，**完全相同的数据、起点、期限与样本**：

    A  现有紫线（`path_sim.simulate(...)['main']`＝校准中心 + 情景形状）
    B  零漂移（每根都等于起点价）—— 唯一有意义的基线
    C1 状态期望路径（规则状态：斜率/位置/动能三件事按训练段分位点切）
    C2 状态期望路径（学习状态：GMM K=4，边界由训练段自己决定）
    D1 状态 + 历史路径检索 + MAE 校准（规则状态）
    D2 状态 + 历史路径检索 + MAE 校准（学习状态）
    D3 状态 + 历史路径检索，纯形态（不校准、振幅按当前波动缩放）

判据（缺一不可，全部在**时间顺序样本外**的测试段上算）：

    1. 逐期价格误差   mae_pt   = mean_k |pred_k − act_k| / p0        （百分点）
    2. 终点误差       end_err  = |pred_H − act_H| / act_H
    3. 形态误差       shape_err= mean_k |Δpred_k − Δact_k| / p0       （去掉水平，只看起伏）
    4. 峰/谷位置误差  peak_t / trough_t（第几根出现最高 / 最低）
    5. 方向           dir_end（终点涨跌）、step_dir（逐期与起点的涨跌关系）
    6. 波动真实度     vol_ratio = std(Δpred) / std(Δact)（1.0 最好，0 = 一条横线）
    7. 体制稳定性     按"as_of 时的市场波动档"分组各报一遍

统计：配对样本 → 按交易日期做**移动块 bootstrap**（块长 = ceil(H/stride)+1，
因为相邻预测窗口共享 H−1 步重叠），给 Δ(vs 零漂移) 的 95% CI，并在同一批变体上做
Holm–Bonferroni 校正。**任何"更好"的结论都必须 CI 上界 < 0（MAE 类）且 Holm 后仍显著。**

用法：
    python scripts/eval_regime_path.py --period w --H 26            # 最后一个折
    python scripts/eval_regime_path.py --all                        # w13/w26/d20/d60
    python scripts/eval_regime_path.py --period w --H 26 --folds 2  # 用两个测试段
"""
import os
import sys
import json
import time
import argparse
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

warnings.filterwarnings("ignore")

from trend.data import TrendData  # noqa: E402
from trend.regime_model import load_regime, STATE_NAMES, N_STATE  # noqa: E402
from trend.regime_transition import (SemiMarkov, score_state_dist, persistence_prob,  # noqa: E402
                                     uncond_prob, markov1_prob)
from trend.trajectory_forecast import (PathPool, forecast_C, forecast_D, forecast_D4,  # noqa: E402
                                       fit_blend, ewma_sigma, forecast_path_states,
                                       mdd_ratio_train, mdd_of)
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402

CFG = [("w", 13, 3), ("w", 26, 3), ("d", 20, 10), ("d", 60, 10)]
POOL = {"w": dict(t_stride=1, j_cap=None), "d": dict(t_stride=3, j_cap=2500),
        "m": dict(t_stride=1, j_cap=1200)}
VARIANTS = ["A", "B", "M", "K", "F1", "C1", "C2", "D1", "D2", "D3", "D4", "D5", "D6"]
VARIANT_DESC = {
    "A": "现有紫线",
    "B": "零漂移",
    "M": "完全跟随大盘(用真实大盘=上限参考)",
    "K": "生产校准中心（无形态）",
    "F1": "校准中心+紫线形态·幅度标定（融合）",
    "C1": "状态期望（规则态）",
    "C2": "状态期望（学习态）",
    "D1": "状态+检索+校准（规则态）",
    "D2": "状态+检索+校准（学习态）",
    "D3": "状态+检索·纯形态（规则态）",
    "D4": "零漂移中心+形态·幅度校准（规则态）",
    "D5": "校准中心+标定形态（规则态）",
    "D6": "零漂移+形态·上沿拓展标定(V3.52)",
}


# ---------------------------------------------------------------- 单样本指标


def metrics(pred, act, p0):
    """pred / act: 长度 H+1 的价格序列（第 0 个是起点）。"""
    pred = np.asarray(pred, dtype=float)
    act = np.asarray(act, dtype=float)
    m = min(pred.size, act.size)
    pred, act = pred[:m], act[:m]
    out = {}
    out["mae_pt"] = float(np.mean(np.abs(pred[1:] - act[1:])) / p0 * 100)
    out["end_err"] = float(abs(pred[-1] - act[-1]) / act[-1] * 100)
    dp = np.diff(pred)
    da = np.diff(act)
    out["shape_err"] = float(np.mean(np.abs(dp - da)) / p0 * 100)
    if dp.std() > 1e-12 and da.std() > 1e-12:
        out["shape_corr"] = float(np.corrcoef(dp, da)[0, 1])
    else:
        out["shape_corr"] = np.nan
    out["peak_t"] = float(abs(int(np.argmax(pred[1:])) - int(np.argmax(act[1:]))))
    out["trough_t"] = float(abs(int(np.argmin(pred[1:])) - int(np.argmin(act[1:]))))
    out["peak_val"] = float(abs(pred[1:].max() - act[1:].max()) / p0 * 100)
    out["trough_val"] = float(abs(pred[1:].min() - act[1:].min()) / p0 * 100)
    pr = pred[-1] / p0 - 1.0
    ar = act[-1] / p0 - 1.0
    out["dir_end"] = float(np.sign(pr) == np.sign(ar) and np.sign(ar) != 0)
    out["step_dir"] = float(np.mean(np.sign(pred[1:] - p0) == np.sign(act[1:] - p0)))
    out["vol_ratio"] = float(dp.std() / da.std()) if da.std() > 1e-12 else np.nan
    out["mdd_err"] = float(abs(mdd_of(pred) - mdd_of(act)) * 100)
    return out


def metrics_vs_market(pred, act, mkt_path, p0):
    """相对"跟随大盘"那一档的指标（衡量**个股相对强弱**的预测力）。

    mkt_path: 与 act 等长的"大盘跟随"价格路径（第 0 个是起点）。
    这里的基线不是"不涨不跌"，而是"这只股票接下来完全跟着大盘走"——
    对"预测走势"这件事，这才是诚实的对照：打不过它，说明模型说不出谁强谁弱。
    """
    pred = np.asarray(pred, dtype=float)
    act = np.asarray(act, dtype=float)
    mkt = np.asarray(mkt_path, dtype=float)
    m = min(pred.size, act.size, mkt.size)
    pred, act, mkt = pred[:m], act[:m], mkt[:m]
    out = {}
    out["mae_vs_mkt"] = float(np.mean(np.abs(pred[1:] - act[1:])) / p0 * 100)
    out["mkt_mae_vs_mkt"] = float(np.mean(np.abs(mkt[1:] - act[1:])) / p0 * 100)
    # 超额方向：终点相对大盘是跑赢还是跑输
    pe = pred[-1] / mkt[-1] - 1.0
    ae = act[-1] / mkt[-1] - 1.0
    out["dir_ex"] = float(np.sign(pe) == np.sign(ae) and abs(ae) > 1e-9)
    out["ex_end_err"] = float(abs(pe - ae) * 100)
    return out


def zero_path(p0, H):
    return np.full(H + 1, float(p0))


# ---------------------------------------------------------------- 进度输出
# 统一走 `trend/progress.py`：长任务每完成一个样本打印一行 `进度 n/m`，
# 桌面端 job-progress 插件据此画页头/任务面板的进度条。

from trend.progress import Progress, fmt_sec  # noqa: E402


# ---------------------------------------------------------------- 取样


def pick_samples(d, lo, hi, H, n, seed=0, per_stock=2, need_states=None, ok_mask=None):
    """在 [lo, hi) 里抽 (时点, 股票)，**按日期轮转**，每只股票最多 per_stock 个。

    按日期轮转很重要：一天有几千只股票，若顺序往下取，40 个样本会全落在同一天，
    块 bootstrap 的分块数退化成 1、CI 宽度变 0、体制分组全塌到一档
    （第一次跑就踩了这个坑，报出来的 CI 是 [x, x]）。
    """
    T, N = d.Lg.shape
    Lg = d.Lg
    rng = np.random.default_rng(seed)
    dates = []
    for i in range(lo, hi):
        if i + H >= T:
            continue
        ok = np.isfinite(Lg[i]) & np.isfinite(Lg[i + H])
        if need_states is not None:
            ok = ok & (need_states[i] >= 0)
        if ok_mask is not None:
            ok = ok & ok_mask[i]
        fut = np.isfinite(Lg[i + 1:i + H + 1]).all(axis=0)
        ok = ok & fut
        if ok.any():
            dates.append(i)
    if not dates:
        return []
    rng.shuffle(dates)
    by_stock = {}
    out = []
    pools = {}
    for i in dates:
        ok = np.isfinite(Lg[i]) & np.isfinite(Lg[i + H])
        if need_states is not None:
            ok = ok & (need_states[i] >= 0)
        if ok_mask is not None:
            ok = ok & ok_mask[i]
        ok = ok & np.isfinite(Lg[i + 1:i + H + 1]).all(axis=0)
        idx = np.flatnonzero(ok)
        if idx.size:
            pools[i] = rng.permutation(idx)
    # 轮转：每轮每个日期取一只，直到凑够 n
    while pools and len(out) < n:
        for i in list(pools.keys()):
            arr = pools.get(i)
            if arr is None:
                continue
            picked = None
            while arr.size:
                j = int(arr[-1])
                arr = arr[:-1]
                if by_stock.get(j, 0) < per_stock:
                    picked = j
                    break
            if picked is None:
                pools.pop(i, None)
                continue
            pools[i] = arr
            by_stock[picked] = by_stock.get(picked, 0) + 1
            out.append((int(i), int(picked)))
            if len(out) >= n:
                break
    return out


# ---------------------------------------------------------------- 块 bootstrap + Holm


def block_bootstrap(dates, diff, dates_unique, block, n_boot=1000, seed=0):
    """按日期分块重抽样（块内保留同一天的全部样本），返回均值的 95% CI。"""
    if len(diff) < 10:
        return None
    pos = {dt: k for k, dt in enumerate(dates_unique)}
    dcode = np.array([pos[dt] for dt in dates])
    order = np.argsort(dcode, kind="stable")
    diff = np.asarray(diff, dtype=float)[order]
    dcode = dcode[order]
    uniq = np.unique(dcode)
    starts = {}
    for d in uniq:
        starts[d] = np.flatnonzero(dcode == d)
    rng = np.random.default_rng(seed)
    nblk = int(np.ceil(uniq.size / block))
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, max(1, uniq.size - block + 1), size=nblk)
        idx = []
        for p0 in pick:
            for d in uniq[p0:p0 + block]:
                idx.append(starts[d])
        idx = np.concatenate(idx) if idx else np.array([], dtype=int)
        means[b] = diff[idx].mean() if idx.size else np.nan
    means = means[np.isfinite(means)]
    if means.size < 100:
        return None
    return dict(mean=float(np.mean(diff)),
                lo=float(np.percentile(means, 2.5)),
                hi=float(np.percentile(means, 97.5)),
                p=float(np.mean(means >= 0)))


def holm(pvals, labels):
    """Holm–Bonferroni：返回校正后的 p 与是否显著（单侧，H1 为"更好"）。"""
    idx = np.argsort(pvals)
    m = len(pvals)
    adj = np.ones(m)
    run = 0.0
    for rank, k in enumerate(idx):
        val = min(1.0, (m - rank) * pvals[k])
        run = max(run, val)
        adj[k] = run
    return {labels[k]: dict(p_raw=float(pvals[k]), p_holm=float(adj[k]),
                            sig=bool(adj[k] < 0.05)) for k in range(m)}


# ---------------------------------------------------------------- 主流程


def run_config(period="w", H=26, stride=3, n_test=120, n_cal=70, folds_used=("last",),
               seed=0, verbose=True, aligned=False, gprog=None, d6=False, d6_subset=True):
    td = TrendData(period)
    d = td.d
    T, N = d.T, d.N
    fl = _folds(td, H, folds=3, stride=stride, min_hist=max(80, 2 * H))
    if not fl:
        return None
    res = dict(period=period, H=H, stride=stride, folds=[])
    for fo in folds_used:
        fd = fl[-1] if fo == "last" else fl[int(fo)]
        cutoff = int(fd["start"]) - 1
        te_lo, te_hi = int(fd["start"]), int(min(fd["end"], T - H - 1))
        # ---- A（现有紫线）在该档位有没有可用的**因果折模型**？ ----
        # `path_sim` 的折是用绝对期数锚定的（日线 FIXED_FOLD_LEN=64 个抽样时点），
        # 日线抽样后只有约 184 个时点 → 只切得出 1 折（2021-10~2024-06）+
        # "最后一根 K 线用最终模型"。所以日线的**最近**区间里 A 返回 None。
        # `--aligned` 时把测试段挪进那一折，让 A/B/C/D 用同一批起点、同一段训练数据比。
        if aligned:
            win = _a_available_window(td, H, period, stride)
            if win is None:
                print("  [对齐] 该档位找不到 A 的因果折区间，跳过", flush=True)
                continue
            cutoff, te_lo, te_hi = win
        if te_hi - te_lo < 10:
            continue
        if verbose:
            print("\n=== %s H=%d 测试段 %s..%s（起 %d 止 %d），训练截止 %d ===" % (
                period, H, d.dates[te_lo], d.dates[te_hi - 1], te_lo, te_hi, cutoff), flush=True)

        # ---- 训练：两套状态模型 + 两个检索池 ----
        models, pools = {}, {}
        sig = ewma_sigma(d, period)
        for tag, kind in (("rule", "rule"), ("learned", "learned")):
            m, E, dd = load_regime(period, kind, H=H, cutoff=cutoff, verbose=False)
            models[tag] = m
            pools[tag] = PathPool(m, d, H, sig=sig, **POOL.get(period, {}))
            if verbose:
                print(m.summary(), flush=True)
                sm = SemiMarkov(m.stats)
                print(sm.describe(), flush=True)
                print("  条件漂移（按日期等权，百分点/根）：%s" % " / ".join(
                    "%s %+.3f(t=%.1f)" % (STATE_NAMES[s], m.stats["drift_dw"][s] * 100,
                                          m.stats["drift_dw_t"][s]) for s in range(N_STATE)),
                    flush=True)

        # ---- 状态演变的样本外成绩（用户第二步的验收） ----
        _t = time.time()
        if verbose:
            print("  阶段①：状态演变样本外评估…", flush=True)
        trans_scores = _eval_transition(models["rule"], d, te_lo, te_hi, H, n=150, seed=seed)
        if verbose:
            print("  阶段① 完成，用时 %s" % fmt_sec(time.time() - _t), flush=True)

        # ---- 校准（只在训练段上拟合） ----
        _t = time.time()
        if verbose:
            print("  阶段②：训练段校准（%d 个样本 × 2 套状态模型）…" % n_cal, flush=True)
        cal_samples = pick_samples(d, max(80, cutoff - H - 200), cutoff - H, H, n_cal,
                                   seed=seed + 7)
        cals = {}
        for tag in ("rule", "learned"):
            cals[tag], cinfo = fit_blend(models[tag], pools[tag], cal_samples, H, verbose=verbose)
            if verbose:
                print("  校准 %s：a=%.2f b=%.2f（训练段样本 %d）" % (
                    tag, cals[tag][0], cals[tag][1], cinfo["n"]), flush=True)
        kmdd = mdd_ratio_train(pools["rule"], H, cal_samples)
        if verbose:
            print("  阶段② 完成，用时 %s" % fmt_sec(time.time() - _t), flush=True)
            print("  幅度标定常数：|MDD|/(σ√H) 中位 = %s（训练段样本 %d）" % (
                "n/a" if kmdd is None else "%.3f" % kmdd, len(cal_samples)), flush=True)

        # ---- 测试样本 ----
        need = models["rule"].states
        samp = pick_samples(d, te_lo, te_hi, H, n_test, seed=seed + 11, need_states=need)

        # ---- V3.52：上沿拓展模型（D6 用它代替 |MDD| 幅度标定）----
        up_model, up_thr = None, None
        _ok_mask = None
        if d6:
            from trend import upside
            _t2 = time.time()
            _u = upside.train_model(td, H, cutoff, seed=seed)
            if _u:
                up_model, up_thr = _u["model"], _u["thr_eff"]
                if verbose:
                    print("  阶段②b：上沿拓展模型（训练 %d 个震荡样本，ER≤%.3f），用时 %s"
                          % (_u["n_train"], _u["thr_eff"], fmt_sec(time.time() - _t2)),
                          flush=True)
                if d6_subset:
                    # 直接**从震荡事件子集里抽样**（与 V3.51 验证口径一致）：
                    # 否则随机抽 40 个样本只有 9 个落进子集，做接入检验要跑十倍样本量。
                    _ok_mask = upside.er_matrix(d, H) <= up_thr
                    samp = pick_samples(d, te_lo, te_hi, H, n_test, seed=seed + 11,
                                        need_states=need, ok_mask=_ok_mask)
                    if verbose:
                        print("  阶段②b：只取震荡子集样本（ER≤%.3f，占全样本约 %d%%）"
                              % (up_thr, int(round(100 * float(np.nanmean(_ok_mask))))),
                              flush=True)
            elif verbose:
                print("  阶段②b：上沿拓展模型训练失败，D6 不参与", flush=True)
        if len(samp) < 30:
            print("  测试样本不足（%d），跳过" % len(samp), flush=True)
            continue
        if verbose:
            print("  阶段③：取到 %d 个样本（%d 个交易日，%d 只股票），开始逐样本预测…"
                  % (len(samp), len(set(i for i, _ in samp)), len(set(j for _, j in samp))),
                  flush=True)

        # ---- 逐样本预测 ----
        rows = []
        _t = time.time()
        for _n, (i, j) in enumerate(samp, 1):
            if gprog is not None:
                gprog.tick(extra="（本折第 %d 个）" % _n)
            code = str(d.codes[j])
            p0 = float(np.exp(d.Lg[i, j]))
            act = np.exp(np.asarray(d.Lg[i:i + H + 1, j], dtype=float))
            if not np.isfinite(act).all() or act[0] <= 0:
                continue
            preds = {"B": zero_path(p0, H)}
            s_live = None
            cand_rule = None
            d6_meta = {}
            try:
                from trend.path_sim import simulate
                s_live = simulate(td, code, as_of_index=i, H=H)
                if s_live and s_live.get("main"):
                    arr = np.array([q["price"] for q in s_live["main"]], dtype=float)
                    if arr.size >= H + 1:
                        preds["A"] = arr[:H + 1]
            except Exception:
                s_live = None
            # M：完全跟随大盘（个股相对强弱的诚实基线）
            mk = np.asarray(td.p2.mkt_lg[i:i + H + 1], dtype=float) - float(td.p2.mkt_lg[i])
            if np.isfinite(mk).all():
                preds["M"] = p0 * np.exp(mk)
            for tag, key in (("rule", "C1"), ("learned", "C2")):
                p, info = forecast_C(models[tag], i, j, H)
                preds[key] = p
                cand = pools[tag].candidates(i, j, info["map_seq"], H)
                dkey = "D1" if tag == "rule" else "D2"
                p, _ = forecast_D(models[tag], pools[tag], i, j, H, cal=cals[tag], cand=cand)
                preds[dkey] = p
                if tag == "rule":
                    p3, _ = forecast_D(models[tag], pools[tag], i, j, H, mode="shape", cand=cand)
                    preds["D3"] = p3
                    p4, _ = forecast_D4(models[tag], pools[tag], i, j, H, kmdd, cand=cand)
                    preds["D4"] = p4
                    cand_rule = cand
                    # D5：**有证据的水平**（生产校准中心）+ **标定幅度的形态**（D4 的零均值起伏）
                    if s_live and s_live.get("center"):
                        cen = np.array([q["price"] for q in s_live["center"]], dtype=float)[:H + 1]
                        if cen.size >= H + 1 and np.isfinite(cen).all():
                            lc = np.log(cen[1:] / p0)
                            l4 = np.log(p4[1:] / p0)
                            preds["D5"] = p0 * np.exp(np.concatenate([[0.0], lc + l4]))
                            # K：只有校准中心、不带任何形态——直接检验"能不能预测相对强弱"
                            preds["K"] = p0 * np.exp(np.concatenate([[0.0], lc]))
                            # F1（融合）：**校准中心 + 紫线自己的形态**，但把形态的幅度
                            # 按 |MDD| = k·σ·√H 重新标定（去掉紫线原有的多余抖动）。
                            # 这是"紫线 + 区间"最自然的融合：水平用有证据的那层，起伏用紫线的
                            # medoid 形状（比"历史片段加权平均"更像真实 K 线），幅度只用可标定的量。
                            if "A" in preds and kmdd is not None:
                                la = np.log(np.asarray(preds["A"], dtype=float)[1:] / p0)
                                shp = la - lc
                                # 去漂移对**增量**做再累加（与 band_shape / forecast_D4 一致）。
                                # 直接对累积形态减均值会把整条线整体平移，第 1 期就凭空跳一截，
                                # V3.36 那版 F1 数字就是用错的口径算的，需重跑。
                                inc = np.diff(np.concatenate([[0.0], shp]))
                                inc = inc - inc.mean()
                                shp = np.cumsum(inc)
                                tgt = kmdd * float(sig[i, j]) * np.sqrt(H)
                                best, bs = np.inf, 0.0
                                for sc in np.linspace(0.1, 3.0, 30):
                                    pth = p0 * np.exp(np.concatenate([[0.0], lc + sc * shp]))
                                    got = abs(mdd_of(pth))
                                    if abs(got - tgt) < best:
                                        best, bs = abs(got - tgt), float(sc)
                                lf = lc + bs * shp
                                preds["F1"] = p0 * np.exp(np.concatenate([[0.0], lf]))
            # ---- D6（V3.52）：零漂移中心 + 检索形态，但**幅度改由"上沿拓展"模型给** ----
            # D4 是把形态的 |MDD| 标到 k·σ√H；D6 是把形态的**上沿**摆到模型预测的位置：
            #   预测 `up_hat = max_{k≤H} L[t+k] − max(L[t−K..t])`（V3.51 唯一通过预注册判据的量），
            #   当前历史区间上沿相对现价 `hi_rel = max(L[t−K..t]) − L[t]`，
            #   所以形态的最高点应落在 `up_hat + hi_rel`（对数），据此反解缩放系数。
            if up_model is not None:
                try:
                    from trend import upside
                    _S, _aux = upside.struct_features(d, np.array([i]), np.array([j]), H)
                    eff_ij = float(_aux["eff"][0]) if np.isfinite(_aux["eff"][0]) else np.inf
                    if d6_subset and eff_ij > up_thr:
                        continue                      # 不在"震荡事件"子集里，不参与 D6 口径对比
                    up_hat = float(upside.predict(up_model, _S)[0])
                    hi_rel = float(_aux["hi_incl"][0]) - float(np.log(p0))
                    inc = np.asarray(cand_rule["shape"], dtype=float)
                    inc = inc - inc.mean()
                    shp = np.cumsum(inc)
                    M = float(np.max(shp))
                    tgt_top = up_hat + hi_rel
                    if M > 1e-9 and np.isfinite(tgt_top) and tgt_top > 0:
                        bs = float(np.clip(tgt_top / M, 0.05, 3.0))
                        preds["D6"] = p0 * np.exp(np.concatenate([[0.0], bs * shp]))
                        d6_meta = dict(up_hat=round(up_hat, 4), hi_rel=round(hi_rel, 4),
                                       scale=round(bs, 3), eff=round(eff_ij, 4))
                except Exception:
                    pass
            if "A" not in preds or "D4" not in preds or "M" not in preds:
                continue
            row = dict(i=i, j=j, date=str(d.dates[i]), p0=p0,
                       mkt_vol=_mkt_vol(td, i),
                       state0=int(need[i, j]))
            if d6_meta:
                row["d6_up_hat"] = d6_meta.get("up_hat")
                row["d6_hi_rel"] = d6_meta.get("hi_rel")
                row["d6_scale"] = d6_meta.get("scale")
                row["d6_eff"] = d6_meta.get("eff")
            for k in VARIANTS:
                if k not in preds:
                    continue
                for mk, mv in metrics(preds[k], act, p0).items():
                    row[k + "." + mk] = mv
                for mk, mv in metrics_vs_market(preds[k], act, preds["M"], p0).items():
                    row[k + "." + mk] = mv
                # 预测路径自己的状态序列 vs 实际状态序列（趋势转换判断）
                ps = forecast_path_states(models["rule"], i, j, preds[k], period)
                if ps is not None:
                    real = need[i + 1:i + 1 + H, j]
                    ok = real >= 0
                    if ok.any():
                        row[k + ".state_acc"] = float(np.mean(ps[ok] == real[ok]))
                        row[k + ".turn_acc"] = float(np.mean((ps[ok] == 3) == (real[ok] == 3)))
            rows.append(row)
        if len(rows) < 30:
            print("  有效样本不足（%d），跳过" % len(rows), flush=True)
            continue
        if verbose:
            print("  阶段③ 完成，有效样本 %d，用时 %s" % (len(rows), fmt_sec(time.time() - _t)),
                  flush=True)

        # ---- 汇总 ----
        _t = time.time()
        if verbose:
            print("  阶段④：汇总统计（配对差 + 块 bootstrap + Holm 校正）…", flush=True)
        summ = _summarize(rows, H, stride)
        res["folds"].append(dict(cutoff=cutoff, test=(d.dates[te_lo], d.dates[te_hi - 1]),
                                 n=len(rows), summary=summ, transition=trans_scores,
                                 calib={k: list(map(float, cals[k])) for k in cals}))

    return res


def _a_available_window(td, H, period, stride):
    """找到 A（现有紫线）有因果折模型的区间，返回 (cutoff, te_lo, te_hi)。

    取 `path_sim` 缓存里**最后一折**的样本外区间；cutoff 设成该折起点前一根，
    保证 C/D 的训练数据完全在 A 那一折模型的训练截止点附近（同口径、都不看未来）。
    区间右端留出 H 根给真实后续。
    """
    import trend.path_sim as ps
    b = ps._load_cache(td, H)
    if not b:
        return None
    blocks = b.get("blocks") or []
    if not blocks:
        return None
    sg = blocks[-1]
    T = td.d.T
    lo, hi = int(sg["start"]), int(min(sg["end"], T - H - 1))
    if hi - lo < 60:
        return None
    # 左端再往右让一点，保证训练样本量与"折内样本外"两不误
    te_lo = lo + max(10, int(0.2 * (hi - lo)))
    return (lo - 1, te_lo, hi)


def _mkt_vol(td, i):
    """as_of 时的市场波动（近 60 根大盘对数收益的标准差）——用于分体制看稳定性。"""
    try:
        ml = np.asarray(td.p2.mkt_lg, dtype=float)
        r = np.diff(ml[:i + 1])
        if r.size < 10:
            return np.nan
        v = float(np.nanstd(r[-60:]))
        return v if np.isfinite(v) else np.nan
    except Exception:
        return np.nan


def _summarize(rows, H, stride):
    agg = {}
    dates = [r["date"] for r in rows]
    du = sorted(set(dates))
    block = int(np.ceil(H / max(1, stride))) + 1
    mv = np.array([r["mkt_vol"] for r in rows], dtype=float)
    q1, q2 = (np.nanquantile(mv, [1 / 3, 2 / 3]) if np.isfinite(mv).sum() > 20 else (np.nan, np.nan))

    def _mean(key, sel=None):
        v = np.array([r.get(key, np.nan) for r in rows if (sel is None or sel(r))], dtype=float)
        v = v[np.isfinite(v)]
        return float(v.mean()) if v.size else None

    for k in VARIANTS:
        d_ = dict(n=len(rows))
        for mk in ("mae_pt", "end_err", "shape_err", "peak_t", "trough_t",
                   "peak_val", "trough_val", "vol_ratio", "mdd_err",
                   "state_acc", "turn_acc", "mae_vs_mkt", "mkt_mae_vs_mkt",
                   "ex_end_err"):
            d_[mk] = _mean(k + "." + mk)
        for mk in ("dir_end", "step_dir", "shape_corr", "dir_ex"):
            d_[mk] = _mean(k + "." + mk)
        agg[k] = d_

    # 配对差 + 块 bootstrap（只有这些才允许下"更好/更差"的结论）
    base = np.array([r["B.mae_pt"] for r in rows], dtype=float)
    mkt_base = np.array([r["M.mae_vs_mkt"] for r in rows], dtype=float)
    stats, plist, plab = {}, [], []
    targets = [k for k in VARIANTS if k != "B"]
    for k in targets:
        diff = np.array([r.get(k + ".mae_pt", np.nan) for r in rows], dtype=float) - base
        bb = block_bootstrap(dates, diff, du, block, n_boot=1000)
        e_base = np.array([r["B.end_err"] for r in rows], dtype=float)
        diff_e = np.array([r.get(k + ".end_err", np.nan) for r in rows], dtype=float) - e_base
        bb_e = block_bootstrap(dates, diff_e, du, block, n_boot=1000)
        # 相对"跟随大盘"的配对差（衡量个股相对强弱的预测力）
        diff_m = np.array([r.get(k + ".mae_vs_mkt", np.nan) for r in rows], dtype=float) - mkt_base
        okm = np.isfinite(diff_m)
        bb_m = block_bootstrap([dates[q] for q in range(len(dates)) if okm[q]],
                               diff_m[okm], du, block, n_boot=1000) if okm.sum() > 30 else None
        stats[k] = dict(mae_diff=bb, end_diff=bb_e, mkt_diff=bb_m)
        # 单侧 p：H1 为"比零漂移更准"（差值为负）
        if bb:
            plist.append(min(bb["p"], 1.0))
            plab.append(k)
    holm_res = holm(plist, plab) if plist else {}

    # 体制分组（按 as_of 时的市场波动三档）
    groups = {}
    if np.isfinite(q1) and np.isfinite(q2):
        def sel_of(lo, hi):
            return lambda r: (np.isfinite(r["mkt_vol"]) and lo <= r["mkt_vol"] < hi)
        for name, sel in (("低波动", sel_of(-np.inf, q1)), ("中波动", sel_of(q1, q2)),
                          ("高波动", sel_of(q2, np.inf))):
            g = {}
            for k in VARIANTS:
                g[k] = _mean(k + ".mae_pt", sel)
            groups[name] = g
    return dict(agg=agg, paired=stats, holm=holm_res, groups=groups,
                block=block, n_dates=len(du))


def _eval_transition(model, d, lo, hi, H, n=150, seed=0, stride=3):
    """状态演变（第二步）的样本外成绩：多步状态分布的 Brier / log-loss。

    对照三条基线：状态不变、无条件频率、一阶马尔可夫。
    统计：按交易日期做移动块 bootstrap，比较 Brier 的配对差（负 = 我们更好）。
    """
    sm = SemiMarkov(model.stats)
    st = model.states
    samp = pick_samples(d, lo, hi, H, n, seed=seed + 3, need_states=st)
    if len(samp) < 30:
        return None
    acc = {k: [] for k in ("我们", "状态不变", "无条件", "一阶")}
    hits, pers, brier_by = [], [], {k: [] for k in acc}
    dates = []
    for (i, j) in samp:
        s0, dur0 = model.state_at(i, j)
        why = st[i + 1:i + 1 + H, j]
        if (why < 0).any():
            continue
        prob, _ = sm.forward(s0, dur0, H)
        seq = sm.viterbi(s0, dur0, H)
        got = {}
        for name, P in (("我们", prob),
                        ("状态不变", persistence_prob(model, s0, H)),
                        ("无条件", uncond_prob(model, H)),
                        ("一阶", markov1_prob(model, s0, H))):
            sc = score_state_dist(P, why)
            if sc:
                acc[name].append(sc)
                got[name] = sc["brier"]
        hits.append(float(np.mean(seq == why)))
        if s0 is not None:
            pers.append(float(np.mean(why == s0)))
        dates.append(str(d.dates[i]))
        for name in acc:
            brier_by[name].append(got.get(name, np.nan))
    out = {"n": len(hits)}
    for k, v in acc.items():
        if v:
            out[k] = dict(brier=float(np.mean([x["brier"] for x in v])),
                          logloss=float(np.mean([x["logloss"] for x in v])))
    out["viterbi_step_acc"] = float(np.mean(hits)) if hits else None
    out["persist_step_acc"] = float(np.mean(pers)) if pers else None
    # 配对块 bootstrap：我们的 Brier − 各基线的 Brier
    if hits:
        block = int(np.ceil(H / max(1, stride))) + 1
        du = sorted(set(dates))
        base = np.array(brier_by["我们"], dtype=float)
        for name in ("一阶", "无条件", "状态不变"):
            alt = np.array(brier_by[name], dtype=float)
            ok = np.isfinite(base) & np.isfinite(alt)
            if ok.sum() < 30:
                continue
            bb = block_bootstrap([dates[k] for k in range(len(dates)) if ok[k]],
                                 (base - alt)[ok], du, block, n_boot=800)
            out["vs_" + name] = bb
    return out


# ---------------------------------------------------------------- 打印


def _g(v, mul=1.0, default=np.nan):
    """None / NaN 安全取值（0.0 是合法值，不能用 `or` 判空——报印会把 0 变成 nan）。"""
    if v is None:
        return default
    try:
        v = float(v) * mul
    except Exception:
        return default
    return v if np.isfinite(v) else default


def print_report(res):
    if not res:
        print("没有结果")
        return
    for fd in res["folds"]:
        s = fd["summary"]
        print("\n" + "=" * 100)
        print("  %s H=%d  测试段 %s ~ %s  样本 %d  块长 %d  日期数 %d" % (
            res["period"], res["H"], fd["test"][0], fd["test"][1], fd["n"],
            s["block"], s["n_dates"]))
        print("=" * 100)
        print("  %-26s %8s %8s %8s %7s %7s %7s %7s %8s %8s %7s" % (
            "方法", "逐期MAE", "终点%", "形态误差", "峰位", "谷位", "波动比", "回撤误",
            "状态命中", "转换命中", "方向%"))
        for k in VARIANTS:
            a = s["agg"][k]
            print("  %-26s %8.2f %8.2f %8.2f %7.2f %7.2f %7.2f %7.2f %8.1f %8.1f %7.1f" % (
                "%s %s" % (k, VARIANT_DESC[k]), _g(a["mae_pt"]), _g(a["end_err"]),
                _g(a["shape_err"]), _g(a["peak_t"]), _g(a["trough_t"]),
                _g(a["vol_ratio"]), _g(a["mdd_err"]),
                _g(a["state_acc"], 100), _g(a["turn_acc"], 100), _g(a["dir_end"], 100)))
        print("\n  配对差（相对零漂移 B，负=更准）+ 移动块 bootstrap 95%CI：")
        for k in VARIANTS:
            if k == "B":
                continue
            b = s["paired"].get(k, {}).get("mae_diff")
            h = s["holm"].get(k, {})
            if not b:
                continue
            print("    %-24s 逐期MAE %+7.2f pt  CI [%+7.2f, %+7.2f]  p=%.3f  Holm=%.3f %s" % (
                "%s %s" % (k, VARIANT_DESC[k]), b["mean"], b["lo"], b["hi"],
                h.get("p_raw", np.nan), h.get("p_holm", np.nan),
                "✔显著更准" if h.get("sig") else ""))
        if s["groups"]:
            print("\n  按 as_of 时市场波动分组（逐期 MAE）：")
            print(("  %-6s" + " %8s" * len(VARIANTS)) % ("档位", *VARIANTS))
            for gname, g in s["groups"].items():
                print(("  %-6s" + " %8.2f" * len(VARIANTS)) % (
                    gname, *[_g(g.get(k)) for k in VARIANTS]))

        # ---- 第二张表：相对"跟随大盘"（衡量个股相对强弱的预测力）----
        print("\n  相对大盘口径（基线 M＝完全跟随大盘；这里才看得出\"谁强谁弱\"的预测力）：")
        print("  %-26s %10s %10s %10s %8s" % ("方法", "超额MAE", "M的超额MAE", "差(配对)", "超额方向%"))
        for k in VARIANTS:
            if k == "M":
                continue
            a = s["agg"][k]
            bb = s["paired"].get(k, {}).get("mkt_diff")
            print("  %-26s %10.2f %10.2f %10s %8.1f" % (
                "%s %s" % (k, VARIANT_DESC[k]), _g(a["mae_vs_mkt"]),
                _g(a.get("mkt_mae_vs_mkt")), 
                ("%+0.2f" % bb["mean"]) if bb else "  ——",
                _g(a.get("dir_ex"), 100)))
        print("  注：M 的\"超额MAE\"就是真实超额幅度；差为负 = 比\"跟着大盘走\"更准。")
        t = fd.get("transition")
        if t:
            print("\n  状态演变（第二步）样本外：n=%d  Viterbi 逐步命中 %.1f%% vs 状态不变 %.1f%%" % (
                t["n"], _g(t.get("viterbi_step_acc"), 100), _g(t.get("persist_step_acc"), 100)))
            for k in ("我们", "状态不变", "无条件", "一阶"):
                if k in t:
                    print("    %-6s Brier %.4f  logloss %.4f" % (
                        k, t[k]["brier"], t[k]["logloss"]))
            for name in ("一阶", "无条件", "状态不变"):
                bb = t.get("vs_" + name)
                if bb:
                    print("    我们 − %-6s Brier %+0.4f  CI [%+0.4f, %+0.4f]  %s" % (
                        name, bb["mean"], bb["lo"], bb["hi"],
                        "✔更准" if bb["hi"] < 0 else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--ncal", type=int, default=70)
    ap.add_argument("--folds", default="last")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--aligned", action="store_true",
                    help="把测试段挪到 A（现有紫线）有因果折模型的区间（日线必须开）")
    ap.add_argument("--out", default=None)
    ap.add_argument("--d6", action="store_true",
                    help="加跑 D6：零漂移+检索形态，但幅度改用 V3.51 的「上沿拓展」模型标定")
    ap.add_argument("--d6-all", action="store_true",
                    help="D6 不只算震荡子集（默认只保留 ER≤训练段 20%% 分位的样本，与 V3.51 验证口径一致）")
    a = ap.parse_args()
    folds_used = tuple(a.folds.split(","))
    cfgs = CFG if a.all else [(a.period, a.H, 3)]
    # 全局进度：所有档位 × 所有折 × 每个样本。桌面端 job-progress 插件读任务输出里的
    # "进度 n/m" 画进度条，所以这里只喂一条**单调递增**的全局计数（不留局部计数抢解析）。
    MARK = "①②③④⑤⑥⑦⑧⑨"
    gprog = Progress(total=len(cfgs) * len(folds_used) * a.n,
                     every=max(1, a.n // 20), label="进度")
    allres = []
    for _ci, (p, h, st) in enumerate(cfgs, 1):
        print("\n########## 档位 %s（共 %d 档，第 %d 档）%s ##########"
              % (MARK[min(_ci, 9) - 1], len(cfgs), _ci,
                 (" 已用 %s" % fmt_sec(time.time() - gprog.t0))), flush=True)
        r = run_config(p, h, stride=st, n_test=a.n, n_cal=a.ncal, folds_used=folds_used,
                       aligned=a.aligned, gprog=gprog, d6=a.d6,
                       d6_subset=(a.d6 and not a.d6_all))
        if r:
            allres.append(r)
            print_report(r)
        print("  %s 档位完成，累计已用 %s" % (MARK[min(_ci, 9) - 1],
                                          fmt_sec(time.time() - gprog.t0)), flush=True)
    gprog.finish("全部档位跑完")
    if a.out is None:
        a.out = os.path.join(ROOT, "data", "trend", "regime", "eval_regime_path.json")
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    with open(a.out, "w", encoding="utf-8") as f:
        json.dump(allres, f, ensure_ascii=False, indent=1, default=float)
    print("\n结果写入 %s" % a.out)


if __name__ == "__main__":
    main()

