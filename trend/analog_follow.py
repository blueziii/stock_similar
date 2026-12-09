# -*- coding: utf-8 -*-
"""独立实验：把"历史相似片段的真实后续"当作预测器，四组对照比样本外增益。

用户复核提出的 P1（第 4 步）：`web/engine.py` 找到的 30 段历史相似行情**只展示了后续**，
没有真正进入未来路径模型。要做联合预测之前，先回答一个更基础的问题：

    这四种"挑历史片段"的方式，哪一种的**后续**真的有样本外预测增益？

四组对照（每组的预测 = 被选中片段在 H 期后**超额收益**的均值）：

    A_similar   按形态距离取最近 30 段（六维特征标准化后的欧氏距离）
    B_stage     同"趋势阶段"的片段里随机 30 段（不看形态距离）
    C_vol       同"波动档"（vol_state 三分位）的片段里随机 30 段
    D_joint     同阶段 + 同波动档 + 同市场环境 → 再按形态距离取 30 段

基准：零漂移（预测超额 = 0）。评价：全局 MAE 与之差（正=有用）、方向命中、
逐日截面 IC、以及"按时点整块"的 bootstrap CI（同一天几千只股票高度相关，不能按行重抽）。

**因果铁律**（错了这个实验就没有意义）：
  · 特征只用 query 时点及之前（面板本身保证）；
  · 候选片段必须 `didx + H <= i`（后续已走完）且 `didx + L <= i`（特征有足够历史）；
  · 候选与 query 的时点间隔必须 `>= H`，否则候选的"后续"和 query 的"后续"重叠，
    等于把 query 自己的未来塞给邻居；
  · 排除 query 自己那一行，以及同一只股票重叠窗口的行。

用法：
    python -m trend.analog_follow --period w --H 26 --dates 30 --stocks 120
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
from trend.path_predict import load_or_build_panel  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")
L = 52                      # 模板长度（与 engine.TMPL_LEN 的周线默认一致，仅用于"特征够长"的判断）
TOPN = 30                   # 与页面上的"相似案例"条数一致
ARMS = ("A_similar", "B_stage", "C_vol", "D_joint")


def _zscore_rows(X, didx):
    """按**同一时点**横截面标准化：跨时间比距离必须先对齐不同时期的幅度。"""
    import warnings
    Z = np.full(X.shape, np.nan, dtype=np.float32)
    for d in np.unique(didx):
        m = didx == d
        seg = X[m]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mu = np.nanmean(seg, axis=0)
            sd = np.nanstd(seg, axis=0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-9), sd, 1.0)
        Z[m] = (seg - mu) / sd
    return Z


def _stage_labels(td, dates_used):
    """每个用到的时点，全市场每只股票的阶段标签（只用当时及之前的数据）。"""
    from trend.structure import stage_of
    d = td.d
    out = {}
    for i in dates_used:
        cols = np.where(np.isfinite(d.Lg[i]) & (i < d.T))[0]
        lab = stage_of(d, int(i), cols)
        idx = {int(c): str(l) for c, l in zip(cols, lab)}
        out[int(i)] = idx
    return out


def _boot_gain(err_arm, err_base, didx, B=400, seed=0):
    """MAE 改进量的区块 bootstrap CI（按时点整块重抽）。"""
    u = np.array(sorted(set(didx.tolist())))
    if len(u) < 3:
        return None, None, None
    idx_of = {d: np.where(didx == d)[0] for d in u}
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(B):
        pick = rng.choice(u, len(u), replace=True)
        ii = np.concatenate([idx_of[d] for d in pick])
        vals.append(float(np.mean(err_base[ii]) - np.mean(err_arm[ii])))
    v = np.array(vals) * 100
    return (round(float(np.mean(v)), 3),
            round(float(np.percentile(v, 2.5)), 3),
            round(float(np.percentile(v, 97.5)), 3))


def run(period="w", H=26, stride=3, n_dates=30, n_stocks=120, topn=TOPN,
        seed=0, save=True, verbose=True):
    t0 = time.time()
    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, H, stride, 40, verbose=False, require_label=False)
    X, didx, jidx, dates = P["X"], P["didx"], P["jidx"], P["dates"]
    feats = list(P["features"])
    vol_col = feats.index("vol_state") if "vol_state" in feats else None
    mom_col = feats.index("mkt_mom20") if "mkt_mom20" in feats else None

    # 目标：H 期后**超额**收益（与 path_sim 的标签同口径，才能和零漂移比）
    T = d.T
    y = np.full(len(didx), np.nan)
    okend = didx + H < T
    mkt = td.p2.mkt_lg if hasattr(td, "p2") else None
    y[okend] = (d.Lg[didx[okend] + H, jidx[okend]] - d.Lg[didx[okend], jidx[okend]])
    if mkt is not None:
        y[okend] -= (mkt[didx[okend] + H] - mkt[didx[okend]])

    Z = _zscore_rows(X, didx)
    ud = sorted(set(didx.tolist()))
    # 评估段：最后 45% 的时点（前面的留给"历史候选"积累）
    ev_lo = int(round(len(ud) * 0.55))
    ev_dates = ud[ev_lo:]
    step = max(1, len(ev_dates) // max(1, n_dates))
    pick = ev_dates[::step][:n_dates]
    stages = _stage_labels(td, pick)
    if verbose:
        print(f"[analog] {period} H={H}：查询 {len(pick)} 个时点 × 最多 {n_stocks} 只，"
              f"对照 {len(ARMS)} 组；面板 {len(didx):,} 行", flush=True)

    rows, meta = [], []
    rng = np.random.default_rng(seed)
    for i in pick:
        qsel = np.where(didx == i)[0]
        if qsel.size < 50:
            continue
        qsel = rng.choice(qsel, size=min(n_stocks, qsel.size), replace=False)
        # 候选池：后续已走完 + 特征有历史 + 与 query 至少隔 H 期
        cand = np.where((didx + H <= i) & (didx + L <= i) & (np.abs(didx - i) >= H)
                        & np.isfinite(y))[0]
        if cand.size < 200:
            continue
        Zc, yc, dc, jc = Z[cand], y[cand], didx[cand], jidx[cand]
        stage_i = stages.get(int(i), {})
        cand_stage = np.array([stage_i.get(str(d.codes[int(j)]), "?") for j in jc], dtype=object)
        # 市场环境档：当天 mkt_mom20 的三分位（跨时间可比：用全样本分位作固定阈值）
        if mom_col is not None:
            mv = X[cand, mom_col]
            q1, q2 = np.nanpercentile(X[:, mom_col], [33, 66])
            cand_mkt = np.digitize(mv, [q1, q2])
            q_mkt = int(np.digitize(X[qsel, mom_col].mean(), [q1, q2]))
        else:
            cand_mkt = np.zeros(len(cand), dtype=int)
            q_mkt = 0
        if vol_col is not None:
            vv = X[cand, vol_col]
            vq1, vq2 = np.nanpercentile(X[:, vol_col], [33, 66])
            cand_vol = np.digitize(vv, [vq1, vq2])
        else:
            cand_vol = np.zeros(len(cand), dtype=int)

        for qi in qsel:
            j = int(jidx[qi])
            if not np.isfinite(y[qi]):
                continue                      # 后续还没走完的 query 不能当评估样本
            code = str(d.codes[j])
            q_stage = stage_i.get(code, "?")
            q_vol = int(np.digitize(X[qi, vol_col], [vq1, vq2])) if vol_col is not None else 0
            Zq = Z[qi]
            base = np.abs(Zc - Zq)
            dist = np.nanmean(np.where(np.isfinite(base), base, 0.0), axis=1)
            dist[jc == j] = np.inf                    # 同股一律排除（形态几乎相同，等于抄自己）
            rec = dict(period=period, H=H, as_of=str(d.dates[int(i)]), code=code,
                       y=float(y[qi]), q_stage=q_stage, q_vol=q_vol)

            def _mean(pick_idx, name):
                if pick_idx.size == 0:
                    rec[name] = np.nan
                    return
                rec[name] = float(np.mean(yc[pick_idx]))

            # A：纯形态距离
            _mean(np.argsort(np.where(np.isfinite(dist), dist, np.inf))[:topn], "A_similar")
            # B：同阶段，随机 30
            same_stage = np.where(cand_stage == q_stage)[0]
            if same_stage.size:
                take = rng.choice(same_stage, size=min(topn, same_stage.size), replace=False)
                _mean(take, "B_stage")
            else:
                rec["B_stage"] = np.nan
            # C：同波动档，随机 30
            same_vol = np.where(cand_vol == q_vol)[0]
            if same_vol.size:
                take = rng.choice(same_vol, size=min(topn, same_vol.size), replace=False)
                _mean(take, "C_vol")
            else:
                rec["C_vol"] = np.nan
            # D：同阶段 + 同波动 + 同市场环境，再按距离取 30
            joint = np.where((cand_stage == q_stage) & (cand_vol == q_vol) & (cand_mkt == q_mkt))[0]
            if joint.size >= 10:
                order = joint[np.argsort(dist[joint])][:topn]
                _mean(order, "D_joint")
            else:
                rec["D_joint"] = np.nan
            rows.append(rec)
        meta.append(dict(as_of=str(d.dates[int(i)]), n_cand=int(cand.size),
                         n_query=int(qsel.size)))
    if not rows:
        print("没有可用样本（候选池太小？）")
        return None

    yd = np.array([r["y"] for r in rows], dtype=float)
    # 用 as_of 字符串还原时点下标（整块 bootstrap 需要"同一天的样本归一块"）
    dstr = np.array([r["as_of"] for r in rows])
    err_base = np.abs(yd - 0.0)

    res = {"period": period, "H": H, "n": len(rows), "topn": topn,
           "zero_mae_pt": round(float(np.mean(err_base)) * 100, 3),           "note": ("预测=被选中片段 H 期后超额收益的均值；基准=零漂移（超额 0）；"
                    "MAE 单位 pp；gain>0 表示比零漂移准；CI 按时点整块重抽"),
           "arms": {}, "folds": meta}
    print(f"\n{'组':<11}{'MAE':>8}{'零漂移':>8}{'改进pp':>9}{'95%CI':>18}{'方向命中':>9}{'IC均值':>9}{'有效样本':>9}")
    for arm in ARMS:
        pred = np.array([r[arm] for r in rows], dtype=float)
        ok = np.isfinite(pred) & np.isfinite(yd)
        if ok.sum() < 100:
            res["arms"][arm] = dict(n=int(ok.sum()), status="insufficient")
            print(f"{arm:<11}{'—':>8}{'—':>8}{'—':>9}{'样本不足':>18}")
            continue
        err = np.abs(pred[ok] - yd[ok])
        mae = float(np.mean(err)) * 100
        gain, lo, hi = _boot_gain(err, err_base[ok], np.array(
            [list(sorted(set(dstr.tolist()))).index(x) for x in dstr[ok]]))
        hit = float(np.mean((np.sign(pred[ok]) == np.sign(yd[ok])) & (np.sign(yd[ok]) != 0))) * 100
        # 逐日截面 IC
        ics = []
        for dt in sorted(set(dstr[ok].tolist())):
            m = ok & (dstr == dt)
            if m.sum() < 30:
                continue
            p_, a_ = pred[m], yd[m]
            if np.std(p_) < 1e-12:
                continue
            ics.append(float(np.corrcoef(np.argsort(np.argsort(p_)), np.argsort(np.argsort(a_)))[0, 1]))
        res["arms"][arm] = dict(n=int(ok.sum()), mae_pt=round(mae, 3), gain_pt=gain,
                                gain_ci=[lo, hi], dir_hit_pct=round(hit, 1),
                                ic_mean=(round(float(np.mean(ics)), 4) if ics else None),
                                ci_excludes_zero=bool(lo is not None and lo > 0))
        print(f"{arm:<11}{mae:>8.2f}{res['zero_mae_pt']:>8.2f}{gain:>9.3f}"
              f"{('[%+.3f, %+.3f]' % (lo, hi)) if lo is not None else '—':>18}"
              f"{hit:>8.1f}%{(res['arms'][arm]['ic_mean'] or 0):>9.3f}{ok.sum():>9}")

    best = max((a for a in ARMS if res["arms"].get(a, {}).get("gain_ci")),
               key=lambda a: res["arms"][a]["gain_pt"], default=None)
    passed = [a for a in ARMS if res["arms"].get(a, {}).get("ci_excludes_zero")]
    res["verdict"] = dict(
        best_arm=best, arms_with_positive_ci=passed,
        conclusion=("有组别拿到显著增益：" + "、".join(passed)) if passed else
        ("**四组都没有拿到显著增益**（CI 下界都 ≤ 0）→ 历史相似片段的后续还不能当作预测器，"
         "紫线继续只用模型骨架 + 残差情景"))
    print(f"\n=== 结论 ===\n  {res['verdict']['conclusion']}")
    if save:
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, f"analog_follow_{period}_H{H}.json")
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
    ap.add_argument("--dates", type=int, default=30)
    ap.add_argument("--stocks", type=int, default=120)
    ap.add_argument("--topn", type=int, default=TOPN)
    a = ap.parse_args()
    run(a.period, a.H, a.stride, a.dates, a.stocks, a.topn)
