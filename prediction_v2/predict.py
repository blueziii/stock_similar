# -*- coding: utf-8 -*-
"""预测引擎：把未来收益拆成「市场 + 行业 + 个股」三段，各自估计条件分布。

模型（单位：%，简单收益）：

    R_i = β_i · M + γ_i · S_i + E

    M    相似片段之后的全市场中位收益（"这类形态出现之后，大环境怎么走"）
    S_i  目标所属行业相对市场的超额（"这个行业比大盘强/弱多少"）
    E    个股自身特异收益（片段个股收益 − 市场 − 行业）
    β, γ 用目标股票**过去**的不重叠窗口做过 OLS 估计（不足 20 个窗口退回 1）

点预测 = β·median(M) + γ·median(S) + median(E)。
区间/概率/风险 = 三个分量各自的经验分布独立重抽样 combo（N_BOOT 次）。

为什么这么拆：旧版直接拿「相似片段的总收益中位」当预测，把大盘、行业、个股三段
混成一个数，谁贡献了多少完全看不出来，也没法回答"这段形态到底说明了什么"。
拆开之后每段都能单独验收（`validate.py` 会逐段报 MAE / 相关）。

诚实声明：这个拆分**不会自动带来预测能力**。V2.0 已经证明旧版形态类比在严格样本外
没有方向能力；这里的价值是把「哪一段有信息、哪一段没有」量化出来。
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "web"))
sys.path.insert(0, ROOT)

from engine import MAIN_H, UNIT  # noqa: E402
from .analog import find_analogs  # noqa: E402
from .schema import PredictionRecord, append_jsonl  # noqa: E402
from . import MODEL_VERSION  # noqa: E402

MIN_IND_CANDS = 8          # 同行业候选少于此数时，行业段改用全体候选并收缩 50%
N_BOOT = 4000
QS = (5, 10, 25, 50, 75, 90, 95)


def _pct(logret):
    return float(np.expm1(logret) * 100.0)


def _mdd(path_log):
    """峰谷回撤（%）：期内最高点 → 其后的最低点。风险管理里常用这个。"""
    a = np.asarray(path_log, dtype=np.float64)
    if a.size < 3 or not np.isfinite(a).all():
        return np.nan
    px = np.exp(a)
    peak = np.maximum.accumulate(px)
    return float(np.min(px / peak - 1.0) * 100.0)


def _mdd_from_start(path_log):
    """从预测起点算起的最大不利幅度（%）：起点价格 → 期内最低点。"""
    a = np.asarray(path_log, dtype=np.float64)
    if a.size < 3 or not np.isfinite(a).all():
        return np.nan
    px = np.exp(a)
    return float(np.min(px / px[0] - 1.0) * 100.0)


def _win_vol(path_log, W):
    """窗口内的已实现波动（%，按 W 期尺度年化到同一口径：σ_单期 × sqrt(W)）。"""
    a = np.asarray(path_log, dtype=np.float64)
    if a.size < 4 or not np.isfinite(a).all():
        return np.nan
    r = np.diff(a)
    return float(np.std(r) * np.sqrt(W) * 100.0)


def own_history_risk(d, j, i, W, n_win=20):
    """个股自身历史的基准：过去 n_win 个不重叠窗口的波动与两种回撤。只用 <= i 的数据。"""
    vols, m1, m2 = [], [], []
    t = i
    while t - W >= 0 and len(vols) < n_win:
        seg = d.Lg[t - W:t + 1, j]
        if np.isfinite(seg).all():
            vols.append(_win_vol(seg, W))
            m1.append(_mdd_from_start(seg))
            m2.append(_mdd(seg))
        t -= W
    if len(vols) < 5:
        return {}
    return {"own_vol": float(np.nanmedian(vols)),
            "own_mdd1": float(np.nanmedian(m1)),
            "own_mdd2": float(np.nanmedian(m2)),
            "n_own": len(vols)}


def ewma_vol(d, j, i, W, lam=0.94, look=250):
    """EWMA 波动率基准（λ=0.94，RiskMetrics 口径），折算到 W 期尺度。"""
    seg = d.Lg[max(0, i - look):i + 1, j].astype(np.float64)
    r = np.diff(seg)
    r = r[np.isfinite(r)]
    if len(r) < 30:
        return np.nan
    var = float(np.var(r[:20]))
    for x in r[20:]:
        var = lam * var + (1 - lam) * float(x) ** 2
    return float(np.sqrt(var) * np.sqrt(W) * 100.0)


def predict(p2, code, as_of=None, W=None, top=30, wmode="heavy",
            rng=None, save_path=None, tmpl_len=None):
    """对 (period, code, as_of) 出一次预测，返回 PredictionRecord。"""
    d = p2.d
    if code not in d.idx:
        raise ValueError("该周期下没有这只股票：%s" % code)
    j = int(d.idx[code])
    ok = np.where(np.isfinite(d.Lg[:, j]))[0]
    if len(ok) == 0:
        raise ValueError("该股无数据")
    as_of = int(ok[-1]) if as_of is None else int(as_of)
    if as_of > ok[-1]:
        as_of = int(ok[-1])
    W = int(W or MAIN_H[d.period])
    rng = rng or np.random.default_rng(0)

    r, cands = find_analogs(p2.E, d.period, code, as_of, top=top, wmode=wmode,
                            tmpl_len=tmpl_len)
    base = d.base_at(W)
    k_t = int(p2.k_of[j])

    rs, ms, ss, cs, es = [], [], [], [], []
    mdds, mdd1s, vols = [], [], []
    for c in cands:
        si, ci = int(c["si"]), int(c["ci"])
        if si + W > as_of:                     # 双保险：engine 已经截断过
            continue
        a, b = d.Lg[si, ci], d.Lg[si + W, ci]
        if not (np.isfinite(a) and np.isfinite(b)):
            continue
        r_i = _pct(float(b - a))
        m_i = _pct(float(base[si])) if np.isfinite(base[si]) else np.nan
        k_i = int(p2.k_of[ci])
        ex = p2.ind_excess(si, si + W, k_i)
        s_i = _pct(ex) if np.isfinite(ex) else 0.0
        if not np.isfinite(m_i):
            continue
        rs.append(r_i)
        ms.append(m_i)
        ss.append(s_i)
        cs.append(c["code"])
        es.append(c["end"])
        seg = d.Lg[si:si + W + 1, ci]
        mdds.append(_mdd(seg))
        mdd1s.append(_mdd_from_start(seg))
        vols.append(_win_vol(seg, W))
    if len(rs) < 10:
        raise ValueError("候选片段不足（严格口径下需要更多历史）")

    rs, ms, ss = np.array(rs), np.array(ms), np.array(ss)
    eps = rs - ms - ss

    m_hat = float(np.median(ms))
    same = np.array([s for s, c in zip(ss, cs)
                     if int(p2.k_of[d.idx[c]]) == k_t])
    if k_t >= 0 and len(same) >= MIN_IND_CANDS:
        s_hat, s_pool, ind_src = float(np.median(same)), same, "same_industry"
    else:
        s_hat, s_pool, ind_src = 0.5 * float(np.median(ss)), ss, "all_shrunk"
    e_hat = float(np.median(eps))

    beta, gamma, n_win = p2.exposures(j, as_of, W)
    if n_win == 0:
        beta, gamma = 1.0, 1.0

    pred = beta * m_hat + gamma * s_hat + e_hat

    # ---- 区间 / 概率 / 风险 ----
    # 关键：按**同一条候选片段**把三段加起来（联合抽样），而不是三个分量各自独立抽。
    # 独立抽样等于假设市场/行业/个股不相关，方差被系统性低估，
    # 实测（v2.2 前一版）日线 60 天的 p10~p90 只覆盖 69%，而标称是 80%。
    tot_j = beta * ms + gamma * ss + eps
    if len(tot_j) >= 10:
        mm = rng.choice(tot_j, N_BOOT, replace=True)
    else:                                   # 退化路径：分量独立抽
        mm = (beta * rng.choice(ms, N_BOOT, replace=True)
              + gamma * rng.choice(s_pool, N_BOOT, replace=True)
              + rng.choice(eps, N_BOOT, replace=True))
    tot = mm
    # 中心对齐：三段各自的中位相加 = 点预测，但「和的中位」不等于「中位之和」（分量右偏），
    # 直接把联合分布的区间挂在点预测上，避免出现「点预测 +9.7% 但区间中位 +16%」这种自相矛盾。
    tot = tot - float(np.median(tot)) + pred
    q = {("p%d" % p): round(float(np.percentile(tot, p)), 2) for p in QS}
    up = float(np.mean(tot > 0))
    p5 = float(np.percentile(tot, 5))
    tail = tot[tot <= p5]
    es5 = float(tail.mean()) if len(tail) else p5

    # ---- 风险：两种最大回撤 + 未来波动（都是"候选片段同期发生过的"）----
    mdd = np.array([x for x in mdds if np.isfinite(x)], dtype=np.float64)
    m1 = np.array([x for x in mdd1s if np.isfinite(x)], dtype=np.float64)
    vv = np.array([x for x in vols if np.isfinite(x)], dtype=np.float64)
    mq = mq1 = vq = {}
    if len(mdd) >= 10:
        mq = {("p%d" % p): round(float(np.percentile(mdd, p)), 2) for p in (10, 50, 90)}
    if len(m1) >= 10:
        mq1 = {("p%d" % p): round(float(np.percentile(m1, p)), 2) for p in (10, 50, 90)}
    if len(vv) >= 10:
        vq = {"p50": round(float(np.median(vv)), 2), "p90": round(float(np.percentile(vv, 90)), 2)}
    base_risk = own_history_risk(d, j, as_of, W)
    base_risk["ewma_vol"] = round(ewma_vol(d, j, as_of, W), 2)

    # ---- 置信度（未校准，只用于分档；V2.2 再标定） ----
    eff_n = int(r.get("effN", 0))
    signs = [np.sign(m_hat), np.sign(s_hat), np.sign(e_hat)]
    agree = 1.0 if (all(s > 0 for s in signs) or all(s < 0 for s in signs)) else 0.0
    conf = (0.45 * min(1.0, eff_n / 8.0)
            + 0.25 * (1.0 if ind_src == "same_industry" else 0.6)
            + 0.15 * agree
            + 0.15 * min(1.0, len(rs) / 30.0))

    rec = PredictionRecord(
        symbol=code, name=d.names[j], period=d.period,
        as_of=d.dates[as_of], as_of_index=as_of,
        horizon=W, unit=UNIT[d.period],
        industry=p2.ind_names[k_t] if k_t >= 0 else "",
        industry_fine=p2.fine_of[j],
        analog_returns=[round(float(x), 2) for x in rs],
        analog_market=[round(float(x), 2) for x in ms],
        analog_industry=[round(float(x), 2) for x in ss],
        analog_codes=list(cs), analog_ends=list(es),
        market_state=p2.market_state(as_of - 1),
        industry_state=p2.industry_state(as_of - 1, k_t),
        vol_state=p2.vol_state(j, as_of - 1),
        relative_strength=round(float(p2.relative_strength(j, as_of - 1)), 3),
        beta=round(beta, 3), gamma=round(gamma, 3),
        pred_market=round(beta * m_hat, 2),
        pred_industry=round(gamma * s_hat, 2),
        pred_stock=round(e_hat, 2),
        industry_source=ind_src,
        n_used=int(len(rs)), eff_n=eff_n,
        predicted_return=round(float(pred), 2),
        up_probability=round(up, 3), down_probability=round(1.0 - up, 3),
        quantiles=q, downside_risk=round(es5, 2),
        mdd_quantiles=mq, pred_mdd=mq.get("p50", 0.0),
        mdd1_quantiles=mq1, vol_quantiles=vq, base_risk=base_risk,
        confidence=round(float(conf), 3), model_version=MODEL_VERSION,
    )
    if save_path:
        append_jsonl(save_path, rec)
    return rec


def format_report(rec):
    """控制台简表（也用于 README 的样例）。"""
    lines = [
        "%s %s  截至 %s  ·  看未来 %d %s" % (rec.symbol, rec.name, rec.as_of,
                                            rec.horizon, rec.unit),
        "  点预测 %+.1f%%（模型概率 %.0f%%，未通过样本外检验，仅调试用）· 80%% 区间 %.1f ~ %.1f%% · 5%% 尾部 %+.1f%%"
        % (rec.predicted_return, rec.up_probability * 100,
           rec.quantiles.get("p10", 0), rec.quantiles.get("p90", 0),
           rec.downside_risk),
        "  拆解：市场 %+.1f（β=%.2f）· 行业 %+.1f（γ=%.2f，%s）· 个股 %+.1f"
        % (rec.pred_market, rec.beta, rec.pred_industry, rec.gamma,
           rec.industry_source, rec.pred_stock),
        "  样本 %d 段 / 独立情形 %d 个 · 置信度 %.2f（未校准）"
        % (rec.n_used, rec.eff_n, rec.confidence),
    ]
    return "\n".join(lines)
