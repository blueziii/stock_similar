# -*- coding: utf-8 -*-
"""把一条预测快照整理成「页面能直接渲染的报告」。

报告结构（V2.5）：独立案例数与时间跨度 / 基础风险（EWMA 波动 + 自身历史回撤）/ 历史上涨频率 /
历史相似走势。数字一律走**校准后**口径（`data/calibration_v2.json`），并在报告里标出
哪些项有样本外证据、哪些项只是描述。

注意：这里不会把"没有证据的东西"包装成有证据——
点预测在 V2.0/V2.1 已被证明没有方向能力，所以报告里点预测后面永远跟一句
「历史上这个档位的最优收缩系数是 k，收缩后 MAE 与"猜 0"持平」这类说明。
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from prediction_v2.analog import find_analogs  # noqa: E402
from prediction_v2.predict import predict  # noqa: E402
from prediction_v2.baseline import risk_baseline  # noqa: E402
from prediction_v2 import MODEL_VERSION  # noqa: E402

CAL_PATH = os.path.join(ROOT, "data", "calibration_v2.json")
PRED_DIR = os.path.join(ROOT, "data", "predictions")
_SNAP = {}


def _snapshot(period, W):
    """读该 (周期, 档位) 的历史快照，用于「同环境历史误差」「最近样本外窗口表现」。"""
    key = (period, W)
    if key in _SNAP:
        return _SNAP[key]
    from prediction_v2.schema import read_jsonl
    fp = os.path.join(PRED_DIR, "pred_%s_%s_%s.jsonl" % (period, W, MODEL_VERSION))
    recs = [r for r in read_jsonl(fp) if r.actual_return is not None] if os.path.exists(fp) else []
    _SNAP[key] = recs
    return recs


def _trust_stats(recs, k, vz_now):
    """可信度的六个量：独立案例数、有效时间跨度、案例分歧、波动位置、同环境历史误差、最近窗口表现。"""
    out = {}
    if not recs:
        return out
    acts = np.array([r.actual_return for r in recs], dtype=float)
    preds = np.array([r.predicted_return for r in recs], dtype=float)
    zs = np.array([float((r.vol_state or {}).get("z") or 0.0) for r in recs])
    err = np.abs(k * preds - acts)
    ok = np.isfinite(err)
    out["mae_all"] = float(np.mean(err[ok])) if ok.any() else None
    # 同波动状态（±0.5）的历史误差
    sel = ok & (np.abs(zs - vz_now) <= 0.5)
    out["mae_same_vol"] = float(np.mean(err[sel])) if sel.sum() >= 30 else None
    out["n_same_vol"] = int(sel.sum())
    # 最近两个时点的误差
    dates = sorted({r.as_of for r in recs})[-2:]
    sel2 = ok & np.isin([r.as_of for r in recs], dates)
    out["mae_recent"] = float(np.mean(err[sel2])) if sel2.sum() >= 20 else None
    try:                                  # 页面只显示普通日期，不显示 2026W01 这种周标签
        from web.engine import iso_from_week as _iso
        out["recent_dates"] = [_iso(x) for x in dates]
    except Exception:
        out["recent_dates"] = dates
    return out


def load_cal(period, W):
    try:
        with open(CAL_PATH, encoding="utf-8") as f:
            allc = json.load(f)
    except Exception:
        return None, {}
    key = "%s_%s_%s" % (period, W, MODEL_VERSION)
    cal = allc.get(key)
    if not cal:
        return None, allc
    return cal, allc


def _group_f(cal, z):
    """按个股波动状态挑区间宽度系数。"""
    f_grp = cal.get("f_by_vol") or []
    edges = cal.get("vol_edges") or []
    if not f_grp:
        return cal.get("f", 1.0)
    g = 0
    for e in edges:
        if z >= e:
            g += 1
    return f_grp[min(g, len(f_grp) - 1)]


def _cases(p2, code, as_of, W, n=6, L=None):
    """最相似的 n 段：归一化收盘路径（比对段 + 之后 W 期）。"""
    from engine import TMPL_LEN
    d = p2.d
    L = int(L or TMPL_LEN.get(d.period, 52))
    try:
        _, cands = find_analogs(p2.E, d.period, code, as_of, top=max(40, n * 8), tmpl_len=L)
    except Exception:
        return []
    out, spans = [], []
    for c in cands:
        si, ci = int(c["si"]), int(c["ci"])
        st = si - L + 1
        if st < 0:
            continue
        # 展示去重：模板区间与已选片段重叠超过 90% 就跳过（同一波行情只留一段）
        if any(min(si, s0 + L - 1) - max(st, s0) > int(L * 0.9) for s0 in spans):
            continue
        seg = d.Lg[st:si + W + 1, ci].astype(np.float64)
        if len(seg) != L + W or not np.isfinite(seg).all():
            continue
        spans.append(st)
        base = float(np.exp(seg[L - 1]))
        out.append({"code": d.codes[ci], "name": d.names[ci],
                    "start": d.dates[st], "end": d.dates[si],
                    "ret": round(float(np.expm1(seg[-1] - seg[L - 1]) * 100), 1),
                    "path": [round(float(v), 4) for v in (np.exp(seg) / base - 1.0)]})
        if len(out) >= n:
            break
    return out


def build_report(p2, code, as_of=None, W=None, top=30, cal_override=None, tmpl_len=None):
    from engine import MAIN_H, TMPL_LEN, UNIT
    d = p2.d
    W = int(W or MAIN_H[d.period])
    rec = predict(p2, code, as_of=as_of, W=W, top=top, tmpl_len=tmpl_len)
    L = int(tmpl_len or TMPL_LEN.get(d.period, 52))
    j = int(d.idx[code])

    # V2.5.1：正式报告**不再**读 data/calibration_v2.json 的区间系数。
    # 依据（V2.2 固定系数 / V2.5.1 滚动系数）在两段验收里都不稳定，产品决定用**原始分位**。
    cal, _ = load_cal(d.period, W)
    cal = cal_override or cal
    z = float((rec.vol_state or {}).get("z") or 0.0)
    k = 1.0          # 不做点预测收缩（点预测本来就不展示）
    lam = 1.0        # 不做概率校准（未通过检验）
    f = 1.0          # 区间用原始 p10/p90
    g = 1.0          # 回撤区间也用原始分位

    p = rec.predicted_return
    cen = k * p
    p10 = cen + f * (rec.quantiles.get("p10", cen) - p)
    p90 = cen + f * (rec.quantiles.get("p90", cen) - p)
    up = 0.5 + lam * (rec.up_probability - 0.5)
    m50 = rec.mdd_quantiles.get("p50")
    m10 = rec.mdd_quantiles.get("p10")
    m90 = rec.mdd_quantiles.get("p90")
    mdd_lo = mdd_hi = None
    if m50 is not None:
        mdd_lo = m50 + g * (m10 - m50)
        mdd_hi = m50 + g * (m90 - m50)
    m1 = rec.mdd1_quantiles or {}
    vq = rec.vol_quantiles or {}
    br = rec.base_risk or {}

    # 正式的风险估计：EWMA 波动 + 个股自身历史分布（V2.5 起产品用这一套）
    j_idx = int(d.idx[code])
    i_now = int(rec.as_of_index)   # 与页面现价用同一根 K 线（快照里的状态特征当初用的是 as_of-1，偏保守）
    br_all = risk_baseline(d, j_idx, i_now, W)
    ids = [e for e in (rec.analog_ends or []) if e]
    if ids:
        br_all["span"] = [min(ids), max(ids)]
    # 个股自身历史的区间跨度（用于「统计时间范围」）
    own_span_end = d.dates[i_now]
    own_span_start = d.dates[max(0, i_now - W * br_all.get("n_windows", 0))] \
        if br_all.get("n_windows") else d.dates[0]
    br_all["own_span"] = [own_span_start, own_span_end]

    # 概率是否值得展示：只有样本外 BSS 为正、且 bootstrap 置信区间下界 > 0 才算通过
    prob_ok, bss = False, None
    if cal and cal.get("hold"):
        bss = (cal["hold"].get("bss") or {})
        prob_ok = bool(bss and bss.get("bss_lo", -1) > 0)
    base_up = None
    if cal and cal.get("hold"):
        base_up = cal["hold"].get("up_actual")

    snap = _snapshot(d.period, W)
    trust = _trust_stats(snap, k, z)
    trust["vol_z"] = round(z, 2)
    trust["effN"] = rec.eff_n
    ends = [e for e in (rec.analog_ends or []) if e]
    if ends:
        trust["span"] = [min(ends), max(ends)]
    if rec.analog_returns:
        ar = np.asarray(rec.analog_returns, dtype=float)
        trust["disp_iqr"] = float(np.percentile(ar, 75) - np.percentile(ar, 25))
        trust["disp_min"] = float(ar.min())
        trust["disp_max"] = float(ar.max())

    # ---- 预测依据（能算的都算，不能算的如实说）----
    st = rec.market_state or {}
    ist = rec.industry_state or {}
    basis = []
    basis.append({"name": "历史上像它的片段",
                  "value": "找到 %d 段，去掉重复后 %d 段" % (rec.n_used, rec.eff_n),
                  "note": "只用了预测时点之前就发生完的历史，不会偷看未来",
                  "grade": "可参考" if rec.eff_n >= 8 else ("仅供参考" if rec.eff_n > 0 else "没有")})
    mom = st.get("mom")
    basis.append({"name": "大盘环境",
                  "value": ("近 20 期大盘 %+.1f%%" % (mom * 100)) if mom is not None else "无数据",
                  "note": "只当背景：把它加进模型后，误差没有变小",
                  "grade": "仅供参考"})
    sz = ist.get("strength_z")
    basis.append({"name": "行业在涨还是在跌",
                  "value": ("%s，比大盘 %+.2f 个标准差" % (rec.industry or "—", sz)) if sz is not None else "—",
                  "note": "对判断“谁比谁强”帮助很小，没放进模型的结论",
                  "grade": "仅供参考"})
    basis.append({"name": "几个周期方向是否一致",
                  "value": "没用上",
                  "note": "检验后发现无效：一致的、矛盾的，两种情况下准确率都只有 46~57%",
                  "grade": "没用上"})
    basis.append({"name": "历史上涨比例",
                  "value": "检验没过" if not bss or bss["bss"] <= 0 or bss["bss_lo"] <= 0 else "通过检验",
                  "note": "判定方法：拿没参与训练的历史数据比“按历史比例猜”，"
                          "只有稳定更好才算通过；本档位没通过，所以只当比例看，不当概率用",
                  "grade": "不可用"})

    return {
        "model": MODEL_VERSION,
        "period": d.period, "unit": UNIT[d.period],
        "symbol": code, "name": d.names[j], "industry": rec.industry,
        "as_of": rec.as_of, "horizon": W,
        "price": round(float(np.exp(d.Lg[int(rec.as_of_index), j])), 2),
        # A：历史相似案例
        "cases": _cases(p2, code, int(rec.as_of_index), W, L=L),
        # B：基础风险估计（正式使用）—— EWMA 波动 + 个股自身历史分布
        "base": br_all,
        # 相似案例的风险数字：只作对照，不参与预测（V2.4 验收：没有增量信息）
        "analog_risk": {
            "vol": vq.get("p50"), "mdd1": m1.get("p50"), "mdd2": m50,
            "note": "只作对照：检验显示不如上面的算法",
        },
        # C：历史上涨频率（不是概率预测）
        "freq": {
            "up": br_all.get("up_freq"),
            "n": br_all.get("n_ret"),
            "span": br_all.get("span"),
            "note": "过去这些窗口里上涨的比例，不是未来上涨概率（检验没通过）",
        },
        # 收益区间（不提供点预测作为目标价）
        "range": {"point": round(cen, 1), "p10": round(p10, 1), "p90": round(p90, 1),
                  "es5": rec.downside_risk, "k": k, "f": round(f, 2),
                  "version": "raw"},   # raw = 相似片段结局的原始 p10/p90，不做校准缩放
        "parts": {"market": rec.pred_market, "industry": rec.pred_industry,
                  "stock": rec.pred_stock, "beta": rec.beta, "gamma": rec.gamma,
                  "industry_source": rec.industry_source},
        "trust": trust,
        "basis": basis,
        "raw": {"point": p, "p10": rec.quantiles.get("p10"), "p90": rec.quantiles.get("p90"),
                "up": rec.up_probability, "n": rec.n_used, "effN": rec.eff_n,
                "mdd_p50": m50, "mdd_p10": m10, "mdd_p90": m90, "es5": rec.downside_risk},
        "cal": {"k": k, "f": round(f, 2), "lam": lam, "g": g, "applied": bool(cal)},
        "notes": [
            "不提供“目标价”：模型算出来的价位和“假设不涨不跌”差不多，当目标价用会误导。",
            "上面的风险数字只用这只股票自己的历史算；相似案例的数字只作对照——检验显示它更差。",
            "“历史上涨比例”只是过去发生过的比例，不是对未来的概率预测（检验没通过）。",
        ],
    }
