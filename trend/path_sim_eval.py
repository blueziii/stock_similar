# -*- coding: utf-8 -*-
"""V2.8.2 验收：把"旧的主线（逐节点中位数+插值）"和"新的代表性情景（medoid）"放到同一批
样本外样本上，比较**形态统计量**是否更接近真实走势，以及**收益准确性**有没有变化。

形态指标（每条路径一个值）：终点收益、实现波动、最大回撤、一阶收益自相关 AC(1)、
波动聚集 AC(|r|)；同时按当前波动状态分三档看。

明确：这里比较的是"像不像真实走势"，**不是预测能力**。终点 MAE 只用来确认没有变差。

用法：
    python -m trend.path_sim_eval --period w --H 26 --dates 12 --stocks 40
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

from trend.data import TrendData, FEATURE_ORDER  # noqa: E402
from trend.path_predict import load_or_build_panel, get_cache  # noqa: E402
from trend.path_sim import (simulate, PANEL_MIN_HIST, _models_for,  # noqa: E402
                            _load_cache as _load_sim, cache_ok as _sim_ok)

OUT = os.path.join(ROOT, "data", "trend")


def _stats(price):
    p = np.asarray(price, dtype=float)
    if len(p) < 3 or not np.all(np.isfinite(p)):
        return None
    r = np.diff(np.log(p))
    peak = np.maximum.accumulate(p)
    mdd = float(np.min(p / peak - 1))
    ac1 = float(np.corrcoef(r[:-1], r[1:])[0, 1]) if len(r) > 3 and r[:-1].std() > 1e-12 else 0.0
    a = np.abs(r)
    acr = float(np.corrcoef(a[:-1], a[1:])[0, 1]) if len(a) > 3 and a[:-1].std() > 1e-12 else 0.0
    return dict(end=float(np.expm1(np.log(p[-1] / p[0])) * 100),
                vol=float(np.std(r) * 100), mdd=mdd * 100, ac1=ac1, acr=acr)


def _agg(rows):
    if not rows:
        return {}
    out = {}
    for k in ("end", "vol", "mdd", "ac1", "acr"):
        v = np.array([r[k] for r in rows], dtype=float)
        out[k] = dict(mean=round(float(np.mean(v)), 3), p10=round(float(np.percentile(v, 10)), 3),
                      p50=round(float(np.median(v)), 3), p90=round(float(np.percentile(v, 90)), 3))
    return out


def run(period="w", H=26, n_dates=12, n_stocks=40, seed=0, save=True):
    t0 = time.time()
    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, H, {"d": 10, "w": 3, "m": 1}.get(period, 3),
                            PANEL_MIN_HIST.get(period, 40), require_label=False)
    X, didx, jidx, dates = P["X"], P["didx"], P["jidx"], P["dates"]
    b = get_cache(td, H=H)
    nodes = sorted(b["reg"].keys())
    # 旧基线的模型必须**因果**：`get_cache()["reg"]` 是用**全部历史（含本次评估时点）**训的，
    # 拿它在样本外时点上做预测等于把答案喂给对照组 → "旧主线 vs 新 medoid" 这个对比是废的
    # （审计实测：旧基线因此系统性偏好）。这里用与 `simulate()` 完全相同的取模型规则
    # （`_models_for`：as_of 在最终模型因果边界之后才用最终模型，否则用该折模型）。
    sim_b = _load_sim(td, H)
    ok_sim, why_sim = _sim_ok(sim_b, td, H)
    if not ok_sim:
        print(f"[eval] path_sim 缓存不可用（{why_sim or '无缓存'}）→ 无法做因果对比，请先重建")
        return None
    ud = sorted(set(dates.tolist()))
    oos = ud[int(round(len(ud) * 0.75)):]          # 样本外段
    pick_dates = oos[:: max(1, len(oos) // n_dates)][:n_dates]
    rng = np.random.default_rng(seed)
    vol_col = FEATURE_ORDER.index("vol_state")

    old_rows, new_rows, act_rows, volreg = [], [], [], []
    mkt_rows, end_new, end_old, end_act = [], [], [], []
    print(f"[eval] {period} H={H}：{len(pick_dates)} 个时点 × {n_stocks} 只股票")
    for dt in pick_dates:
        sel = np.where(dates == dt)[0]
        if sel.size < 100:
            continue
        rows = rng.choice(sel, size=min(n_stocks, sel.size), replace=False)
        for ridx in rows:
            i = int(didx[ridx]); j = int(jidx[ridx])
            if i + H >= d.T:
                continue
            code = d.codes[j]
            p0 = float(np.exp(d.Lg[i, j]))
            # 实际路径
            act = p0 * np.exp(d.Lg[i:i + H + 1, j] - d.Lg[i, j])
            # 旧：逐节点中位数 + 线性连接（**只用 as_of 当时可用的模型**）
            reg_c, _basis = _models_for(sim_b, i)
            if not reg_c:
                continue
            xs, ys = [0], [p0]
            from trend.path_predict import features_row
            from trend.path_sim import sim_predict
            xr = features_row(td, i, code).reshape(1, -1)
            for k in nodes:
                m = reg_c.get(int(k))
                if m is None:
                    continue
                xs.append(k)
                ys.append(p0 * float(np.exp(sim_predict(m, xr)[0])))
            grid = np.arange(0, H + 1)
            old = np.interp(grid, xs, ys)
            # 新：代表性情景
            sim = simulate(td, code, as_of_index=i, H=H)
            if not sim:
                continue
            newp = np.array([q["price"] for q in sim["medoid"]], dtype=float)
            s_old, s_new, s_act = _stats(old), _stats(newp), _stats(act)
            if not (s_old and s_new and s_act):
                continue
            old_rows.append(s_old); new_rows.append(s_new); act_rows.append(s_act)
            # 口径对照用：这段窗口里**市场本身**涨了多少（紫线是超额口径，绝对涨跌要另算）
            try:
                ml = td.p2.mkt_lg
                mk = float(ml[i + H] - ml[i]) if np.isfinite(ml[i + H]) and np.isfinite(ml[i]) else np.nan
            except Exception:
                mk = np.nan
            mkt_rows.append(mk)
            end_new.append(s_new["end"] - s_act["end"])       # 超额口径下的终点误差（%）
            end_old.append(s_old["end"] - s_act["end"])
            end_act.append(s_act["end"])
            v = float(X[ridx, vol_col]) if np.isfinite(X[ridx, vol_col]) else np.nan
            volreg.append(v)
    if not old_rows:
        print("没有可用样本")
        return None
    volreg = np.array(volreg)
    res = dict(period=period, H=H, n=int(len(old_rows)),
               old=_agg(old_rows), new=_agg(new_rows), actual=_agg(act_rows))
    # 按波动状态分档
    if np.isfinite(volreg).sum() > 20:
        q1, q2 = np.nanpercentile(volreg, [33, 66])
        for name, m in (("低波动", volreg <= q1), ("中波动", (volreg > q1) & (volreg <= q2)),
                        ("高波动", volreg > q2)):
            res.setdefault("by_regime", {})[name] = dict(
                old=_agg([r for r, k in zip(old_rows, m) if k]),
                new=_agg([r for r, k in zip(new_rows, m) if k]),
                actual=_agg([r for r, k in zip(act_rows, m) if k]))
    # 与真实的偏差（形态距离，越小越像）
    def dist(key):
        a = np.array([r[key] for r in old_rows]); b2 = np.array([r[key] for r in new_rows])
        c = np.array([r[key] for r in act_rows])
        return dict(old=round(float(np.mean(np.abs(a - c))), 3),
                    new=round(float(np.mean(np.abs(b2 - c))), 3))
    res["shape_distance"] = {k: dist(k) for k in ("vol", "mdd", "ac1", "acr")}
    res["end_mae"] = dict(old=round(float(np.mean([abs(r["end"] - a["end"]) for r, a in zip(old_rows, act_rows)])), 2),
                          new=round(float(np.mean([abs(r["end"] - a["end"]) for r, a in zip(new_rows, act_rows)])), 2))

    # ---- 口径对照：紫线是**超额**，绝对涨跌还要加上市场那一段 ----
    # 这里把两种口径的终点误差分开报，避免"紫线看起来错了 5%"这种误读：
    #   超额口径误差 = |模型超额 − 实际超额|        ← 模型真正学的东西
    #   绝对口径误差 = |模型超额 − 实际绝对收益|     ← 页面把紫线当价格线看时看到的差
    mk = np.array(mkt_rows, dtype=float)
    en = np.array(end_new, dtype=float)      # 已经是百分点（_stats 里 ×100）
    eo = np.array(end_old, dtype=float)
    mk_pct = np.expm1(mk) * 100.0            # 市场累计对数收益 → 百分点
    mfin = np.isfinite(mk_pct)
    res["basis"] = dict(
        note=("紫线 = 模型预测的**超额**收益（等价于假设大盘不涨不跌）。"
              "超额口径误差才是模型的误差；绝对口径误差里混着市场本身那段涨跌。"),
        n=int(np.isfinite(en).sum()),
        mkt_mean_pct=round(float(np.nanmean(mk_pct)), 2) if mfin.any() else None,
        mkt_abs_mean_pct=round(float(np.nanmean(np.abs(mk_pct))), 2) if mfin.any() else None,
        # 超额口径：预测超额 vs 实际超额
        excess_mae_new=round(float(np.nanmean(np.abs(en[mfin] - mk_pct[mfin]))), 2) if mfin.any() else None,
        excess_mae_old=round(float(np.nanmean(np.abs(eo[mfin] - mk_pct[mfin]))), 2) if mfin.any() else None,
        # 绝对口径：预测超额（当价格用） vs 实际绝对收益
        abs_mae_new=round(float(np.nanmean(np.abs(en))), 2),
        abs_mae_old=round(float(np.nanmean(np.abs(eo))), 2),
    )
    print("\n=== 口径对照（终点，%） ===")
    b = res["basis"]
    print(f"  市场这段平均 {b['mkt_mean_pct']}%（绝对幅度均值 {b['mkt_abs_mean_pct']}%）")
    print(f"  超额口径误差  新 medoid {b['excess_mae_new']}%   旧中位+插值 {b['excess_mae_old']}%"
          f"   ← 模型真正学的东西")
    print(f"  绝对口径误差  新 medoid {b['abs_mae_new']}%   旧中位+插值 {b['abs_mae_old']}%"
          f"   ← 把紫线当价格线看时的差")
    print("  注：绝对口径 = 超额误差 + 市场那段；紫线本身不含市场腿（未通过验收）")
    print("\n=== 形态（mean） ===")
    print(f"  {'指标':<6}{'旧中位+插值':>14}{'新medoid':>12}{'真实走势':>12}")
    for k in ("end", "vol", "mdd", "ac1", "acr"):
        print(f"  {k:<6}{res['old'][k]['mean']:>14.3f}{res['new'][k]['mean']:>12.3f}{res['actual'][k]['mean']:>12.3f}")
    print("\n=== 与真实的平均绝对偏差（越小越像） ===")
    for k, v in res["shape_distance"].items():
        print(f"  {k}: 旧 {v['old']:.3f} → 新 {v['new']:.3f}")
    print(f"\n终点 MAE：旧 {res['end_mae']['old']:.2f}pt / 新 {res['end_mae']['new']:.2f}pt（准确性，不作提升宣称）")
    # 零漂移基准：预测"不涨不跌"时，终点误差就是真实涨跌幅的绝对值。
    # 这是任何路径模型必须先赢过的门槛（用户复核 P0：路径误差必须优于零漂移与历史均值）。
    try:
        zero = float(np.mean([abs(a["end"]) for a in act_rows]))
        hist = float(np.mean([abs(np.mean([x["end"] for x in act_rows])) for _ in [0]]))
        res["baselines"] = dict(zero_drift=round(zero, 2), hist_mean=round(hist, 2),
                                model_new=res["end_mae"]["new"], model_old=res["end_mae"]["old"])
        print(f"  零漂移基准 {zero:.2f}pt（预测「不涨不跌」时的终点误差）"
              f"　历史均值基准 {hist:.2f}pt")
        verdict = "优于" if res["end_mae"]["new"] < zero else "不优于"
        print(f"  新 medoid 终点误差 {verdict}零漂移基准"
              f"（{res['end_mae']['new']:.2f} vs {zero:.2f}pt）")
    except Exception as e:
        print(f"  基准对照算不出：{e!r}")
    if save:
        fp = os.path.join(OUT, f"path_sim_eval_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--dates", type=int, default=12)
    ap.add_argument("--stocks", type=int, default=40)
    a = ap.parse_args()
    run(a.period, a.H, a.dates, a.stocks)
