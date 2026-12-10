# -*- coding: utf-8 -*-
"""换手率与交易成本模型：把"多空价差"打到净额（用户复核 P1）。

背景：V3.23 的条件超额收益校准在多空组合上拿到 3.35~12.61pp 的价差（周线 H=5~52），
但那是**毛价差**，没扣换手与成本。A 股 10 档分组每期都要换仓，成本可能吃掉一大半。

本脚本回答三个问题：
  1. **换手率有多高**：相邻两次建仓，多头/空头组合里被替换的股票占比；
  2. **净价差还剩多少**：按不同单边成本（0.05% / 0.10% / 0.20% / 0.30%）扣完；
  3. **盈亏平衡成本**是多少：多空价差刚好被成本吃光时的单边费率。

成本口径（写死，避免事后调参）：

    每次建仓的交易名义额 = 2 × f × 组合权重（f = 被替换的股票占比：卖出 f、买入 f）
    多空两腿合起来 → cost = c × 2 × (f_多头 + f_空头)          c = 单边费率
    净价差 = 毛价差 − cost

只做多头（A 股融券难）时：cost = c × 2 × f_多头。

另外单独给出 **融券成本**：按年化 8% 计，H 周占用 → 每期 8% × H/52，只从多空净价差里扣。

用法：
    python -m prediction_v2.experiments.cost_model --period w --H 26 --folds 3 --stride 4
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
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from prediction_v2.experiments.score_to_return import _decile_of, _fit_map, _apply_map  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend", "cost_model")
COSTS = (0.0005, 0.0010, 0.0020, 0.0030)      # 单边费率：0.05% / 0.10% / 0.20% / 0.30%
BORROW_ANNUAL = 0.08                          # 融券年化成本


def _turnover(prev, cur):
    """两组股票代码集合之间的替换占比（0=完全不变，1=全换）。"""
    if prev is None:
        return 1.0                            # 首次建仓：从空仓到满仓，算 100% 换手
    if not prev and not cur:
        return 0.0
    a, b = set(prev), set(cur)
    if not b:
        return 0.0
    return len(b - a) / max(1, len(b))


def run(period="w", H=26, folds=3, stride=4, seed=0, k_shrink=500.0, save=True):
    t0 = time.time()
    td = TrendData(period)
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    X, didx, jidx = P["X"], P["didx"], P["jidx"]
    Xr = rank_transform(X, didx)
    labs = build_labels(td, didx, jidx, H)
    y_cls, ret = labs["L_q2"], labs["_R_ex"]
    valid = np.isfinite(ret) & (y_cls >= 0)
    codes = np.array(td.d.codes)
    print(f"[成本模型] {period} H={H} 折={folds} stride={stride}　"
          f"单边费率 {[f'{c*100:.2f}%' for c in COSTS]}　融券年化 {BORROW_ANNUAL*100:.0f}%",
          flush=True)

    from trend.validate import fit_predict
    rows = []
    for fd in _folds(td, H, folds=folds, stride=stride, min_hist=max(80, 2 * H)):
        tr = (didx + H <= fd["cal_start"]) & valid
        cal = (didx >= fd["cal_start"]) & (didx < fd["start"]) & valid
        te = (didx >= fd["start"]) & (didx < fd["end"]) & valid
        if tr.sum() < 12000 or cal.sum() < 3000 or te.sum() < 2000:
            print(f"  折{fd['idx']} 样本不足，跳过", flush=True)
            continue
        _, p_cal = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[cal], seed=seed)
        _, p_te = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[te], seed=seed)
        s_cal = p_cal[:, 1] if p_cal.shape[1] > 1 else p_cal[:, 0]
        s_te = p_te[:, 1] if p_te.shape[1] > 1 else p_te[:, 0]
        dec_cal = _decile_of(s_cal, didx[cal])
        dec_te = _decile_of(s_te, didx[te])
        _, shrunk, _ = _fit_map(dec_cal, ret[cal], k=k_shrink)
        exp_te = _apply_map(dec_te, shrunk)          # 条件期望超额（校准后的中心）

        # 逐期建仓：每个测试观测日一组多头（最强档）/空头（最弱档）
        gross, gross_long, to_l, to_s, n_legs = [], [], [], [], 0
        prev_l = prev_s = None
        for dt in np.unique(didx[te]):
            m = (didx[te] == dt) & (dec_te >= 0) & np.isfinite(ret[te])
            if m.sum() < 200:
                continue
            idxs = np.flatnonzero(m)
            decs = dec_te[m]
            top = idxs[decs == decs.max()]
            bot = idxs[decs == decs.min()]
            if len(top) < 50 or len(bot) < 50:
                continue
            r = ret[te]
            g_all = float(np.mean(r[top])) - float(np.mean(r[bot]))
            g_long = float(np.mean(r[top]))
            # 换手：与上一次建仓的**股票集合**比
            cur_l = list(codes[jidx[te][top]])
            cur_s = list(codes[jidx[te][bot]])
            to_l.append(_turnover(prev_l, cur_l))
            to_s.append(_turnover(prev_s, cur_s))
            prev_l, prev_s = cur_l, cur_s
            gross.append(g_all)
            gross_long.append(g_long)
            n_legs += 1
        if not gross:
            continue
        gross_m = float(np.mean(gross)) * 100
        glong_m = float(np.mean(gross_long)) * 100
        f_l, f_s = float(np.mean(to_l)), float(np.mean(to_s))
        borrow = BORROW_ANNUAL * (H / 52.0) * 100          # 每期融券成本（百分点）
        net = {}
        for c in COSTS:
            cost_ls = c * 2 * (f_l + f_s) * 100            # 百分点
            net[f"{c*100:.2f}%"] = round(gross_m - cost_ls - borrow, 2)
        net_long = {f"{c*100:.2f}%": round(glong_m - c * 2 * f_l * 100, 2) for c in COSTS}
        be = (gross_m - borrow) / (2 * (f_l + f_s) * 100) if (f_l + f_s) > 0 else None
        rows.append(dict(fold=fd["idx"], n_form=int(n_legs),
                         gross=round(gross_m, 2), gross_long=round(glong_m, 2),
                         to_long=round(f_l, 3), to_short=round(f_s, 3),
                         borrow=round(borrow, 2), net=net, net_long=net_long,
                         breakeven_cost_pct=None if be is None else round(be * 100, 7)))
        print(f"  折{fd['idx']}  毛价差 {gross_m:>6.2f}pp（多头 {glong_m:>6.2f}pp）"
              f"　换手 多 {f_l*100:>5.1f}% / 空 {f_s*100:>5.1f}%"
              f"　融券 {borrow:.2f}pp", flush=True)
        for c in COSTS:
            tag = f"{c*100:.2f}%"
            print(f"        单边 {tag} → 多空净 {net[tag]:>6.2f}pp　只多净 {net_long[tag]:>6.2f}pp",
                  flush=True)
        if be is not None:
            print(f"        盈亏平衡单边费率 ≈ {be*100:.2f}%", flush=True)

    if not rows:
        print("没有可用结果")
        return None

    def g(k):
        vals = [r.get(k) for r in rows if r.get(k) is not None]
        return round(float(np.mean(vals)), 3) if vals else None

    print(f"\n{'='*18} 汇总（{period} H={H}，{len(rows)} 折） {'='*18}")
    gs = g("gross")
    print(f"  毛价差 {gs}pp　多头毛超额 {g('gross_long')}pp"
          f"　换手 多 {g('to_long')*100:.1f}% / 空 {g('to_short')*100:.1f}%"
          f"　融券成本 {g('borrow')}pp")
    print(f"  {'单边费率':<10}{'多空净价差':>12}{'只多净超额':>12}")
    for c in COSTS:
        tag = f"{c*100:.2f}%"
        mm = [r["net"][tag] for r in rows]
        ll = [r["net_long"][tag] for r in rows]
        print(f"  {tag:<10}{np.mean(mm):>11.2f}pp{np.mean(ll):>11.2f}pp")
    bes = [r["breakeven_cost_pct"] for r in rows if r["breakeven_cost_pct"] is not None]
    if bes:
        print(f"  盈亏平衡单边费率：{np.mean(bes):.2f}%（低于它才有净收益）")
    pos = sum(1 for c in COSTS if np.mean([r["net"][f"{c*100:.2f}%"] for r in rows]) > 0)
    print(f"  {len(COSTS)} 个成本档里有 {pos} 档净价差为正")

    res = dict(period=period, H=H, folds=folds, stride=stride,
               costs=[c for c in COSTS], borrow_annual=BORROW_ANNUAL,
               rows=rows, produced_at=time.strftime("%Y-%m-%d %H:%M"))
    if save:
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, f"cost_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"\n已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--stride", type=int, default=4)
    a = ap.parse_args()
    run(a.period, a.H, a.folds, a.stride)
