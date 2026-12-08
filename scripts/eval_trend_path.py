# -*- coding: utf-8 -*-
"""紫线（代表性情景路径）的样本外验收：逐期误差 / 终点误差 / 方向命中 / vs 零漂移。

为什么需要这个脚本：2026-12 之前紫线的验收数字是在**残差池泄漏**的情况下算出来的
（`path_sim.simulate` 不按 as_of 隔离残差，历史预测能用上未来样本）。
口径修好之后，原来那些数字（方向命中 52.5%、继承误差 −9.7%）必须重算。

验收设计：
  · 时点只取**样本外折**内的日期（walk-forward 的折模型没见过这些日期的标签）；
  · 股票随机抽 M 只，`--seed` 固定，可复现；
  · 指标统一走 `trend/path_eval.py`，逐期算，并与零漂移基准对照；
  · 结论只承认"和零漂移比有没有 skill"，不宣称方向能力。

用法：
    python scripts/eval_trend_path.py --period w --H 26 --dates 12 --stocks 20
    python scripts/eval_trend_path.py --period d --H 60 --dates 10 --stocks 15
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

for _f in (sys.stdout, sys.stderr):
    try:
        _f.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

OUT = os.path.join(ROOT, "data", "trend")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--dates", type=int, default=12)
    ap.add_argument("--stocks", type=int, default=20)
    ap.add_argument("--seed", type=int, default=7)
    a = ap.parse_args()

    from trend.data import TrendData
    from trend.path_sim import simulate, _load_cache, cache_ok
    from trend.path_eval import compare, aggregate

    t0 = time.time()
    td = TrendData(a.period)
    d = td.d
    b = _load_cache(td, a.H)
    ok, why = cache_ok(b, td, a.H)
    if not ok:
        print(f"path_sim 缓存不可用（{why}），先跑 scripts/rebuild_trend_cache.py")
        return 1
    blocks = b["blocks"]
    oos_lo = int(blocks[0]["start"])
    oos_hi = int(d.T - 1 - a.H)
    if oos_hi <= oos_lo + 5:
        print("样本外区间太窄")
        return 1
    rng = np.random.default_rng(a.seed)
    pool = [c for c in d.codes if np.isfinite(d.Lg[oos_hi, int(d.idx[c])])]
    codes = list(rng.choice(pool, size=min(a.stocks, len(pool)), replace=False))
    # 时点在样本外折内均匀取，且留出 H 期的成熟空间
    grid = np.arange(oos_lo + 2, oos_hi - 1)
    picks = grid[:: max(1, grid.size // a.dates)][:a.dates]
    print(f"[eval] {a.period} H={a.H}：{len(picks)} 个时点 × {len(codes)} 只股票"
          f"（时点 {d.dates[int(picks[0])]} ~ {d.dates[int(picks[-1])]}）", flush=True)

    rows, used_models = [], {}
    for i in picks:
        for c in codes:
            sim = simulate(td, c, as_of_index=int(i), H=a.H)
            if not sim:
                continue
            used_models[sim.get("model_used", "?")] = used_models.get(sim.get("model_used", "?"), 0) + 1
            pred = np.array([q["price"] for q in sim["medoid"]], dtype=float)
            j = int(d.idx[c])
            n = pred.size
            t_idx = int(i) + np.arange(n)
            if t_idx[-1] >= d.T:
                continue
            act = np.exp(d.Lg[t_idx, j].astype(np.float64))
            if not np.isfinite(act).all():
                continue
            r = compare(pred, act, p0=float(pred[0]))
            if r.get("ok"):
                r.update(code=c, as_of=str(d.dates[int(i)]))
                rows.append(r)

    if not rows:
        print("没有可用样本")
        return 1
    agg = aggregate(rows)
    res = dict(period=a.period, H=a.H, n_pairs=len(rows),
               n_dates=len(picks), n_stocks=len(codes), seed=a.seed,
               span=[str(d.dates[int(picks[0])]), str(d.dates[int(picks[-1])])],
               models=used_models,
               all=agg,
               note=("walk-forward 因果口径：每个时点用当时可用的折模型，残差只用已成熟的样本。"
                     "mae_skill > 0 才表示比“假设不涨不跌”更准；方向命中 50% = 抛硬币。"),
               generated_at=time.strftime("%Y-%m-%d %H:%M"))
    # 分档位看
    by_h = {}
    for r in rows:
        by_h.setdefault(r["code"][:2], []).append(r)
    print("\n=== 汇总（全部时点）===")
    print(f"  样本对 {agg['n']}　逐期 MAE 中位 {agg.get('mae_pt_med')}pt"
          f"（零漂移 {agg.get('zd_mae_pt_med')}pt，skill {agg.get('mae_skill_med')}）")
    print(f"  终点误差中位 {agg.get('end_err_pct_med')}%（零漂移 {agg.get('zd_end_err_pct_med')}%，"
          f"skill {agg.get('end_skill_med')}）")
    print(f"  方向命中 {agg['dir_hit']}%")
    print(f"  用到的模型：{used_models}")
    fp = os.path.join(OUT, f"path_eval_{a.period}_H{a.H}.json")
    with open(fp, "w", encoding="utf-8") as fh:
        json.dump(dict(res, sample=rows[:80]), fh, ensure_ascii=False, indent=1, default=float)
    print(f"已写入 {fp}　用时 {time.time()-t0:.0f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
