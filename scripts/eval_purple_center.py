# -*- coding: utf-8 -*-
"""紫线中心该用哪条路径：medoid / 模型骨架 / **校准后的条件超额**（用户："我只要紫线"）。

三种候选（都在价格空间比，H 期）：

| 候选 | 定义 |
|---|---|
| `medoid` | 现在页面画的：从残差池抽 500 条取代表性情景（含随机残差） |
| `skel` | 模型逐期骨架 `trend_path`（无随机残差） |
| **`cal`** | **校准后的条件超额**：V3.23 的分位映射给出 H 期期望超额 μ̃，按 `p0·exp(μ̃·k/H)` 线性展开 |

判据：逐期 MAE 与终点 MAE，对照**零漂移**（`p0` 全程不动）。谁赢谁当主紫线。

映射只用标定段估计（因果），测试段不参与。

用法：
    python scripts/eval_purple_center.py --period w --H 26 --n 40
"""
import os
import sys
import argparse
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402
from trend.dir_research import build_labels, rank_transform  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from prediction_v2.experiments.score_to_return import _decile_of, _fit_map  # noqa: E402


def main(period="w", H=26, n_sample=40, k_shrink=500.0, folds=3, stride=4, seed=0):
    from trend.validate import fit_predict
    from trend.path_sim import simulate, _load_cache, cache_ok

    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    X, didx, jidx = P["X"], P["didx"], P["jidx"]
    Xr = rank_transform(X, didx)
    labs = build_labels(td, didx, jidx, H)
    y_cls, ret = labs["L_q2"], labs["_R_ex"]
    valid = np.isfinite(ret) & (y_cls >= 0)
    b = _load_cache(td, H)
    print(f"[紫线中心] {period} H={H}　缓存 ok={cache_ok(b, td, H)[0]}", flush=True)

    fd = _folds(td, H, folds=folds, stride=stride, min_hist=max(80, 2 * H))[-1]
    tr = (didx + H <= fd["cal_start"]) & valid
    cal = (didx >= fd["cal_start"]) & (didx < fd["start"]) & valid
    te = (didx >= fd["start"]) & (didx < fd["end"]) & valid
    _, p_cal = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[cal], seed=seed)
    _, p_te = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[te], seed=seed)
    s_cal = p_cal[:, 1] if p_cal.shape[1] > 1 else p_cal[:, 0]
    s_te = p_te[:, 1] if p_te.shape[1] > 1 else p_te[:, 0]
    dec_cal = _decile_of(s_cal, didx[cal])
    dec_te = _decile_of(s_te, didx[te])
    mu, shrunk, cnt = _fit_map(dec_cal, ret[cal], k=k_shrink)
    print("  标定段各档期望超额（%，向 0 收缩后）：", flush=True)
    print("   " + "  ".join(f"{g}:{shrunk[g]*100:+.2f}" for g in range(10)), flush=True)

    # 面板绝对行号 → 测试子集内位置（s_te / dec_te 都是子集数组，别拿绝对行号去索引）
    pos_in_te = -np.ones(len(didx), dtype=np.int64)
    pos_in_te[np.flatnonzero(te)] = np.arange(int(te.sum()))
    # 抽样测试行（每只股票最多取几个时点，避免单股主导）
    idx_te = np.flatnonzero(te)
    rng = np.random.default_rng(0)
    pick = rng.choice(idx_te, size=min(len(idx_te), n_sample * 40), replace=False)
    by_stock = {}
    for ii in pick:
        by_stock.setdefault(int(jidx[ii]), []).append(int(ii))
    chosen = []
    for jv, lst in by_stock.items():
        lst.sort()
        for ii in lst[:max(1, n_sample // max(1, len(by_stock)))]:
            chosen.append(ii)
        if len(chosen) >= n_sample:
            break
    chosen = chosen[:n_sample]
    print(f"  抽样 {len(chosen)} 个测试行（{len(by_stock)} 只股票）", flush=True)

    acc = {k: [] for k in ("medoid", "skel", "cal", "zero")}
    accend = {k: [] for k in ("medoid", "skel", "cal", "zero")}
    for ii in chosen:
        i, j = int(didx[ii]), int(jidx[ii])
        code = d.codes[j]
        p0 = float(np.exp(d.Lg[i, j]))
        act = np.array([float(np.exp(d.Lg[i + t, j])) for t in range(1, H + 1)])
        if not np.isfinite(act).all():
            continue
        s = simulate(td, code, as_of_index=i, H=H)
        if not s:
            continue
        md = np.array([q["price"] for q in s["medoid"]], dtype=float)[1:]
        sk = np.array([q["price"] for q in s["trend_path"]], dtype=float)[1:]
        m = min(len(md), len(sk), H)
        md, sk, act2 = md[:m], sk[:m], act[:m]
        # 校准路径：取该行所在档的 μ̃，线性展开到 H
        pos = int(pos_in_te[ii])
        dte = int(dec_te[pos]) if pos >= 0 else -1
        mu_row = shrunk.get(dte, 0.0) if dte >= 0 else 0.0
        cal = np.array([p0 * np.exp(mu_row * (k + 1) / m) for k in range(m)])
        zero = np.full(m, p0)
        for k, arr in (("medoid", md), ("skel", sk), ("cal", cal), ("zero", zero)):
            acc[k].append(float(np.mean(np.abs(arr - act2))))
            accend[k].append(float(abs(arr[-1] - act2[-1])))

    n = len(acc["zero"])
    if n == 0:
        print("没有可用样本")
        return
    print(f"\n{'='*16} 紫线中心候选对比（{period} H={H}，n={n}） {'='*16}")
    print(f"  {'候选':<10}{'逐期 MAE':>12}{'终点 MAE':>12}{'相对零漂移':>14}")
    z = np.mean(acc["zero"])
    ze = np.mean(accend["zero"])
    for k in ("medoid", "skel", "cal", "zero"):
        a, e = np.mean(acc[k]), np.mean(accend[k])
        print(f"  {k:<10}{a:>11.2f}pt{e:>11.2f}pt{a - z:>+13.2f}pt")
    best = min(("medoid", "skel", "cal"), key=lambda x: np.mean(acc[x]))
    print(f"\n  逐期 MAE 最优：**{best}**（{np.mean(acc[best]):.2f}pt，零漂移 {z:.2f}pt）")
    if np.mean(acc[best]) >= z:
        print("  ⚠️ 连零漂移都打不过 —— 说明该档位下模型中心没有预测力，紫线应**收缩到 flat**")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--n", type=int, default=40)
    a = ap.parse_args()
    main(a.period, a.H, a.n)
