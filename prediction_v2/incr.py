# -*- coding: utf-8 -*-
"""V2.5 P3：相似案例到底有没有「增量信息」——五组对照实验。

用户要求回答的问题不是"相似案例准不准"，而是：
**在已经有「个股自身历史」和「市场 EWMA」这两类基础统计之后，历史相似案例还能再加什么？**

五组输入（越往后信息越多）：

| 组 | 输入 | 说明 |
|---|---|---|
| A | 仅个股自身历史 | 过去 n_win 个不重叠窗口的波动/回撤中位、以及收益分位 |
| B | 市场 EWMA + 基础风险统计 | EWMA 波动；回撤由「EWMA 波动 → 回撤」的映射给出（映射只用训练段拟合） |
| C | A + B | 两组等权平均 |
| D | A + B + 历史相似案例 | 三组等权平均（相似案例来自快照里的 analog 分位） |
| E | A + B + 新信息源 | 基本面/公告事件/行业景气/资金行为——**目前没有数据，不计算**，只留接口说明 |

时间段按时间顺序切三段：训练（前 50%，拟合 B 的回撤映射）／验证（25%，不选参数，只做稳定性观察）／
**测试（后 25%，只用来出一次最终数字）**。

每个目标量（未来波动、起点回撤、峰谷回撤）报：MAE、以及「相对上一组」的改进 +
按时点区块 bootstrap 的 95% 置信区间（同一时点共享大盘，必须以时点为重抽样单位）。

用法：
    python -m prediction_v2.incr
"""
import os
import sys
import glob
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from prediction_v2.schema import read_jsonl  # noqa: E402

PRED_DIR = os.path.join(ROOT, "data", "predictions")
OUT = os.path.join(ROOT, "data", "incr_v2.json")
TARGETS = {"vol": "actual_vol", "mdd1": "actual_mdd1", "mdd2": "actual_mdd"}
GROUPS = ("A", "B", "C", "D")


def _f(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load(path):
    recs = [r for r in read_jsonl(path) if r.actual_return is not None]
    if len(recs) < 150:
        return None
    o = dict(path=os.path.basename(path), n=len(recs))
    o["dates"] = np.array([r.as_of for r in recs])
    o["act"] = {t: np.array([_f(getattr(r, f)) for r in recs]) for t, f in TARGETS.items()}
    # 相似案例（D 组新增的信息）
    o["analog"] = {
        "vol": np.array([_f(r.vol_quantiles.get("p50")) for r in recs]),
        "mdd1": np.array([_f(r.mdd1_quantiles.get("p50")) for r in recs]),
        "mdd2": np.array([_f(r.mdd_quantiles.get("p50")) for r in recs]),
    }
    # 个股自身历史（A 组）
    o["own"] = {
        "vol": np.array([_f(r.base_risk.get("own_vol")) for r in recs]),
        "mdd1": np.array([_f(r.base_risk.get("own_mdd1")) for r in recs]),
        "mdd2": np.array([_f(r.base_risk.get("own_mdd2")) for r in recs]),
    }
    o["ewma"] = np.array([_f(r.base_risk.get("ewma_vol")) for r in recs])
    return o


def split3(dates, frac=(0.5, 0.25, 0.25)):
    ds = sorted(set(dates.tolist()))
    n = len(ds)
    k1 = max(3, int(round(n * frac[0])))
    k2 = max(k1 + 2, int(round(n * (frac[0] + frac[1]))))
    tr, va, te = set(ds[:k1]), set(ds[k1:k2]), set(ds[k2:])
    m = lambda S: np.isin(dates, list(S))
    return m(tr), m(va), m(te), sorted(tr), sorted(va), sorted(te)


def mae(p, a):
    ok = np.isfinite(p) & np.isfinite(a)
    return float(np.mean(np.abs(p[ok] - a[ok]))) if ok.sum() >= 20 else np.nan


def boot_diff(p1, p0, a, dates, n_boot=300, seed=11):
    """两组预测的 MAE 差（p1 相对 p0 的改进，正=更好）的区块 bootstrap 区间。"""
    ok = (np.isfinite(p1) & np.isfinite(p0) & np.isfinite(a)
          & np.isfinite(np.array([1.0])) )
    if ok.sum() < 60:
        return np.nan, np.nan, np.nan
    e1 = np.abs(p1[ok] - a[ok])
    e0 = np.abs(p0[ok] - a[ok])
    dd = np.asarray(dates)[ok]
    uni = np.unique(dd)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        pick = rng.choice(uni, len(uni), replace=True)
        idx = np.concatenate([np.where(dd == u)[0] for u in pick])
        vals.append(float(np.mean(e0[idx]) - np.mean(e1[idx])))
    vals = np.array(vals, dtype=float)
    return (float(np.mean(e0) - np.mean(e1)),
            float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5)))


def run_file(path, verbose=True):
    o = load(path)
    if o is None:
        return None
    fit, val, test, dt_tr, dt_va, dt_te = split3(o["dates"])
    if verbose:
        print(f"\n=== {o['path']}  n={o['n']}  训练 {fit.sum()} / 验证 {val.sum()} / 测试 {test.sum()}"
              f"（时点 {len(dt_tr)}/{len(dt_va)}/{len(dt_te)}）===")
    res = {"n": o["n"], "segments": {"train": dt_tr[-1], "val": dt_va[-1] if dt_va else None,
                                     "test": dt_te}, "targets": {}}

    for t, field in TARGETS.items():
        act = o["act"][t]
        A = o["own"][t].copy()
        if t == "vol":
            B = o["ewma"].copy()
        else:
            # 回撤：用「EWMA 波动 → 回撤」的线性映射，映射只在训练段拟合
            okf = fit & np.isfinite(o["ewma"]) & np.isfinite(act)
            if okf.sum() < 30:
                B = np.full_like(act, np.nan)
            else:
                X = np.column_stack([np.ones(okf.sum()), o["ewma"][okf]])
                coef, *_ = np.linalg.lstsq(X, act[okf], rcond=None)
                B = coef[0] + coef[1] * o["ewma"]
        C = np.where(np.isfinite(A) & np.isfinite(B), (A + B) / 2.0,
                     np.where(np.isfinite(A), A, B))
        An = o["analog"][t]
        D = np.where(np.isfinite(C) & np.isfinite(An), (A + B + An) / 3.0, C)

        preds = {"A": A, "B": B, "C": C, "D": D}
        rows = {}
        prev = None
        if verbose:
            print(f"\n[{t}]  测试段 MAE（越低越好）")
            print(f"{'组':<4}{'MAE测试':>9}{'MAE全段':>9}{'相对上一组':>11}{'95% CI':>22}{'分年份更好的占比':>16}")
        for g in GROUPS:
            p = preds[g]
            m_te = mae(p[test], act[test])
            m_all = mae(p, act)
            d, lo, hi = (np.nan, np.nan, np.nan)
            if prev is not None:
                d, lo, hi = boot_diff(p, preds[prev], act, o["dates"])
            # 分年份：测试段内按年看两组谁更好
            better = np.nan
            if prev is not None:
                yrs = np.array([x[:4] for x in o["dates"]])
                flags = []
                for y in sorted(set(yrs[test])):
                    s = test & (yrs == y)
                    if s.sum() < 30:
                        continue
                    flags.append(mae(p[s], act[s]) < mae(preds[prev][s], act[s]))
                better = float(np.mean(flags)) if flags else np.nan
            rows[g] = dict(mae_test=m_te, mae_all=m_all, gain_vs_prev=d,
                           gain_lo=lo, gain_hi=hi, years_better=better)
            if verbose:
                ci = (f"[{lo:+.2f}, {hi:+.2f}]" if np.isfinite(lo) else "—")
                print(f"{g:<4}{m_te:>9.2f}{m_all:>9.2f}"
                      f"{(('%+.2f' % d) if np.isfinite(d) else '—'):>11}{ci:>22}"
                      f"{((('%.0f%%' % (better * 100)) if np.isfinite(better) else '—')):>16}")
            prev = g
        res["targets"][t] = rows
    if verbose:
        print("\nE 组（新增基本面/公告事件/行业景气/资金行为）目前没有数据，未计算。")
    return res


def main():
    files = sorted(glob.glob(os.path.join(PRED_DIR, "pred_*.jsonl")))
    if not files:
        print("没有快照，先跑 python -m prediction_v2.validate")
        return
    out = {}
    for fp in files:
        r = run_file(fp)
        if r:
            out[os.path.basename(fp)] = r
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n增量信息实验结果已写入 {OUT}")


if __name__ == "__main__":
    main()
