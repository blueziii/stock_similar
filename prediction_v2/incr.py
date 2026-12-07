# -*- coding: utf-8 -*-
"""V2.5.1 P3：相似案例的增量信息（修正版：统一样本 + 时间块 bootstrap + Purge）。

上一版两个问题，这里修掉：

1. **样本集合不一致**：C 允许 A 或 B 单独有效时退化，D 却要求三者齐全，
   于是 C→D 的变化可能只是"换了样本"。现在统一要求 A、B、相似案例三者都有效，
   A/B/C/D 全部在同一批样本上比较，并单独报被排除的样本数。
2. **bootstrap 单位不对**：按日期聚类重抽样只保留了"同一时点股票之间"的相关性，
   没有保留"相邻时点之间"的相关性（13/26 周的预测窗口大面积重叠）。
   现在用**连续时间块**（移动块 bootstrap，块长 L = 1/2/3 个相邻时点）并给出不同块长下的置信区间。

另外补上 Purge：三段（训练/验证/测试）按 `as_of_index` 切，且要求
训练段标签在验证段开始前成熟、验证段标签在测试段开始前成熟。

五组输入：
    A 个股自身历史 | B 市场 EWMA（回撤用训练段拟合的 vol→mdd 映射）
    C = A+B | D = A+B+相似案例 | E = +基本面/公告/行业景气/资金（暂无数据）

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
BLOCK_LENGTHS = (1, 2, 3)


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
    o = dict(path=os.path.basename(path), n=len(recs), W=int(recs[0].horizon))
    o["dates"] = np.array([r.as_of for r in recs])
    o["idx"] = np.array([int(r.as_of_index) for r in recs])
    o["act"] = {t: np.array([_f(getattr(r, f)) for r in recs]) for t, f in TARGETS.items()}
    o["analog"] = {
        "vol": np.array([_f(r.vol_quantiles.get("p50")) for r in recs]),
        "mdd1": np.array([_f(r.mdd1_quantiles.get("p50")) for r in recs]),
        "mdd2": np.array([_f(r.mdd_quantiles.get("p50")) for r in recs]),
    }
    o["own"] = {
        "vol": np.array([_f(r.base_risk.get("own_vol")) for r in recs]),
        "mdd1": np.array([_f(r.base_risk.get("own_mdd1")) for r in recs]),
        "mdd2": np.array([_f(r.base_risk.get("own_mdd2")) for r in recs]),
    }
    o["ewma"] = np.array([_f(r.base_risk.get("ewma_vol")) for r in recs])
    return o


def split3_purged(d, frac=(0.5, 0.25, 0.25)):
    idx, W = d["idx"], d["W"]
    s = np.sort(idx)
    cut1 = int(s[max(1, int(round(len(s) * frac[0]))) - 1])
    cut2 = int(s[max(2, int(round(len(s) * (frac[0] + frac[1])))) - 1])
    tr = idx + W <= cut1
    va = (idx >= cut1) & (idx + W <= cut2)
    te = idx >= cut2
    return tr, va, te, cut1, cut2


def mae(p, a):
    ok = np.isfinite(p) & np.isfinite(a)
    return float(np.mean(np.abs(p[ok] - a[ok]))) if ok.sum() >= 20 else np.nan


def block_boot(e1, e0, idx, L=2, n_boot=300, seed=11):
    """移动块 bootstrap（块长 L 个相邻时点，循环取样）估计 MAE 差（e0−e1，正=更好）。"""
    uniq = sorted(set(idx.tolist()))
    nb = len(uniq)
    if nb < 4:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        picks = []
        while len(picks) < nb:
            st = int(rng.integers(0, nb))
            picks += [uniq[(st + k) % nb] for k in range(L)]
        sel = np.isin(idx, picks[:nb])
        if sel.sum() < 30:
            continue
        vals.append(float(np.mean(e0[sel]) - np.mean(e1[sel])))
    if not vals:
        return np.nan, np.nan, np.nan
    v = np.array(vals)
    return float(np.mean(e0) - np.mean(e1)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def run_file(path, verbose=True):
    d = load(path)
    if d is None:
        return None
    W = d["W"]
    fit, val, test, cut1, cut2 = split3_purged(d)
    res = {"n": d["n"], "W": W, "cut1": cut1, "cut2": cut2,
           "n_fit": int(fit.sum()), "n_val": int(val.sum()), "n_test": int(test.sum()),
           "targets": {}}
    if verbose:
        print(f"\n=== {d['path']}  n={d['n']}　训练 {fit.sum()} / 验证 {val.sum()} / 测试 {test.sum()}"
              f"（Purge：训练标签成熟于 {cut1} 之前）===")

    for t in TARGETS:
        act = d["act"][t]
        A0 = d["own"][t]
        if t == "vol":
            B0 = d["ewma"].copy()
        else:
            okf = fit & np.isfinite(d["ewma"]) & np.isfinite(act)
            if okf.sum() < 30:
                B0 = np.full_like(act, np.nan)
            else:
                X = np.column_stack([np.ones(okf.sum()), d["ewma"][okf]])
                coef, *_ = np.linalg.lstsq(X, act[okf], rcond=None)
                B0 = coef[0] + coef[1] * d["ewma"]
        An = d["analog"][t]

        # ---- 统一有效样本：A / B / 相似案例 三者都有效 ----
        common = (np.isfinite(A0) & np.isfinite(B0) & np.isfinite(An) & np.isfinite(act))
        dropped = int((np.isfinite(act) & ~common).sum())
        A, B, An2, a = A0[common], B0[common], An[common], act[common]
        idx = d["idx"][common]
        fit_c = fit[common]
        test_c = test[common]
        C = (A + B) / 2.0
        D = (A + B + An2) / 3.0
        preds = {"A": A, "B": B, "C": C, "D": D}

        if verbose:
            print(f"\n[{t}] 统一样本 {int(common.sum())} 条（因缺失排除 {dropped} 条）")
            print(f"{'组':<4}{'MAE测试':>9}{'MAE全段':>9}{'相对上一组':>11}"
                  f"{'块长1':>20}{'块长2':>20}{'块长3':>20}")
        rows, prev = {}, None
        for g in GROUPS:
            p = preds[g]
            row = {"mae_test": mae(p[test_c], a[test_c]), "mae_all": mae(p, a)}
            if prev is not None:
                e1 = np.abs(p - a)
                e0 = np.abs(preds[prev] - a)
                for L in BLOCK_LENGTHS:
                    dlt, lo, hi = block_boot(e1, e0, idx, L=L)
                    row["gain_L%d" % L] = dlt
                    row["ci_L%d" % L] = [lo, hi]
            rows[g] = row
            if verbose:
                if prev is None:
                    print(f"{g:<4}{row['mae_test']:>9.2f}{row['mae_all']:>9.2f}{'—':>11}"
                          f"{'—':>20}{'—':>20}{'—':>20}")
                else:
                    cells = ""
                    for L in BLOCK_LENGTHS:
                        lo, hi = row["ci_L%d" % L]
                        cells += f"{row['gain_L%d' % L]:+.2f}[{lo:+.2f},{hi:+.2f}]".rjust(20)
                    print(f"{g:<4}{row['mae_test']:>9.2f}{row['mae_all']:>9.2f}"
                          f"{row['gain_L1']:>+11.2f}{cells}")
            prev = g
        res["targets"][t] = dict(rows=rows, n_common=int(common.sum()), n_dropped=dropped)
    if verbose:
        print("\nE 组（基本面/公告事件/行业景气/资金行为）目前没有数据，未计算。")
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
