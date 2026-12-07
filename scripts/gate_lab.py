# -*- coding: utf-8 -*-
"""价格形态门槛该设多少：0.60（现在）/ 0.70 / 0.75 / 0.80 / 0.85。

门槛越高，能进来的片段越少、越"像"，但也可能样本不足导致统计不稳。
只算一次候选池，再按不同门槛做子集筛选，所以加门槛几乎不要钱。

用法：python scripts/gate_lab.py [模板数]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "web"))
import lab
from lab import parts_for, composite, spearman  # noqa
from engine import Engine, PRESETS, MAIN_H, TOP_N

W_LIST = (26,)
GATES = (0.60, 0.70, 0.75, 0.80, 0.85)


def run(N=120, period="w", L=52, seed=1234):
    lab.W_LIST = W_LIST
    E = Engine(period)
    d = E.get(period)
    w = PRESETS["heavy"]
    W = MAIN_H[period]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    out = {g: [] for g in GATES}
    out_n = {g: [] for g in GATES}
    done, t0 = 0, time.time()
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < L + 160:
            continue
        lo, hi = int(ok[0]) + L, int(ok[-1]) - 160
        if hi <= lo:
            continue
        i1 = int(rng.integers(lo, hi))
        got = parts_for(d, j0, i1 - L + 1, i1, L, w)   # 内部按 0.60 取候选
        if got is None:
            continue
        parts, si, ci = got
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        if not np.isfinite(act):
            continue
        pc = parts["price"]
        for g in GATES:
            keep = pc >= g
            if keep.sum() < 5:
                continue
            p2 = {k: v[keep] for k, v in parts.items()}
            sc = composite(p2, w, int(keep.sum()))
            okf = (si[keep] + W) < d.T
            if okf.sum() < 5:
                continue
            e = si[keep][okf]
            j = ci[keep][okf]
            sc2 = sc[okf]
            fv = np.expm1(d.Lg[e + W, j].astype(np.float64)
                          - d.Lg[e, j].astype(np.float64)) * 100
            fin = np.isfinite(fv)
            if fin.sum() < 5:
                continue
            fv, sc3 = fv[fin], sc2[fin]
            sel = np.argsort(-sc3)[:TOP_N]
            out[g].append((float(np.median(fv[sel])), act))
            out_n[g].append(int(fin.sum()))
        done += 1
        if done % 40 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== {done} 个模板（{period}，模板 {L} 期，预测 {W} 期，取 top{TOP_N}）===")
    print(f"{'门槛':>6}{'样本':>6}{'候选数中位':>11}{'候选<30 占比':>13}"
          f"{'MAE':>8}{'方向命中':>10}{'相关':>8}")
    for g in GATES:
        if len(out[g]) < 20:
            continue
        a = np.array(out[g])
        p, act = a[:, 0], a[:, 1]
        ns = np.array(out_n[g])
        print(f"{g:>6.2f}{len(a):>6}{int(np.median(ns)):>11}{np.mean(ns < TOP_N)*100:>12.0f}%"
              f"{np.mean(np.abs(p - act)):>8.1f}{np.mean((p > 0) == (act > 0)) * 100:>9.1f}%"
              f"{spearman(p, act):>8.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 120)
