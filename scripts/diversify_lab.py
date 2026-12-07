# -*- coding: utf-8 -*-
"""解决「mkt 权重提高后，相似片段扎堆在同一时期」的问题。

mkt 相似度主导排序 → 选出来的 30 段往往是"同一波大盘环境"里的不同股票，
独立情形 effN 从 11 掉到 6，统计基础变弱。

对比三种做法：
  A 现状：直接取相似度最高的 30 段
  B 时间分散：同一时期（重叠 >90%）最多选 N 个
  C 降 mkt 权重到 0.30（排序本身就没那么集中）

同时看每种做法的 MAE / 命中 / effN。

用法：python scripts/diversify_lab.py [模板数]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "web"))
import lab
from lab import parts_for, spearman  # noqa
from engine import Engine, PRESETS, MAIN_H, TOP_N

W_LIST = (26,)
W_NEW = PRESETS["heavy"]
W_OLD = {"price": .60, "vol": .14, "amp": .05, "kdj": .05, "macd": .05, "mkt": .11}
W_M30 = {"price": .45, "vol": .12, "amp": .04, "kdj": .04, "mkt": .30}
CAPS = (1, 2, 3, 5)


def combine(parts, wts, n):
    num = np.zeros(n); den = np.zeros(n)
    for ch, wc in wts.items():
        if wc <= 0 or ch not in parts:
            continue
        arr = parts[ch]; ok = np.isfinite(arr)
        num[ok] += wc * arr[ok]; den[ok] += wc
    return np.where(den > 0, num / np.maximum(den, 1e-12), -2.0)


def pick(si, sc, L, cap=None, top_n=TOP_N):
    """按分数从高到低选 top_n；cap 限制同一时期最多选几个"""
    order = np.argsort(-sc)
    if cap is None:
        return order[:top_n]
    sel, spans = [], []
    for k in order:
        st = int(si[k]) - L + 1
        if sum(1 for s0 in spans
               if min(st + L, s0 + L) - max(st, s0) > int(L * 0.90)) >= cap:
            continue
        sel.append(k); spans.append(st)
        if len(sel) >= top_n:
            break
    return np.array(sel, dtype=int)


def run(N=150, period="w", L=52, seed=1234):
    lab.W_LIST = W_LIST
    E = Engine(period)
    d = E.get(period)
    W = MAIN_H[period]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    out = {"A 新权重·无约束": [], "C mkt0.30·无约束": [], "旧权重·无约束": []}
    for c in CAPS:
        out[f"B 新权重·同期最多{c}"] = []
    for c in CAPS:
        out[f"D mkt0.30·同期最多{c}"] = []
    effs = {k: [] for k in out}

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
        got = parts_for(d, j0, i1 - L + 1, i1, L, W_NEW)
        if got is None:
            continue
        parts, si, ci = got
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        if not np.isfinite(act):
            continue
        okf = (si + W) < d.T
        if okf.sum() < TOP_N * 3:
            continue
        e, j = si[okf], ci[okf]
        fv_all = np.expm1(d.Lg[e + W, j].astype(np.float64)
                          - d.Lg[e, j].astype(np.float64)) * 100
        fin = np.isfinite(fv_all)
        if fin.sum() < TOP_N * 3:
            continue
        si2, fv = si[okf][fin], fv_all[fin]
        p2 = {k: v[okf][fin] for k, v in parts.items()}

        for nm, wts, cap in (
            ("A 新权重·无约束", W_NEW, None),
            ("旧权重·无约束", W_OLD, None),
            ("C mkt0.30·无约束", W_M30, None),
            *[(f"B 新权重·同期最多{c}", W_NEW, c) for c in CAPS],
            *[(f"D mkt0.30·同期最多{c}", W_M30, c) for c in CAPS],
        ):
            sc = combine(p2, wts, len(si2))
            sel = pick(si2, sc, L, cap)
            if len(sel) < 5:
                continue
            out[nm].append((float(np.median(fv[sel])), act))
            effs[nm].append(len(sel))
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== {done} 个模板（{period}，模板 {L}，预测 {W}）===")
    print(f"{'方案':<24}{'样本':>5}{'MAE':>8}{'方向命中':>10}{'相关':>8}{'实际选到':>9}")
    for nm, arr in out.items():
        if len(arr) < 30:
            continue
        a = np.array(arr)
        p, ac = a[:, 0], a[:, 1]
        print(f"{nm:<24}{len(a):>5}{np.mean(np.abs(p-ac)):>8.2f}"
              f"{np.mean((p>0)==(ac>0))*100:>9.1f}%{spearman(p, ac):>8.3f}"
              f"{np.median(effs[nm]):>9.0f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 150)
