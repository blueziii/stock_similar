# -*- coding: utf-8 -*-
"""实验：少取几段、加重相似度的权重，能不能让预测不那么"被平均"。

核心指标除了 MAE / 命中 / 相关，还看「平滑损失」：
  预测值的分散度 ÷ 实际值的分散度
  越接近 1，说明预测越敢给极端值；越小说明越往中间缩。

用法：python scripts/conc_lab.py [模板数] [周期] [模板长度]
"""
import os, sys, time
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "web"))
import lab
from lab import parts_for, composite, wmedian, spearman  # noqa
from engine import Engine, PRESETS, MAIN_H

W_LIST = (26,)
FIELDS = ["price", "vol", "amp", "kdj", "macd", "mkt"]


def wmean(v, w):
    return float(np.sum(v * w) / max(np.sum(w), 1e-12))


def run(N=120, period="w", L=52, seed=1234):
    lab.W_LIST = W_LIST
    E = Engine(period)
    d = E.get(period)
    w = PRESETS["heavy"]
    W = MAIN_H[period]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    out = {}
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
        got = parts_for(d, j0, i1 - L + 1, i1, L, w)
        if got is None:
            continue
        parts, si, ci = got
        score = composite(parts, w, len(ci))
        okf = (si + W) < d.T
        if okf.sum() < 400:
            continue
        e, j = si[okf], ci[okf]
        fv = np.expm1(d.Lg[e + W, j].astype(np.float64)
                      - d.Lg[e, j].astype(np.float64)) * 100
        fin = np.isfinite(fv)
        if fin.sum() < 400:
            continue
        fv = fv[fin]
        sc = score[okf][fin]
        order = np.argsort(-sc)
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        if not np.isfinite(act):
            continue

        rows = {}
        for k in (5, 10, 30, 100, 300):
            if len(fv) < k:
                continue
            sel = order[:k]
            v = fv[sel]
            rows[f"top{k} 中位"] = float(np.median(v))
            rows[f"top{k} 均值"] = float(np.mean(v))
            # 相似度指数加权（权重 = (score - min)^p）
            wt = np.clip(sc[sel] - sc[sel].min() + 1e-3, 1e-6, None) ** 6
            rows[f"top{k} 加权"] = wmean(v, wt)
        for nm, val in rows.items():
            out.setdefault(nm, []).append((val, act))
        done += 1
        if done % 40 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== {done} 个模板（{period}，模板 {L} 期，预测 {W} 期）===")
    print(f"{'方案':<18}{'MAE':>8}{'方向命中':>10}{'相关':>8}{'平滑比':>8}{'预测std':>9}{'实际std':>9}")
    rows = []
    for nm, arr in out.items():
        a = np.array(arr)
        p, act = a[:, 0], a[:, 1]
        rows.append((nm, np.mean(np.abs(p - act)),
                     np.mean((p > 0) == (act > 0)) * 100,
                     spearman(p, act),
                     np.std(p) / np.std(act), np.std(p), np.std(act)))
    rows.sort(key=lambda r: r[1])
    for nm, mae, hit, cor, ratio, ps, asd in rows:
        print(f"{nm:<18}{mae:>8.1f}{hit:>9.1f}%{cor:>8.3f}{ratio:>8.2f}{ps:>9.1f}{asd:>9.1f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 120,
        a[1] if len(a) > 1 else "w",
        int(a[2]) if len(a) > 2 else 52)
