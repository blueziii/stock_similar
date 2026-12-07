# -*- coding: utf-8 -*-
"""一批快速可调的参数：KEEP_RATIO / 相似度加权强度 / 信号幅度阈值。

一次采集候选，之后各种变体都只是重排序，所以跑得很快。

用法：python scripts/quick_lab.py [模板数]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "web"))
import lab
from lab import parts_for, spearman  # noqa
from engine import Engine, PRESETS, MAIN_H, TOP_N, MAE_REF

W_LIST = (26,)
HEAVY = PRESETS["heavy"]


def combine(parts, n):
    num = np.zeros(n); den = np.zeros(n)
    for ch, wc in HEAVY.items():
        if wc <= 0 or ch not in parts:
            continue
        arr = parts[ch]; ok = np.isfinite(arr)
        num[ok] += wc * arr[ok]; den[ok] += wc
    return np.where(den > 0, num / np.maximum(den, 1e-12), -2.0)


def run(N=150, period="w", L=52, seed=1234):
    lab.W_LIST = W_LIST
    E = Engine(period)
    d = E.get(period)
    W = MAIN_H[period]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    keep_ratios = (0.0, 0.10, 0.30, 0.50, 1.0)   # 0.0 = 不截断
    alphas = (0, 1, 2, 4, 6)
    r_keep = {k: [] for k in keep_ratios}
    r_alpha = {a: [] for a in alphas}
    rec = []          # 用于阈值扫描：(pred, act, amp, extra)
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
        got = parts_for(d, j0, i1 - L + 1, i1, L, HEAVY)
        if got is None:
            continue
        parts, si, ci = got
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        if not np.isfinite(act):
            continue
        sc = combine(parts, len(ci))
        okf = (si + W) < d.T
        if okf.sum() < TOP_N * 3:
            continue
        e, j, sc2, cp = si[okf], ci[okf], sc[okf], parts["price"][okf]
        fv = np.expm1(d.Lg[e + W, j].astype(np.float64)
                      - d.Lg[e, j].astype(np.float64)) * 100
        fin = np.isfinite(fv)
        if fin.sum() < TOP_N * 3:
            continue
        fv, sc3, cp3 = fv[fin], sc2[fin], cp[fin]

        # 1) KEEP_RATIO：先保留前 x%，再取 top30
        order_full = np.argsort(-sc3)
        for kr in keep_ratios:
            n_keep = len(order_full) if kr <= 0 else max(TOP_N, int(len(order_full) * kr))
            sel = order_full[:n_keep][:TOP_N]
            r_keep[kr].append((float(np.median(fv[sel])), act))

        # 2) 相似度加权中位（α 越大，最像的片段权重越集中）
        for al in alphas:
            sel = order_full[:TOP_N]
            if al == 0:
                v = float(np.median(fv[sel]))
            else:
                base = sc3[sel] - sc3[sel].min() + 1e-3
                wt = base ** al
                idx = np.argsort(fv[sel])        # 加权中位：按值排序后找累计权重过半的位置
                vs, ws = fv[sel][idx], wt[idx]
                cum = np.cumsum(ws) / ws.sum()
                v = float(vs[np.searchsorted(cum, 0.5)])
            r_alpha[al].append((v, act))

        sel = order_full[:TOP_N]
        rec.append((float(np.median(fv[sel])), act))
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== {done} 个模板（{period}，模板 {L}，预测 {W}）===")

    def show(name, arr):
        a = np.array(arr)
        p, ac = a[:, 0], a[:, 1]
        print(f"  {name:<22}{np.mean(np.abs(p-ac)):>8.2f}pt{np.mean((p>0)==(ac>0))*100:>8.1f}%"
              f"{spearman(p, ac):>9.3f}")

    print("\n--- KEEP_RATIO（先保留前 x% 再取 top30）---")
    print(f"  {'比例':<22}{'MAE':>10}{'命中':>9}{'相关':>9}")
    for kr in keep_ratios:
        show("不截断" if kr <= 0 else f"{kr:.0%}", r_keep[kr])

    print("\n--- 相似度加权中位的指数 α（0=等权中位）---")
    print(f"  {'α':<22}{'MAE':>10}{'命中':>9}{'相关':>9}")
    for al in alphas:
        show(f"α = {al}", r_alpha[al])

    # 3) 信号幅度阈值：预测幅度 / 该档 MAE 的倍数
    print("\n--- 信号幅度阈值（|预测| > k × 该档 MAE 才给方向）---")
    print(f"  {'k':<8}{'覆盖':>8}{'命中':>9}{'MAE':>10}")
    base_mae = MAE_REF[period][W]
    A = np.array(rec)
    for k in (0.5, 0.8, 1.0, 1.2, 1.5):
        sel = np.abs(A[:, 0]) > k * base_mae
        if sel.sum() < 20:
            continue
        p, ac = A[sel, 0], A[sel, 1]
        print(f"  {k:<8.1f}{sel.mean()*100:>7.0f}%{np.mean((p>0)==(ac>0))*100:>8.1f}%"
              f"{np.mean(np.abs(p-ac)):>9.2f}pt")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 150)
