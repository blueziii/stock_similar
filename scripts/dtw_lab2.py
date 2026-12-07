# -*- coding: utf-8 -*-
"""公平测 DTW 思路：入池门槛不变，只用「弹性分数」排序。

上一版（dtw_lab.py）让候选在 7 个偏移里取最大相关入池，等于把实际门槛从 0.70 降到约 0.62
（极值效应），候选池被稀释，结果当然变差。那不是 DTW 的锅。

这一版：
  入池  = 严格对齐相关 >= GATE（和现状完全一样，候选池相同）
  排序  = 允许 ±k 期错位后的最大相关（DTW 的简化版）

这样两者候选池一致，只比较「怎么排序更准」。

用法：python scripts/dtw_lab2.py [模板数] [k]
"""
import os, sys, time
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "web"))
import lab
from lab import spearman  # noqa
from engine import Engine, MAIN_H, TOP_N, GATE


def run(N=120, k=3, period="w", L=52, seed=1234):
    E = Engine(period)
    d = E.get(period)
    W = MAIN_H[period]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    res = {"A 严格排序(现状)": [], f"B 弹性排序 ±{k}": []}
    done, t0 = 0, time.time()
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < L + 2 * k + 160:
            continue
        lo, hi = int(ok[0]) + L + 2 * k, int(ok[-1]) - 160
        if hi <= lo:
            continue
        i1 = int(rng.integers(lo, hi))
        t = d.Lg[i1 - L + 1:i1 + 1, j0].astype(np.float64)
        if not np.isfinite(t).all() or t.std() <= 0:
            continue
        z = ((t - t.mean()) / t.std()).astype(np.float32)
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        if not np.isfinite(act):
            continue
        sd, valid = d.sd(L)
        keep = sd.shape[0] - W - 2 * k
        if keep < 300:
            continue

        # ---- 第一步：严格对齐筛候选（与现状完全相同）----
        Win = sliding_window_view(d.x, L, axis=0)
        ci_l, si_l, cp_l = [], [], []
        for b0 in range(0, d.N, 200):
            b1 = min(b0 + 200, d.N)
            Wb = Win[:keep, b0:b1, :]
            dots = np.einsum("kbl,l->bk", Wb, z)
            with np.errstate(invalid="ignore", divide="ignore"):
                c = dots / (L * sd[:keep, b0:b1].T)
            c[~valid[:keep, b0:b1].T] = -2.0
            aa, bb = np.where(c >= GATE)
            if len(aa):
                ci_l.append(aa + b0); si_l.append(bb + L - 1); cp_l.append(c[aa, bb])
        if not ci_l:
            continue
        ci = np.concatenate(ci_l); si = np.concatenate(si_l); cp = np.concatenate(cp_l)
        m = ci != j0
        ci, si, cp = ci[m], si[m], cp[m]
        if len(ci) < 300:
            continue
        if len(ci) > 20000:
            kk = np.argpartition(-cp, 20000)[:20000]
            ci, si, cp = ci[kk], si[kk], cp[kk]

        okf = (si + W) < d.T
        e, j = si[okf], ci[okf]
        fv = np.expm1(d.Lg[e + W, j].astype(np.float64) - d.Lg[e, j].astype(np.float64)) * 100
        fin = np.isfinite(fv)
        if fin.sum() < 300:
            continue
        fv = fv[fin]
        si2, ci2, cp2 = si[okf][fin], ci[okf][fin], cp[okf][fin]

        # ---- A：严格分数排序 ----
        selA = np.argsort(-cp2)[:TOP_N]
        res["A 严格排序(现状)"].append((float(np.median(fv[selA])), act))

        # ---- B：弹性分数排序（同一个候选池，只换排序依据）----
        # 候选窗口 [si-L+1, si]，允许起点整体平移 off ∈ [-k, k]
        n = len(ci2)
        ar = np.arange(L)
        best = cp2.copy().astype(np.float64)
        base = si2 - L + 1
        for off in range(-k, k + 1):
            if off == 0:
                continue
            idx = base[:, None] + off + ar[None, :]          # (n, L)
            bad = (idx < 0) | (idx >= d.T)
            idx_c = np.clip(idx, 0, d.T - 1)
            vals = d.x[idx_c, ci2[:, None]].astype(np.float64)   # (n, L)
            vals[bad] = np.nan
            mu = np.nanmean(vals, axis=1, keepdims=True)
            sdd = np.nanstd(vals, axis=1, keepdims=True)
            with np.errstate(invalid="ignore", divide="ignore"):
                v = (vals - mu) / sdd
            v[bad] = 0.0
            cor = (v * z[None, :]).mean(axis=1)
            cor[~np.isfinite(cor)] = -2.0
            best = np.maximum(best, cor)
        selB = np.argsort(-best)[:TOP_N]
        res[f"B 弹性排序 ±{k}"].append((float(np.median(fv[selB])), act))

        done += 1
        if done % 30 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== {done} 个模板（{period}，模板 {L}，预测 {W}，±{k}）===")
    print(f"{'方案':<20}{'样本':>5}{'MAE':>8}{'方向命中':>10}{'相关':>8}")
    for nm, arr in res.items():
        if len(arr) < 30:
            continue
        a = np.array(arr)
        p, ac = a[:, 0], a[:, 1]
        print(f"{nm:<20}{len(a):>5}{np.mean(np.abs(p-ac)):>8.2f}"
              f"{np.mean((p>0)==(ac>0))*100:>9.1f}%{spearman(p, ac):>8.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 120, int(a[1]) if len(a) > 1 else 3)
