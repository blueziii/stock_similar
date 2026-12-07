# -*- coding: utf-8 -*-
"""弹性匹配：允许 ±k 期时间错位，取最大相关（DTW 的可向量化近似）。

现在的匹配要求「第 1 根对第 1 根、第 52 根对第 52 根」——严格逐点对齐。
但真实形态很少这么规整：一个 6 周的底部和一个 9 周的底部，人眼看着像，Pearson 会判不像。

真正的 DTW 在 760 万个候选窗口上算不动。这里做它的简化版：
候选窗口开成 L+2k，在窗口内滑 2k+1 个偏移，每个偏移算一次相关，取最大值。
等价于「允许候选片段比模板提前/推迟 k 期开始」。

用法：python scripts/dtw_lab.py [模板数] [k]
"""
import os, sys, time
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "web"))
import lab
from lab import parts_for, spearman, composite  # noqa
from engine import Engine, PRESETS, MAIN_H, TOP_N, GATE


def rankdata(x):
    x = np.asarray(x, dtype=float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1, dtype=float)
    xs = x[o]; i = 0
    while i + 1 < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return r


def sp(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 15:
        return float("nan")
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def multilag_corr(d, L, k, z, keep, B=200):
    """返回 (ci, si, best_corr)：允许 ±k 期错位后的最大相关

    si 取「相关最高那个偏移」的窗口终点，这样后续算后续收益才对得上
    """
    LW = L + 2 * k
    Win = sliding_window_view(d.x, LW, axis=0)      # (T-LW+1, N, LW)
    sd, valid = d.sd(L)                             # 按 L 长度算的 sd
    n_i = Win.shape[0]
    keep = min(keep, n_i)
    best = np.full((keep, d.N), -2.0, dtype=np.float32)
    best_off = np.zeros((keep, d.N), dtype=np.int8)
    for off in range(2 * k + 1):
        # 子窗口起点 = i + off，标准差要用 sd[i+off]
        lo = off
        sd_sub = sd[lo:lo + keep]
        va_sub = valid[lo:lo + keep]
        for b0 in range(0, d.N, B):
            b1 = min(b0 + B, d.N)
            Wb = Win[:keep, b0:b1, off:off + L]     # (keep, b, L)
            dots = np.einsum("kbl,l->bk", Wb, z)
            with np.errstate(invalid="ignore", divide="ignore"):
                c = dots / (L * sd_sub[:, b0:b1].T)
            c[~va_sub[:, b0:b1].T] = -2.0
            upd = c > best[:keep, b0:b1].T
            bt = best[:keep, b0:b1].T
            bt[upd] = c[upd]
            bo = best_off[:keep, b0:b1].T
            bo[upd] = off
    # np.where 返回 (窗口起点, 股票)，别把两个维度搞反
    ii, jj = np.where(best >= GATE)
    ci = jj
    si = ii + best_off[ii, jj] + L - 1
    return ci, si, best[ii, jj]


def strict_corr(d, L, z, keep, B=200):
    Win = sliding_window_view(d.x, L, axis=0)
    sd, valid = d.sd(L)
    keep = min(keep, Win.shape[0])
    ci, si, cp = [], [], []
    for b0 in range(0, d.N, B):
        b1 = min(b0 + B, d.N)
        Wb = Win[:keep, b0:b1, :]
        dots = np.einsum("kbl,l->bk", Wb, z)
        with np.errstate(invalid="ignore", divide="ignore"):
            c = dots / (L * sd[:keep, b0:b1].T)
        c[~valid[:keep, b0:b1].T] = -2.0
        # c 的形状是 (股票块内索引, 窗口)，别搞反
        aa, bb = np.where(c >= GATE)
        if len(aa):
            ci.append(aa + b0); si.append(bb + L - 1); cp.append(c[aa, bb])
    return (np.concatenate(ci), np.concatenate(si), np.concatenate(cp)) if ci else (None, None, None)


def run(N=100, k=3, period="w", L=52, seed=1234):
    lab.W_LIST = (26,)
    E = Engine(period)
    d = E.get(period)
    W = MAIN_H[period]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    res = {"A 严格对齐(现状)": [], f"B 弹性 ±{k}": []}
    cnt = {"A": [], "B": []}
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
        keep = d.sd(L)[0].shape[0] - W - 2 * k
        if keep < 200:
            continue

        for tag, fn in (("A", lambda: strict_corr(d, L, z, keep)),
                        ("B", lambda: multilag_corr(d, L, k, z, keep))):
            ci, si, cp = fn()
            if ci is None or len(ci) < 300:
                continue
            m = ci != j0
            ci, si, cp = ci[m], si[m], cp[m]
            if len(ci) > 30000:
                kk = np.argpartition(-cp, 30000)[:30000]
                ci, si, cp = ci[kk], si[kk], cp[kk]
            # 后续收益
            okf = (si + W) < d.T
            if okf.sum() < 300:
                continue
            e, j = si[okf], ci[okf]
            fv = np.expm1(d.Lg[e + W, j].astype(np.float64) - d.Lg[e, j].astype(np.float64)) * 100
            fin = np.isfinite(fv)
            if fin.sum() < 300:
                continue
            fv = fv[fin]
            sc = cp[okf][fin]
            sel = np.argsort(-sc)[:TOP_N]
            res[f"{tag} 严格对齐(现状)" if tag == "A" else f"{tag} 弹性 ±{k}"].append(
                (float(np.median(fv[sel])), act))
            cnt[tag].append(len(ci))
        done += 1
        if done % 25 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== {done} 个模板（{period}，模板 {L}，预测 {W}，弹性 ±{k}）===")
    print(f"{'方案':<20}{'样本':>5}{'MAE':>8}{'方向命中':>10}{'相关':>8}{'候选中位':>9}")
    for nm, arr in res.items():
        if len(arr) < 30:
            continue
        a = np.array(arr)
        p, ac = a[:, 0], a[:, 1]
        cc = cnt["A" if nm.startswith("A") else "B"]
        print(f"{nm:<20}{len(a):>5}{np.mean(np.abs(p-ac)):>8.2f}"
              f"{np.mean((p>0)==(ac>0))*100:>9.1f}%{sp(p, ac):>8.3f}{np.median(cc):>9.0f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 100, int(a[1]) if len(a) > 1 else 3)
