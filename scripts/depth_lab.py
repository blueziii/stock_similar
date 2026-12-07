# -*- coding: utf-8 -*-
"""候选池的历史深度对准确度有多大影响？

反推「加大数据量有没有用」：在同一批数据上，把可用候选限制成最近 N 年，
其余流程完全不变，看准确度怎么变。如果砍掉历史会明显变差，那补长历史就有价值。

周线有 20 年单股历史（1997~2026 的并集、单股约 2006 起），正好拿来切。

用法：python scripts/depth_lab.py [模板数] [周期]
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
YEARS = (3, 5, 8, 12, 99)     # 99 = 不限制


def combine(parts, wts, n):
    num = np.zeros(n); den = np.zeros(n)
    for ch, wc in wts.items():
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
    per_year = 52 if period == "w" else (250 if period == "d" else 12)
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    out = {y: [] for y in YEARS}
    effs = {y: [] for y in YEARS}
    ncand = {y: [] for y in YEARS}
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
        got = parts_for(d, j0, i1 - L + 1, i1, L, PRESETS["heavy"])
        if got is None:
            continue
        parts, si, ci = got
        sc = combine(parts, PRESETS["heavy"], len(ci))
        okf = (si + W) < d.T
        if okf.sum() < 300:
            continue
        e, j = si[okf], ci[okf]
        fv_all = np.expm1(d.Lg[e + W, j].astype(np.float64) - d.Lg[e, j].astype(np.float64)) * 100
        fin = np.isfinite(fv_all)
        if fin.sum() < 300:
            continue
        fv = fv_all[fin]
        si2 = si[okf][fin]
        sc2 = sc[okf][fin]
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        if not np.isfinite(act):
            continue

        for y in YEARS:
            cut = i1 - int(y * per_year)
            m = si2 >= cut          # 候选片段必须落在最近 y 年内
            if m.sum() < TOP_N * 2:
                continue
            fvm, scm, sim = fv[m], sc2[m], si2[m]
            sel = np.argsort(-scm)[:TOP_N]
            out[y].append((float(np.median(fvm[sel])), act))
            # 独立情形数
            spans = []
            for s_ in sim[sel]:
                st = int(s_) - L + 1
                if any(min(st + L, s0 + L) - max(st, s0) > int(L * 0.90) for s0 in spans):
                    continue
                spans.append(st)
            effs[y].append(len(spans))
            ncand[y].append(int(m.sum()))
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== {done} 个模板（{period}，模板 {L}，预测 {W}）===")
    print(f"{'候选池深度':<12}{'样本':>5}{'MAE':>8}{'方向命中':>10}{'相关':>8}{'effN中位':>9}{'候选数中位':>10}")
    for y in YEARS:
        arr = out[y]
        if len(arr) < 30:
            continue
        a = np.array(arr)
        p, ac = a[:, 0], a[:, 1]
        nm = "不限制" if y == 99 else f"最近 {y} 年"
        print(f"{nm:<12}{len(a):>5}{np.mean(np.abs(p-ac)):>8.2f}"
              f"{np.mean((p>0)==(ac>0))*100:>9.1f}%{spearman(p, ac):>8.3f}"
              f"{np.median(effs[y]):>9.0f}{np.median(ncand[y]):>10.0f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 150,
        a[1] if len(a) > 1 else "w")
