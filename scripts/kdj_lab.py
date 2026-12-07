# -*- coding: utf-8 -*-
"""预测阶段要不要参考 KDJ / MACD？

现状：KDJ/MACD 只在「匹配」时作为两个维度参与排序，选完片段之后的「预测」完全不用它们。
这个脚本测另一种做法：把当前时点的 KDJ/MACD 状态当成特征，对形态预测做线性修正：

    模型 A（现状）：act ≈ pred
    模型 B（修正）：act ≈ a*pred + b*kdj + c*macd + d

样本一分为二：一半拟合系数，另一半做样本外验证。只有样本外改善才算数。

用法：python scripts/kdj_lab.py [模板数]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS, MAIN_H, CHANNELS

CI = {c: i for i, c in enumerate(CHANNELS)}


def rankdata(x):
    x = np.asarray(x, dtype=float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1, dtype=float)
    xs = x[o]; i = 0
    while i < len(xs):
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


def report(name, p, a):
    print(f"  {name:<22} n={len(p):>3}  MAE {np.mean(np.abs(np.array(p)-np.array(a))):5.2f}pt  "
          f"命中 {np.mean((np.array(p)>0)==(np.array(a)>0))*100:5.1f}%  相关 {sp(np.array(p),np.array(a)):+.3f}")


def run(N=200, period="w", L=52, seed=1234):
    E = Engine(period)
    d = E.get(period)
    w = PRESETS["heavy"]
    W = MAIN_H[period]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    R = []
    done, t0 = 0, time.time()
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < L + 140:
            continue
        lo, hi = int(ok[0]) + L, int(ok[-1]) - 140
        if hi <= lo:
            continue
        i1 = int(rng.integers(lo, hi))
        try:
            r = E.analog(period, code, i1 - L + 1, i1, 0.85, w=w, multi=False)
        except Exception:
            continue
        s = next((x for x in r["stats"] if x["W"] == W), None)
        if s is None or i1 + W >= d.T:
            continue
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        if not np.isfinite(act):
            continue
        # 当前时点的 KDJ / MACD 相对水平（窗口内 z-score 的最后一点）
        kv = mv = np.nan
        zt = d.tmpl_z(j0, i1 - L + 1, i1, CI["kdj"])
        if zt is not None:
            kv = float(zt[-1])
        zt = d.tmpl_z(j0, i1 - L + 1, i1, CI["macd"])
        if zt is not None:
            mv = float(zt[-1])
        R.append((s.get("fmed", s["median"]), act, kv, mv))
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    A = np.array(R, dtype=float)
    okr = np.isfinite(A).all(axis=1)
    A = A[okr]
    n = len(A)
    print(f"\n=== {n} 个模板（{period}，模板 {L}，预测 {W}）===")
    if n < 60:
        print("样本不足")
        return

    idx = np.random.default_rng(99).permutation(n)
    tr, te = idx[:n // 2], idx[n // 2:]
    pred, act, kv, mv = A[:, 0], A[:, 1], A[:, 2], A[:, 3]

    # 模型 A：现状（直接用形态预测）
    report("A 现状（样本外）", pred[te], act[te])

    # 模型 B：形态预测 + KDJ + MACD
    Xtr = np.column_stack([pred[tr], kv[tr], mv[tr], np.ones(len(tr))])
    coef, *_ = np.linalg.lstsq(Xtr, act[tr], rcond=None)
    Xte = np.column_stack([pred[te], kv[te], mv[te], np.ones(len(te))])
    report("B +KDJ/MACD（样本外）", Xte @ coef, act[te])
    print(f"      系数：pred {coef[0]:.3f}　kdj {coef[1]:+.3f}　macd {coef[2]:+.3f}　常数 {coef[3]:+.2f}")

    # 模型 C：只用 KDJ/MACD（不含形态预测）—— 看这两个指标本身有没有料
    Xtr2 = np.column_stack([kv[tr], mv[tr], np.ones(len(tr))])
    c2, *_ = np.linalg.lstsq(Xtr2, act[tr], rcond=None)
    Xte2 = np.column_stack([kv[te], mv[te], np.ones(len(te))])
    report("C 只用 KDJ/MACD", Xte2 @ c2, act[te])
    print(f"      系数：kdj {c2[0]:+.3f}　macd {c2[1]:+.3f}　常数 {c2[2]:+.2f}")

    # 全样本看两者的截面相关（有没有独立信息）
    print(f"\n当前 KDJ 与后续收益的相关    {sp(kv, act):+.3f}")
    print(f"当前 MACD 与后续收益的相关   {sp(mv, act):+.3f}")
    print(f"形态预测 与 KDJ 的相关       {sp(pred, kv):+.3f}（越低说明信息越不重叠）")
    print(f"形态预测 与 MACD 的相关      {sp(pred, mv):+.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 200)
