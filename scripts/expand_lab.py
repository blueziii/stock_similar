# -*- coding: utf-8 -*-
"""自适应扩样：top30 的独立情形（effN）不够时，扩到 60 / 120 / 240。

背景：门槛（0.70）不动，所以扩样不会引入"不像"的片段——候选池里全是过了门槛的。
但扩样会把相似度略低的片段拉进来（仍在门槛内），所以要看扩样到底伤不伤准确度。

对比：
  A 固定 top30（现状）
  B 自适应：effN < MIN_EFF 时 30→60→120→240 逐级扩大，直到 effN 够
  C 固定 top60 / top120（作为参照）

用法：python scripts/expand_lab.py [模板数] [MIN_EFF]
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
CAPS = (30, 60, 120, 240)


def uniq_count(si, L, ov=0.90):
    """去掉同一波行情之后，还剩几个独立情形"""
    spans, n = [], 0
    for s in si:
        st = int(s) - L + 1
        if any(min(st + L, s0 + L) - max(st, s0) > int(L * ov) for s0 in spans):
            continue
        spans.append(st)
        n += 1
    return n


def combine(parts, wts, n):
    num = np.zeros(n); den = np.zeros(n)
    for ch, wc in wts.items():
        if wc <= 0 or ch not in parts:
            continue
        arr = parts[ch]; ok = np.isfinite(arr)
        num[ok] += wc * arr[ok]; den[ok] += wc
    return np.where(den > 0, num / np.maximum(den, 1e-12), -2.0)


def run(N=150, min_eff=8, period="w", L=52, seed=1234):
    lab.W_LIST = W_LIST
    E = Engine(period)
    d = E.get(period)
    W = MAIN_H[period]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    res = {k: [] for k in ["A top30 固定", "B 自适应", "C top60 固定", "C top120 固定"]}
    effA, effB, caps_used = [], [], []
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
        order = np.argsort(-sc2)
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        if not np.isfinite(act):
            continue

        # A 固定 30
        sel = order[:CAPS[0]]
        res["A top30 固定"].append((float(np.median(fv[sel])), act))
        effA.append(uniq_count(si2[sel], L))

        # B 自适应
        chosen, used = None, CAPS[0]
        for cap in CAPS:
            if len(order) < cap and cap != CAPS[0]:
                break
            sel = order[:min(cap, len(order))]
            used = cap
            if uniq_count(si2[sel], L) >= min_eff:
                chosen = sel
                break
            chosen = sel
        res["B 自适应"].append((float(np.median(fv[chosen])), act))
        effB.append(uniq_count(si2[chosen], L))
        caps_used.append(used)

        for nm, cap in (("C top60 固定", 60), ("C top120 固定", 120)):
            if len(order) < cap:
                continue
            sel = order[:cap]
            res[nm].append((float(np.median(fv[sel])), act))
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== {done} 个模板（{period}，模板 {L}，预测 {W}，MIN_EFF={min_eff}）===")
    print(f"{'方案':<16}{'样本':>5}{'MAE':>8}{'方向命中':>10}{'相关':>8}{'effN中位':>9}")
    for nm, arr in res.items():
        if len(arr) < 30:
            continue
        a = np.array(arr)
        p, ac = a[:, 0], a[:, 1]
        eff = effA if nm.startswith("A") else (effB if nm.startswith("B") else None)
        print(f"{nm:<16}{len(a):>5}{np.mean(np.abs(p-ac)):>8.2f}"
              f"{np.mean((p>0)==(ac>0))*100:>9.1f}%{spearman(p, ac):>8.3f}"
              f"{(np.median(eff) if eff else float('nan')):>9.0f}")

    cu = np.array(caps_used)
    print(f"\n自适应实际用到：30 → {(cu==30).mean()*100:.0f}%　"
          f"60 → {(cu==60).mean()*100:.0f}%　120 → {(cu==120).mean()*100:.0f}%　"
          f"240 → {(cu==240).mean()*100:.0f}%")

    # 只看「top30 时 efN 不足」的那批样本，扩样到底救没救
    bad = np.array(effA) < min_eff
    if bad.sum() >= 20:
        print(f"\n--- 只看 top30 时 effN<{min_eff} 的 {bad.sum()} 个样本 ---")
        for nm in ("A top30 固定", "B 自适应", "C top60 固定", "C top120 固定"):
            arr = res[nm]
            if len(arr) < len(bad):
                continue
            a = np.array(arr)[:len(bad)][bad]
            if len(a) < 20:
                continue
            p, ac = a[:, 0], a[:, 1]
            print(f"  {nm:<16}MAE {np.mean(np.abs(p-ac)):>6.2f}pt　"
                  f"命中 {np.mean((p>0)==(ac>0))*100:5.1f}%　相关 {spearman(p, ac):+.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 150, int(a[1]) if len(a) > 1 else 8)
