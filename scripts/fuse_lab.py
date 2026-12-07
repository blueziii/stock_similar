# -*- coding: utf-8 -*-
"""融合实验：相似片段中位（形态信号）× 大盘预期怎么配比最准。

关键：大盘预期必须只用「当期可知」的信息。
- 合法信号 base_hist：每个相似候选 e 之后 W 期的全市场中位收益，取这批候选的中位
  —— 这是「历史上这种环境之后大盘通常怎么走」，当事时点可以算出。
- 泄漏对照 base_future：直接取当前时点之后的全市场中位收益（未来信息，仅作上限参考）。

用法：python scripts/fuse_lab.py [模板数] [种子]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
sys.path.insert(0, HERE)
import lab
from lab import parts_for, composite, wmedian, spearman  # noqa
from engine import Engine, PRESETS

W_LIST = (13, 26, 52)
MIXES = [0.0, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]   # med 的权重，其余给 base


def run(N=120, seed=1234):
    lab.W_LIST = W_LIST
    E = Engine("w")
    d = E.get("w")
    w = PRESETS["heavy"]
    L = 52
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    base = {W: d.base_at(W) for W in W_LIST}
    store = {}
    done, t0 = 0, time.time()
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < L + max(W_LIST) + 30:
            continue
        lo, hi = int(ok[0]) + L, int(ok[-1]) - max(W_LIST)
        if hi <= lo:
            continue
        i1 = int(rng.integers(lo, hi))
        got = parts_for(d, j0, i1 - L + 1, i1, L, w)
        if got is None:
            continue
        parts, si, ci = got
        score = composite(parts, w, len(ci))
        order = np.argsort(-score)
        for W in W_LIST:
            act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
            if not np.isfinite(act):
                continue
            bfut = float(np.expm1(base[W][i1])) * 100
            for kname, sel, wmed in (("top300", order[:300], False),
                                     ("top300w", order[:300], True),
                                     ("top100", order[:100], False)):
                good = sel[(si[sel] + W) < d.T]
                if len(good) < 30:
                    continue
                e, j = si[good], ci[good]
                raw = np.expm1(d.Lg[e + W, j] - d.Lg[e, j]) * 100
                fin = np.isfinite(raw)
                fv = raw[fin]
                if len(fv) < 30:
                    continue
                med = wmedian(fv, np.clip(score[good][fin], 0, None) + 1e-3) if wmed else float(np.median(fv))
                bh = float(np.expm1(np.nanmedian(base[W][e])) * 100)   # 合法：历史候选之后的大盘
                for tag, bsel in (("hist", bh), ("leak", bfut)):
                    if not np.isfinite(bsel):
                        continue
                    for m in MIXES:
                        pred = m * med + (1 - m) * bsel
                        store.setdefault((kname, tag, m), {}).setdefault(W, []).append((pred, act))
        done += 1
        if done % 30 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== 模板 {done} 个，种子 {seed}。pred = m×形态中位 + (1-m)×大盘预期 ===")
    print("    （hist = 合法信号；leak = 用未来大盘，仅作上限参考）")
    for W in W_LIST:
        print(f"\n--- 之后 {W} 期 ---")
        print(f"{'样本集':<9}{'大盘':<6}{'m(形态)':>9}{'MAE':>8}{'方向命中':>10}{'相关':>8}")
        rows = []
        for (kname, tag, m), per in store.items():
            if W not in per or len(per[W]) < 40:
                continue
            arr = np.array(per[W])
            p, a = arr[:, 0], arr[:, 1]
            rows.append((kname, tag, m, np.mean(np.abs(p - a)),
                         np.mean((p > 0) == (a > 0)) * 100, spearman(p, a)))
        rows.sort(key=lambda r: (r[0], r[1], r[2]))
        cur = None
        for kname, tag, m, mae, hit, cor in rows:
            if (kname, tag) != cur:
                print()
                cur = (kname, tag)
            print(f"{kname:<9}{tag:<6}{m:>9.1f}{mae:8.1f}{hit:9.1f}%{cor:8.3f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 120, int(a[1]) if len(a) > 1 else 1234)
