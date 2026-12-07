# -*- coding: utf-8 -*-
"""样本外检验：校准后的 80% 区间，真的覆盖 80% 吗？（按质量分组）

样本用 seed=999，与 calibrate.py 的 seed=1234 不同，避免在同一样本上自证。
engine 返回的 p10/p90 已经是校准后的值，calib 字段是所用系数。

用法：python scripts/verify_calib.py [模板数] [周期]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS


def run(N=200, period="w", L=52, seed=999, multi=False):
    E = Engine(period)
    d = E.get(period)
    w = PRESETS["heavy"]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    rec = {}      # (W, group) -> [(act, p10, p90, calib)]
    done, t0 = 0, time.time()
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < L + 200:
            continue
        lo, hi = int(ok[0]) + L, int(ok[-1]) - 200
        if hi <= lo:
            continue
        i1 = int(rng.integers(lo, hi))
        try:
            r = E.analog(period, code, i1 - L + 1, i1, 0.85, w=w, multi=multi)
        except Exception:
            continue
        g = r.get("quality", "unknown")
        for s in r["stats"]:
            W = s["W"]
            if i1 + W >= d.T:
                continue
            act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
            if not np.isfinite(act):
                continue
            for key in ((W, g), (W, "all")):
                rec.setdefault(key, []).append((act, s["p10"], s["p90"], s.get("calib", 1.0)))
        done += 1
        if done % 50 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== 样本外校准检验：{done} 个模板，{period} 周期，模板 {L} 期，seed {seed} ===\n")
    print(f"{'档位':>5}{'分组':>7}{'样本':>6}{'用系数':>8}{'校准后覆盖':>12}")
    for (W, g), arr in sorted(rec.items()):
        a = np.array(arr)
        act, p10, p90, k = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        cov = np.mean((act >= p10) & (act <= p90)) * 100
        kn = k[k > 0]
        print(f"{W:>5}{g:>7}{len(act):>6}{(np.median(kn) if len(kn) else 1.0):>8.2f}{cov:>11.1f}%")
    print("\n（理想值 80%。分组差在 ±4pt 以内算合格，样本越小噪声越大）")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 200, a[1] if len(a) > 1 else "w",
        int(a[2]) if len(a) > 2 else 52,
        int(a[3]) if len(a) > 3 else 999)


