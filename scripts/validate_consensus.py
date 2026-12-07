# -*- coding: utf-8 -*-
"""验证「多尺度一致性」到底有没有预测力。

做法：随机取 N 个周线模板，跑完整 analyze（含多尺度），记录
  1) consensus 是 bull/bear/split/unknown 各占多少
  2) 一致方向时，本尺度中位数的方向命中率 vs 背离(split)时的命中率
  3) 顺带统计单次耗时

用法：
    python scripts/validate_consensus.py          # 默认 100 个模板
    python scripts/validate_consensus.py 200
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS

THR, L, PERIOD, SEED = 0.85, 52, "w", 1234
E = Engine(PERIOD)


def run(N=100, seed=None):
    d = E.get(PERIOD)
    w = PRESETS["heavy"]
    hz = max(10, int(min(L, d.T - L - 50)))
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(SEED if seed is None else seed)
    rng.shuffle(codes)

    cnt = {}
    hit = {"agree": [], "split": []}
    nscale = {}
    el = []
    done = 0
    t0 = time.time()
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < L + hz + 30:
            continue
        lo, hi = int(ok[0]) + L, int(ok[-1]) - hz
        if hi <= lo:
            continue
        i1 = int(rng.integers(lo, hi))
        act = float(np.expm1(d.Lg[i1 + hz, j0] - d.Lg[i1, j0])) * 100
        t1 = time.time()
        try:
            r = E.analog(PERIOD, code, i1 - L + 1, i1, THR, w=w, multi=True)
        except Exception:
            continue
        el.append(time.time() - t1)
        st = [x for x in r["stats"] if x["W"] == hz]
        if not st:
            continue
        s = st[0]
        c = r["consensus"]
        cnt[c] = cnt.get(c, 0) + 1
        nscale[r["scale_n"]] = nscale.get(r["scale_n"], 0) + 1
        h = (s["median"] > 0) == (act > 0)
        if c in ("bull", "bear"):
            hit["agree"].append(h)
        elif c == "split":
            hit["split"].append(h)
        done += 1
        if done % 20 == 0:
            print(f"{done}/{N}  {time.time()-t0:.0f}s", flush=True)

    tot = sum(cnt.values())
    print(f"\n样本 {tot} 个（{PERIOD} 周期，模板 {L} 期，种子 {SEED if seed is None else seed}）")
    print("  consensus 分布：", {k: f"{v} ({v/tot*100:.0f}%)" for k, v in sorted(cnt.items())})
    print("  参与比对的尺度数分布：", dict(sorted(nscale.items())))
    for k, label in (("agree", "各尺度同向"), ("split", "尺度背离")):
        a = hit[k]
        if a:
            print(f"  {label}：{len(a)} 个，方向命中 {np.mean(a)*100:.1f}%")
        else:
            print(f"  {label}：0 个")
    if el:
        print("  单次分析耗时：中位 %.1fs  90 分位 %.1fs" % (
            np.median(el), np.percentile(el, 90)))


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 100, int(a[1]) if len(a) > 1 else None)
