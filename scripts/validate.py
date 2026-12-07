# -*- coding: utf-8 -*-
"""回归验证：日/周/月三周期，各预测档位的准确度。

⚠️ V2.0 起默认走**严格口径**：候选片段的后续收益必须完整发生在 i1 之前（`as_of=i1`）。
旧行为（不设时间边界，历史回测会用到 i1 之后的走势）用 `strict=False` / CLI 第 4 参数
`leaky` 复现，只用于对照，不能当样本外成绩。详见 `scripts/validate_oos.py`。

同时报两套口径：
  - 原始：相似片段总收益的 10/90 分位当区间
  - 合成：大盘基准分位 + 个股超额分位（当前产品用的口径）

用法：
    python scripts/validate.py                      # 周线 120 个模板（严格口径）
    python scripts/validate.py 150 w 52
    python scripts/validate.py 150 d 120
    python scripts/validate.py 150 m 24
    python scripts/validate.py 150 w 52 leaky      # 旧（含未来信息）口径，仅对照
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS, MAIN_H


def rankdata(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(1, len(x) + 1, dtype=float)
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return float("nan")
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def run(N=120, period="w", L=52, seed=1234, strict=True):
    E = Engine(period)
    d = E.get(period)
    w = PRESETS["heavy"]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    per = {}
    done, t0 = 0, time.time()
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < L + 130:
            continue
        lo, hi = int(ok[0]) + L, int(ok[-1]) - 130
        if hi <= lo:
            continue
        i1 = int(rng.integers(lo, hi))
        try:
            r = E.analog(period, code, i1 - L + 1, i1, 0.85, w=w, multi=False,
                         as_of=(i1 if strict else None))
        except Exception:
            continue
        for s in r["stats"]:
            W = s["W"]
            if i1 + W >= d.T:
                continue
            act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
            if not np.isfinite(act):
                continue
            per.setdefault(W, []).append(
                (s["median"], s.get("fmed", s["median"]), act,
                 s["p10"], s["p90"],
                 s.get("fp10", s["p10"]), s.get("fp90", s["p90"])))
        done += 1

    print(f"\n模板 {done} 个（{period} 周期，模板 {L} 期，种子 {seed}，"
          f"{'严格口径 as_of=i1' if strict else '⚠️ 旧口径（含未来信息）'}，"
          f"用时 {time.time()-t0:.0f}s）")
    print(f"{'之后':>5}{'样本':>6}{'MAE原':>7}{'MAE合成':>8}{'命中':>7}{'相关':>7}"
          f"{'覆盖原':>8}{'覆盖合成':>9}{'宽度':>7}")
    for W in sorted(per):
        a = np.array(per[W])
        med, fmed, act, p10, p90, fp10, fp90 = [a[:, i] for i in range(7)]
        mark = "  ← 主档位" if W == MAIN_H[period] else ""
        print(f"{W:>5}{len(act):>6}"
              f"{np.mean(np.abs(med-act)):>7.1f}{np.mean(np.abs(fmed-act)):>8.1f}"
              f"{np.mean((fmed>0)==(act>0))*100:>6.1f}%{spearman(fmed, act):>7.3f}"
              f"{np.mean((act>=p10)&(act<=p90))*100:>7.1f}%"
              f"{np.mean((act>=fp10)&(act<=fp90))*100:>8.1f}%"
              f"{np.mean(fp90-fp10):>7.1f}{mark}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 120,
        a[1] if len(a) > 1 else "w",
        int(a[2]) if len(a) > 2 else 52,
        strict=not (len(a) > 3 and a[3].lower() in ("leaky", "old", "0")))
