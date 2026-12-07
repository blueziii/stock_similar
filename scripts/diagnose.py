# -*- coding: utf-8 -*-
"""诊断：现在的预测到底准不准、和"什么都不预测"比好多少。

对随机模板记录：
  act      实际未来收益
  med      相似片段中位收益（当前的点预测）
  mean     相似片段期望收益
  ex       相似片段超额收益中位（相对同期全市场中位）
  base     同期全市场中位收益

指标：
  MAE           点预测的平均绝对误差（百分点）
  MAE0          永远预测 0 的 MAE（基准）
  MAEbase       永远预测"跟大盘一样"的 MAE（基准）
  方向命中      sign(med) 与 sign(act) 一致的比例
  相关          Spearman(med, act)
  覆盖          实际落在 [p10, p90] 内的比例（理想 80%）
  超额口径      同样的指标换成 act-base 与 ex

用法：python scripts/diagnose.py [模板数] [周期dwm] [模板长度]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS


def rankdata(x):
    """平均秩（处理并列），不依赖 scipy"""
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


def shrink_mae(pred, act):
    """最优收缩系数 c：pred*c 最小化 MAE"""
    grid = np.linspace(0, 1.2, 121)
    maes = [np.mean(np.abs(pred * c - act)) for c in grid]
    i = int(np.argmin(maes))
    return float(grid[i]), float(maes[i])


def run(N=120, period="w", L=52, seed=1234):
    E = Engine(period)
    d = E.get(period)
    w = PRESETS["heavy"]
    hz = max(10, int(min(L, d.T - L - 50)))
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    rows = []
    done, t0 = 0, time.time()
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
        try:
            r = E.analog(period, code, i1 - L + 1, i1, 0.85, w=w, multi=False)
        except Exception:
            continue
        if not r["stats"]:
            continue
        for s in r["stats"]:
            W = s["W"]
            act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
            b = float(d.base_at(W)[i1])
            b = float(np.expm1(b)) * 100 if np.isfinite(b) else np.nan
            rows.append(dict(code=code, W=W, act=act, base=b, med=s["median"],
                             mean=s["mean"], tmean=s["tmean"], ex=s["ex"],
                             p10=s["p10"], p90=s["p90"], win=s["win"],
                             n=s["n"]))
        done += 1
        if done % 40 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== 模板 {done} 个，{period} 周期，模板 {L} 期，种子 {seed}，"
          f"用时 {time.time()-t0:.0f}s ===")
    for W in sorted({r["W"] for r in rows}):
        rs = [r for r in rows if r["W"] == W]
        a = np.array([r["act"] for r in rs])
        b = np.array([r["base"] for r in rs])
        med = np.array([r["med"] for r in rs])
        mean = np.array([r["mean"] for r in rs])
        ex = np.array([r["ex"] for r in rs])
        p10 = np.array([r["p10"] for r in rs])
        p90 = np.array([r["p90"] for r in rs])
        ok = np.isfinite(a) & np.isfinite(b) & np.isfinite(med)
        a, b, med, mean, ex, p10, p90 = a[ok], b[ok], med[ok], mean[ok], ex[ok], p10[ok], p90[ok]
        ae = a - b
        c_opt, mae_opt = shrink_mae(med, a)
        print(f"\n--- 之后 {W} 期（样本 {len(a)}）---")
        print(f"  实际收益散布：中位 {np.median(a):+.1f}%  标准差 {a.std():.1f}pt  "
              f"10~90 分位 {np.percentile(a,10):+.1f} ~ {np.percentile(a,90):+.1f}")
        print(f"  绝对收益口径：MAE {np.mean(np.abs(med-a)):.1f}pt | 猜0 {np.mean(np.abs(a)):.1f}pt "
              f"| 跟大盘 {np.mean(np.abs(b-a)):.1f}pt | 最优收缩 c={c_opt:.2f} → MAE {mae_opt:.1f}pt")
        print(f"    方向命中 {np.mean((med>0)==(a>0))*100:.1f}%  相关 {spearman(med, a):.3f}  "
              f"80%覆盖 {np.mean((a>=p10)&(a<=p90))*100:.1f}%")
        print(f"  超额收益口径：预测ex 的 MAE {np.mean(np.abs(ex-ae)):.1f}pt | 猜0 {np.mean(np.abs(ae)):.1f}pt")
        print(f"    方向命中 {np.mean((ex>0)==(ae>0))*100:.1f}%  相关 {spearman(ex, ae):.3f}")
        print(f"  期望值口径  ：MAE {np.mean(np.abs(mean-a)):.1f}pt  相关 {spearman(mean, a):.3f}  "
              f"方向命中 {np.mean((mean>0)==(a>0))*100:.1f}%")
        print(f"  胜率字段   ：预测上涨概率均值 {np.mean([r['win'] for r in rs]):.0f}%，"
              f"实际上涨比例 {np.mean(a>0)*100:.0f}%")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 120,
        a[1] if len(a) > 1 else "w",
        int(a[2]) if len(a) > 2 else 52)
