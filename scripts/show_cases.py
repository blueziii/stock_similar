# -*- coding: utf-8 -*-
"""随手抽几只历史股票，把「预测路径」和「真实走势」画在一起，看差多少。

每个子图：左边是当时的真实 K 线（比对段），右边是
  紫线 = 预测路径（相似片段平均价格走势）
  阴影 = 相似片段 25~75 / 10~90 分位
  黑虚线 = 这只股票之后真实走出来的样子

用法：python scripts/show_cases.py [案例数]
输出：output/预测对照.png
"""
import os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS

for f in ("Microsoft YaHei", "SimHei", "DengXian"):
    try:
        font_manager.findfont(f, fallback_to_default=False)
        matplotlib.rcParams["font.sans-serif"] = [f]
        break
    except Exception:
        continue
matplotlib.rcParams["axes.unicode_minus"] = False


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
    if ok.sum() < 8:
        return float("nan")
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def run(N=8, period="w", L=52, seed=11):
    E = Engine(period)
    d = E.get(period)
    w = PRESETS["heavy"]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    cases = []
    for code in codes:
        if len(cases) >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < L + 130:
            continue
        i1 = int(rng.integers(int(ok[0]) + L, int(ok[-1]) - 60))
        try:
            r = E.analog(period, code, i1 - L + 1, i1, 0.85, w=w, multi=False)
        except Exception:
            continue
        pp = r.get("predpath") or []
        real = r["target"].get("real") or []
        Q = r.get("percentiles") or {}
        bars = r["target"]["ohlc"]
        if len(pp) < 10 or not real or not bars:
            continue
        last = next((b for b in reversed(bars) if b), None)
        if not last:
            continue
        cases.append(dict(code=code, name=d.names[j0], r=r, pp=pp, real=real,
                          Q=Q, bars=bars, base=last[3],
                          start=d.dates[i1 - L + 1], end=d.dates[i1]))

    print(f"\n{'#':>2} {'股票':<10}{'比对区间':<22}{'13周 预测/实际':>18}"
          f"{'26周 预测/实际':>18}{'52周 预测/实际':>18}{'形状相关':>9}")
    rows = []
    for k, c in enumerate(cases, 1):
        px = c["base"]
        n = min(len(c["pp"]) - 1, len(c["real"]))
        tp = np.array([np.log(b[3] / px) for b in c["real"][:n]])
        pd_ = np.array(c["pp"][1:n + 1])
        cor = sp(pd_, tp)
        out = []
        for W in (13, 26, 52):
            if W >= len(c["pp"]) or W >= len(tp) + 1:
                out.append("   —")
                continue
            p = (np.exp(c["pp"][W]) - 1) * 100
            a = (np.exp(tp[W - 1]) - 1) * 100
            out.append(f"{p:+.1f}% / {a:+.1f}%")
            rows.append((W, p, a))
        print(f"{k:>2} {c['name'][:8]:<10}{c['start']}~{c['end']}  "
              f"{out[0]:>16}{out[1]:>18}{out[2]:>18}{cor:>9.2f}")

    arr = np.array(rows)
    if len(arr):
        d_ = arr[:, 1] - arr[:, 2]
        print(f"\n汇总（{len(arr)} 个点，跨 13/26/52 周）："
              f"平均绝对差 {np.mean(np.abs(d_)):.1f}pt，中位 {np.median(np.abs(d_)):.1f}pt，"
              f"方向一致 {np.mean((arr[:,1]>0)==(arr[:,2]>0))*100:.0f}%")

    # ---- 画图 ----
    nc = min(len(cases), N)
    rows_n = 1 if nc <= 4 else 2
    cols_n = min(4, nc)
    fig, axes = plt.subplots(rows_n, cols_n, figsize=(4.6 * cols_n, 3.4 * rows_n))
    axes = np.atleast_2d(axes)
    for idx in range(rows_n * cols_n):
        ax = axes[idx // cols_n][idx % cols_n]
        if idx >= nc:
            ax.axis("off")
            continue
        c = cases[idx]
        px = c["base"]
        L_ = len(c["bars"])
        xs = np.arange(-L_ + 1, 1)
        cl = np.array([(b[3] if b else np.nan) for b in c["bars"]], dtype=float)
        ax.plot(xs, cl, color="#c0392b", lw=1.4, label="当时K线")
        Q = c["Q"]
        n = min(len(c["pp"]) - 1, len(c["real"]))
        xf = np.arange(0, n + 1)
        if Q.get("10"):
            q10 = px * np.exp(np.array(Q["10"][:n + 1]))
            q90 = px * np.exp(np.array(Q["90"][:n + 1]))
            q25 = px * np.exp(np.array(Q["25"][:n + 1]))
            q75 = px * np.exp(np.array(Q["75"][:n + 1]))
            ax.fill_between(xf, q10, q90, color="#c0392b", alpha=.12, lw=0)
            ax.fill_between(xf, q25, q75, color="#c0392b", alpha=.20, lw=0)
        ax.plot(xf, px * np.exp(np.array(c["pp"][:n + 1])), color="#8e44ad", lw=2.2,
                label="预测路径")
        tr = np.array([px] + [b[3] for b in c["real"][:n]])
        ax.plot(xf, tr, color="#222", lw=1.8, ls="--", label="真实走势")
        ax.axvline(0, color="#888", lw=.8, ls=":")
        a13 = (np.exp(np.log(tr[13] / px)) - 1) * 100 if n >= 13 else float("nan")
        p13 = (np.exp(c["pp"][13]) - 1) * 100 if len(c["pp"]) > 13 else float("nan")
        a26 = (np.exp(np.log(tr[26] / px)) - 1) * 100 if n >= 26 else float("nan")
        p26 = (np.exp(c["pp"][26]) - 1) * 100 if len(c["pp"]) > 26 else float("nan")
        ax.set_title(f"{c['name']}  {c['start']}~{c['end']}\n"
                     f"13周 预{p13:+.0f}% / 实{a13:+.0f}%　26周 预{p26:+.0f}% / 实{a26:+.0f}%",
                     fontsize=9)
        ax.tick_params(labelsize=8)
        ax.grid(alpha=.25)
        if idx == 0:
            ax.legend(fontsize=7.5, loc="upper left")
    fig.suptitle("紫线=预测路径（相似片段平均价格）　黑虚线=该股真实走势　红阴影=相似片段的 10~90 / 25~75 分位",
                 fontsize=11)
    fig.tight_layout()
    outdir = os.path.join(os.path.dirname(HERE), "output")
    os.makedirs(outdir, exist_ok=True)
    out = os.path.join(outdir, "预测对照.png")
    fig.savefig(out, dpi=140)
    print(f"\n图已保存：{out}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 8)
