# -*- coding: utf-8 -*-
"""V5.2：**覆盖率固定在 80%、把区间压窄**——比五种波动率估计（大样本版）。

带半宽 = ½(z_hi − z_lo)·σ·√k。覆盖率固定时，宽度只取决于 σ 准不准。
所以这不是调参，而是"换一个更有效的 σ"，看同样的 80% 覆盖能不能用更窄的带实现。

候选（全部因果，只用 t 及之前）：
  · `close` 收盘 EWMA（**现状**）
  · `range` Parkinson（日内 H/L）
  · `gk`    Garman-Klass（O/H/L/C）
  · `blend` close 与 gk 的几何平均
  · `har`   多尺度：√(0.5·σ_fast² + 0.5·σ_slow²)，fast=λ 周期值、slow=λ²

测量口径（重要——上一版样本太小导致抖动，这里改大样本）：
  · 训练段：取折起点之前**全部**时点（每隔 stride 抽一根），随机抽到约 40 万行，
    逐 k 算 u = ΔL/(σ√k) 的 10%/90% 分位（**流式，不存全量**）；
  · 测试段：同样约 40 万行；
  · 用**一个**全局系数 s 二分把测试覆盖标到 80%（模拟生产的 cov_scale），再比平均半宽；
  · 判据：三折都更窄（≤0.97）且覆盖率 80%±1pt。
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "web")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import warnings  # noqa: E402
warnings.filterwarnings("ignore")

from trend.data import TrendData  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from trend.path_band import LAM_BY_PERIOD  # noqa: E402

LN2 = np.log(2.0)
GEARS = [("w", 26), ("w", 13), ("d", 20), ("d", 60), ("m", 12)]
NOMINAL = 80.0
ROWS = 400000


def _ewma(v, lam):
    T, N = v.shape
    var = np.full(N, np.nan)
    out = np.full((T, N), np.nan)
    for t in range(T):
        x = v[t]
        ok = np.isfinite(x)
        var = np.where(~np.isfinite(var) & ok, x, var)
        var = np.where(ok & np.isfinite(var), lam * var + (1 - lam) * x, var)
        out[t] = np.sqrt(np.maximum(var, 0.0))
    return out


def build_sigmas(td):
    d = td.d
    lam = float(LAM_BY_PERIOD.get(d.period, 0.94))
    Lg = np.asarray(d.Lg, dtype=np.float64)
    r = np.diff(Lg, axis=0)
    T, N = Lg.shape
    v_close = np.vstack([np.full((1, N), np.nan), r ** 2])
    s_close = _ewma(v_close, lam)
    s_slow = _ewma(v_close, min(0.999, lam ** 2))
    o = np.asarray(d.ohlc, dtype=np.float64)
    hi, lo, op, cl = o[:, :, 1].T, o[:, :, 2].T, o[:, :, 0].T, o[:, :, 3].T
    okr = (hi > 0) & (lo > 0) & (hi >= lo)
    hl = np.where(okr, np.log(np.where(okr, hi / np.maximum(lo, 1e-12), 1.0)) ** 2, np.nan)
    okc = (op > 0) & (cl > 0)
    co = np.where(okc, np.log(np.where(okc, cl / np.maximum(op, 1e-12), 1.0)) ** 2, np.nan)
    s_pk = _ewma(hl / (4.0 * LN2), lam)
    v_gk = np.where(0.5 * hl - (2.0 * LN2 - 1.0) * co > 0,
                    0.5 * hl - (2.0 * LN2 - 1.0) * co, np.nan)
    s_gk = _ewma(v_gk, lam)
    per = {"d": 1, "w": 5, "m": 21}.get(d.period, 1)
    if per > 1:
        for a in (s_close, s_slow, s_pk, s_gk):
            a *= np.sqrt(per)
    return dict(close=s_close, range=s_pk, gk=s_gk,
                blend=np.sqrt(np.maximum(s_close * s_gk, 0.0)),
                har=np.sqrt(0.5 * s_close ** 2 + 0.5 * s_slow ** 2))


def _sample_pairs(times, N, target, rng):
    """在 (t, j) 网格上抽样到约 target 行。"""
    times = np.asarray(times)
    if times.size == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    need_t = max(1, int(np.ceil(target / max(1, N))))
    if need_t < times.size:
        times = rng.choice(times, need_t, replace=False)
        times.sort()
    j = np.tile(np.arange(N), times.size)
    t = np.repeat(times, N)
    if t.size > target:
        sel = rng.choice(t.size, target, replace=False)
        t, j = t[sel], j[sel]
    return t, j


def train_z(sig, Lg, T, t_idx, N, H, rng):
    """训练段：逐 k 求 u 的 10%/90% 分位。"""
    t, j = _sample_pairs(t_idx, N, ROWS, rng)
    base = Lg[t, j]
    s0 = sig[t, j]
    ok0 = np.isfinite(base) & np.isfinite(s0) & (s0 > 0)
    z = {}
    for k in range(1, H + 1):
        idx = t + k
        ok = ok0 & (idx <= T - 1)
        fut = Lg[np.clip(idx, 0, T - 1), j]
        u = np.where(ok, (fut - base) / (s0 * np.sqrt(k)), np.nan)
        u = u[np.isfinite(u)]
        z[k] = ((float(np.quantile(u, 0.10)), float(np.quantile(u, 0.90)))
                if u.size >= 5000 else (-1.2816, 1.2816))
    return z


def test_stats(sig, Lg, T, t_idx, N, H, z, s_mult, rng):
    t, j = _sample_pairs(t_idx, N, ROWS, rng)
    base = Lg[t, j]
    s0 = sig[t, j]
    p0 = np.exp(base)
    ok0 = np.isfinite(base) & np.isfinite(s0) & (s0 > 0) & np.isfinite(p0)
    hit = tot = 0
    wsum, wn = 0.0, 0
    for k in range(1, H + 1):
        lo, hi = z[k][0] * s_mult, z[k][1] * s_mult
        idx = t + k
        ok = ok0 & (idx <= T - 1)
        fut = Lg[np.clip(idx, 0, T - 1), j]
        u = np.where(ok, (fut - base) / (s0 * np.sqrt(k)), np.nan)
        m = np.isfinite(u)
        if not m.any():
            continue
        hit += int(np.sum(m & (u >= lo) & (u <= hi)))
        tot += int(m.sum())
        half = 0.5 * (hi - lo) * s0[m] * np.sqrt(k) / p0[m] * 100.0
        wsum += float(np.mean(half))
        wn += 1
    return 100.0 * hit / max(1, tot), (wsum / max(1, wn))


def run(period, H, verbose=True, seed=0):
    td = TrendData(period)
    d = td.d
    T, N = int(d.T), int(d.N)
    stride = {"d": 10, "w": 3, "m": 1}[period]
    sigs = build_sigmas(td)
    Lg = np.asarray(d.Lg, dtype=np.float64)
    rng = np.random.default_rng(seed)
    folds = _folds(td, H, folds=3, stride=stride,
                   min_hist=max(24, int(1.5 * H)) if period == "m" else max(80, 2 * H))
    out = []
    for fd in folds:
        tr = np.arange(0, max(1, int(fd["start"]) - H), stride)
        te = np.arange(int(fd["start"]), int(fd["end"]), stride)
        if tr.size < 20 or te.size < 10:
            continue
        res = {}
        for name, sig in sigs.items():
            z = train_z(sig, Lg, T, tr, N, H, np.random.default_rng(seed))
            a, b = 0.6, 2.5
            for _ in range(16):
                mid = 0.5 * (a + b)
                cov, _w = test_stats(sig, Lg, T, te, N, H, z, mid, np.random.default_rng(seed))
                if cov < NOMINAL:
                    a = mid
                else:
                    b = mid
            s = 0.5 * (a + b)
            cov, w = test_stats(sig, Lg, T, te, N, H, z, s, np.random.default_rng(seed))
            res[name] = dict(cov=cov, half_width_pct=w, scale=s)
        out.append(dict(idx=int(fd["idx"]),
                        test=(str(d.dates[int(fd["start"])]), str(d.dates[int(fd["end"]) - 1])),
                        res=res))
        if verbose:
            print("\n  ── %s H=%d 折 %d（%s~%s）" % (period, H, fd["idx"],
                                                  d.dates[int(fd["start"])],
                                                  d.dates[int(fd["end"]) - 1]), flush=True)
            print("     %-7s %8s %11s %9s" % ("σ", "覆盖率", "平均半宽%", "相对现状"))
            base = res["close"]["half_width_pct"]
            for name in ("close", "range", "gk", "blend", "har"):
                v = res[name]
                print("     %-7s %7.1f%% %11.3f %9s" % (name, v["cov"], v["half_width_pct"],
                                                        "—" if name == "close" else
                                                        "%+.1f%%" % (100 * (v["half_width_pct"] / base - 1))),
                      flush=True)
    return dict(period=period, H=H, folds=out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="")
    ap.add_argument("--H", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    gears = [(a.period, a.H)] if (a.period and a.H) else GEARS
    pg = Progress(total=len(gears), label="进度")
    t0 = time.time()
    outs = []
    for p, h in gears:
        r = run(p, h)
        if r["folds"]:
            outs.append(r)
        pg.tick(extra="（%s H=%d）" % (p, h))
    fp = a.out or os.path.join(ROOT, "data", "trend", "band_width_v52.json")
    json.dump(outs, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pg.finish("带宽对比跑完")

    print("\n" + "=" * 100)
    print("  V5.2 判据：覆盖率 80%±1pt 且三折都比现状窄（宽度比 ≤0.97）")
    print("=" * 100)
    for r in outs:
        for name in ("range", "gk", "blend", "har"):
            ratios, covs = [], []
            for f in r["folds"]:
                b, v = f["res"]["close"], f["res"][name]
                ratios.append(v["half_width_pct"] / b["half_width_pct"])
                covs.append(v["cov"])
            win = sum(1 for x in ratios if x <= 0.97)
            avg = float(np.mean(ratios))
            okc = all(abs(c - NOMINAL) <= 1.0 for c in covs)
            print("  %s H=%-3d %-6s 宽度比 %s 均值 %.3f（窄 %.1f%%）  %s"
                  % (r["period"], r["H"], name, " ".join("%.3f" % x for x in ratios), avg,
                     100 * (1 - avg), "✔ 通过" if (win == len(ratios) and okc) else "✗"))
    print("\n结果写入 %s（用时 %s）" % (fp, fmt_sec(time.time() - t0)))


if __name__ == "__main__":
    main()
