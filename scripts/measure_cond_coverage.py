# -*- coding: utf-8 -*-
"""校准之后的**条件覆盖率**：80% 是不是对所有组都成立？
（口径实现见 `scripts/coverage_tool.py`（本脚本保留分折明细输出））

A+C 已经把每个档位的**全局**覆盖率校准到 80%（13 个档位实测 ±2.1pt）。
但"全局 80%"不等于"每一类股票都 80%"——如果小市值组只有 70%，页面上写 80% 仍然误导。
本脚本按三个维度切组，逐组测生产带的**样本外实测覆盖率**：

  1. **预测的剩余趋势时长**（S2 的产物，V5.0 唯一通过的信号）三分位——它到底有没有用；
  2. **市值**五分位（用 `fundamentals.shares` × 收盘，PIT）；
  3. **波动状态**（vol20 的自参照 z）：低波 / 中 / 高波。

判据（预注册）：任一组覆盖率偏离名义 80% 超过 **5pt** 就算"条件不齐"，需要分组校准；
若所有组都在 5pt 内 → 条件齐，S2 不用于带宽，页面也可以安心说 80%。

用法：
    python scripts/measure_cond_coverage.py                 # w_26 / w_13 / d_20 / d_60 / m_12
    python scripts/measure_cond_coverage.py --period w --H 26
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
from trend.path_predict import load_or_build_panel, PANEL_H  # noqa: E402
from trend.path_band import z_for, vol_scale_for, ewma_vol as _ewma_vol  # noqa: E402
from trend.upside import struct_features  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from eval_xs_path_v42 import _load_size  # noqa: E402
from eval_structure_v50 import build as build_struct, _lgbm_reg  # noqa: E402

NOMINAL = 80.0
TOL = 5.0
MAX_ROWS = 40000
GEARS = [("w", 26), ("w", 13), ("d", 20), ("d", 60), ("m", 12)]


def _groups(x, ng):
    """按分位切 ng 组（NaN → −1）。"""
    g = np.full(len(x), -1, dtype=np.int8)
    ok = np.isfinite(x)
    if ok.sum() < ng * 50:
        return g
    q = np.quantile(x[ok], np.linspace(0, 1, ng + 1)[1:-1])
    g[ok] = np.digitize(x[ok], q)
    return g


def measure(period, H, seed=0, verbose=True):
    td = TrendData(period)
    d = td.d
    T = int(d.T)
    stride = {"d": 10, "w": 3, "m": 1}[period]
    P = load_or_build_panel(td, PANEL_H.get(period, H), stride, 40, require_label=False)
    didx, jidx = np.asarray(P["didx"]), np.asarray(P["jidx"])
    X = np.asarray(P["X"], dtype=np.float32)
    S, _ = struct_features(d, didx, jidx, H)
    XS = np.clip(np.nan_to_num(np.column_stack([X, S]), nan=0.0, posinf=0.0, neginf=0.0),
                 -1e6, 1e6)
    sig = _ewma_vol(d, None)
    Lg = np.asarray(d.Lg, dtype=np.float64)
    tb = build_struct(td, H, stride)
    dur = tb["dur"]
    size = _load_size(td, didx, jidx)
    sz = size[didx, jidx] if size is not None else np.full(didx.size, np.nan)
    rng = np.random.default_rng(seed)
    min_hist = max(24, int(1.5 * H)) if period == "m" else max(80, 2 * H)

    hits = {}     # key → [hit, tot]
    def add(key, h, t):
        a = hits.setdefault(key, [0, 0])
        a[0] += int(h); a[1] += int(t)

    for fd in _folds(td, H, folds=3, stride=stride, min_hist=min_hist):
        tr = (didx + H <= fd["start"]) & np.isfinite(dur)
        te = (didx >= fd["start"]) & (didx < fd["end"])
        rows = np.flatnonzero(te)
        rows = rows[np.isfinite(sig[didx[rows], jidx[rows]])]
        rows = rows[didx[rows] + H <= T - 1]
        if rows.size < 500 or tr.sum() < 5000:
            continue
        if rows.size > MAX_ROWS:
            rows = rng.choice(rows, MAX_ROWS, replace=False)
            rows.sort()
        # 1) 预测剩余趋势时长（只用训练段拟合）
        p_dur_all = _lgbm_reg(XS[tr], dur[tr], XS)
        g_dur = _groups(p_dur_all[rows], 3)
        # 2) 市值五分位（当日截面）
        szr = np.full(rows.size, np.nan)
        for i in np.unique(didx[rows]):
            m = didx[rows] == i
            v = sz[rows][m]
            ok = np.isfinite(v)
            if ok.sum() >= 10:
                r = np.argsort(np.argsort(v[ok], kind="stable")) / max(1, ok.sum() - 1)
                tmp = np.full(m.sum(), np.nan)
                tmp[np.flatnonzero(ok)] = r
                szr[m] = tmp
        g_sz = np.clip(np.floor(szr * 5), 0, 4)
        g_sz[~np.isfinite(szr)] = -1
        # 3) 波动状态
        g_vol = _groups(struct_features(d, didx[rows], jidx[rows], H)[0][:, 1], 3)

        for i in np.unique(didx[rows]):
            zv = z_for(td, H, int(i))
            if zv is None:
                continue
            zl = {int(q["k"]): float(q["z_lo"]) for q in zv["z"]}
            zh = {int(q["k"]): float(q["z_hi"]) for q in zv["z"]}
            sel_mask = didx[rows] == i
            sel = rows[sel_mask]
            base = Lg[i, jidx[sel]]
            gd, gs, gv = g_dur[sel_mask], g_sz[sel_mask], g_vol[sel_mask]
            for k in range(1, H + 1):
                lo, hi = zl.get(k), zh.get(k)
                if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
                    continue
                # σ 也要乘上"波动状态"调整（与生产出带一致，否则测的不是同一条带）
                vs = np.atleast_1d(vol_scale_for(td, H, int(i), jidx[sel]))
                u = (Lg[i + k, jidx[sel]] - base) / (sig[i, jidx[sel]] * vs * np.sqrt(k))
                ok = np.isfinite(u)
                hit = ok & (u >= lo) & (u <= hi)
                add(("all", 0), hit.sum(), ok.sum())
                for g, dim in ((gd, "dur"), (gs, "size"), (gv, "vol")):
                    for q in range(5):
                        m = ok & (g == q)
                        if m.sum() >= 50:
                            add((dim, q), hit[m].sum(), m.sum())

    if not hits:
        return None
    tot_all = hits[("all", 0)]
    cov_all = 100.0 * tot_all[0] / max(1, tot_all[1])
    out = dict(period=period, H=int(H), nominal=NOMINAL, cov_all=cov_all,
               n=tot_all[1], groups={})
    for (dim, q), (h, t) in hits.items():
        if dim == "all":
            continue
        out["groups"].setdefault(dim, []).append(dict(group=int(q), cov=100.0 * h / max(1, t), n=int(t)))
    if verbose:
        print("\n  %s H=%-3d 全局 %.1f%%（n=%d）" % (period, H, cov_all, tot_all[1]), flush=True)
        for dim, tag, ng in (("dur", "预测持续时长", 3), ("size", "市值", 5), ("vol", "波动状态", 3)):
            gs = sorted([g for g in out["groups"].get(dim, [])], key=lambda x: x["group"])
            if not gs:
                continue
            line = " ".join("g%d %.1f%%" % (g["group"] + 1, g["cov"]) for g in gs)
            worst = max(abs(g["cov"] - NOMINAL) for g in gs)
            flag = "" if worst <= TOL else "  ← 超 %.0fpt" % TOL
            print("     %-12s %s（最大偏离 %.1fpt）%s" % (tag, line, worst, flag), flush=True)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="")
    ap.add_argument("--H", type=int, default=0)
    ap.add_argument("--out", default=os.path.join(ROOT, "data", "trend", "band_cond_coverage.json"))
    a = ap.parse_args()
    gears = [(a.period, a.H)] if (a.period and a.H) else GEARS
    pg = Progress(total=len(gears), label="进度")
    t0 = time.time()
    store = {}
    if os.path.exists(a.out):
        try:
            store = json.load(open(a.out, encoding="utf-8"))
        except Exception:  # noqa: BLE001
            store = {}
    print("条件覆盖率（名义 %.0f%%，容差 ±%.0fpt）" % (NOMINAL, TOL), flush=True)
    bad = []
    for p, h in gears:
        r = measure(p, h)
        if r:
            store["%s_%d" % (p, h)] = r
            for dim, gs in r["groups"].items():
                for g in gs:
                    if abs(g["cov"] - NOMINAL) > TOL:
                        bad.append(("%s_%d" % (p, h), dim, g["group"] + 1, g["cov"]))
        pg.tick(extra="（%s H=%d）" % (p, h))
    pg.finish("条件覆盖测完")
    json.dump(store, open(a.out, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("\n结果写入 %s（用时 %s）" % (a.out, fmt_sec(time.time() - t0)), flush=True)
    if bad:
        print("\n超容差的分组：")
        for g, dim, q, c in bad:
            print("  %s %s 第%d组 %.1f%%" % (g, dim, q, c))
    else:
        print("\n所有分组都在 ±%.0fpt 内 → 条件齐，带宽不需要再分组校准。" % TOL)
    return 0


if __name__ == "__main__":
    sys.exit(main())
