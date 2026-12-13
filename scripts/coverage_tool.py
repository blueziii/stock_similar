# -*- coding: utf-8 -*-
"""覆盖率校准工具（一个实现，四个脚本共用）。

为什么单独抽出来：V5.0 这轮先后出现了**三次"测量口径与生产不一致"**的坑
（代理带当生产带、训练段取太窄、测量脚本没乘 σ 系数）。把这套流程固定成一处，
以后调带宽只改这里，不会再有"测的和做的不是一回事"。

三个原语：
  · `scan()`      —— 在指定折上测生产带的覆盖率（全局 / 按维度分组），可叠加候选系数；
  · `solve()`     —— 用**训练折**二分求解每个分组（或整档）的 σ 放大系数；
  · `validate()`  —— 用**留出折**验：各组落在 80%±tol 且组间跨度 ≤ span。

生产口径（必须与 `trend/path_band.ewma_band` 一致）：
    σ_eff = ewma_vol(λ 按周期) × cov_scale(档位级，z 文件里) × vol_scale(rv5 分档，z 文件里) × 候选系数
    u_k   = (Lg[i+k] − Lg[i]) / (σ_eff · √k)
    覆盖  = z_lo(k) ≤ u_k ≤ z_hi(k)；z 取**当时那一版**（`z_for`，因果，缺版本就跳过）
"""
import json
import os
import sys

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
from trend.path_band import z_for, vol_scale_for  # noqa: E402
from trend.path_band import ewma_vol as _ewma_vol  # noqa: E402
from trend.upside import struct_features  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402

NOMINAL = 80.0
DIM_NG = {"dur": 3, "size": 5, "vol": 3}
STRIDE = {"d": 10, "w": 3, "m": 1}


class Gear:
    """一个档位的全部素材（面板、σ、z、分组特征）。构造一次，反复 scan。"""

    def __init__(self, period, H, stride=None):
        self.td = TrendData(period)
        d = self.td.d
        self.period, self.H = period, int(H)
        self.T = int(d.T)
        self.stride = int(stride or STRIDE.get(period, 3))
        P = load_or_build_panel(self.td, PANEL_H.get(period, H), self.stride, 40,
                                require_label=False)
        self.didx = np.asarray(P["didx"])
        self.jidx = np.asarray(P["jidx"])
        self.X = np.asarray(P["X"], dtype=np.float32)
        self.S, _ = struct_features(d, self.didx, self.jidx, self.H)
        self.sig = _ewma_vol(d, None)
        self.Lg = np.asarray(d.Lg, dtype=np.float64)
        self.folds = _folds(self.td, self.H, folds=3, stride=self.stride,
                            min_hist=max(24, int(1.5 * H)) if period == "m" else max(80, 2 * H))
        self._grp_cache = {}

    # ---- 分组（全部因果：只用该时点之前的信息；截面分位只用当日）----
    def groups(self, dim):
        if dim in self._grp_cache:
            return self._grp_cache[dim]
        ng = DIM_NG[dim]
        g = np.full(self.didx.size, -1, dtype=np.int8)
        if dim == "vol":
            v = self.S[:, 1]                                   # rv5
            ok = np.isfinite(v)
            if ok.sum() > 100:
                q = np.quantile(v[ok], np.linspace(0, 1, ng + 1)[1:-1])
                g[ok] = np.digitize(v[ok], q)
        elif dim == "size":
            from eval_xs_path_v42 import _load_size
            size = _load_size(self.td, self.didx, self.jidx)
            if size is not None:
                sz = size[self.didx, self.jidx]
                for i in np.unique(self.didx):
                    m = self.didx == i
                    v = sz[m]
                    ok = np.isfinite(v)
                    if ok.sum() >= 10:
                        r = np.argsort(np.argsort(v[ok], kind="stable")) / max(1, ok.sum() - 1)
                        tmp = np.full(int(m.sum()), np.nan)
                        tmp[np.flatnonzero(ok)] = r
                        gg = np.where(np.isfinite(tmp), np.floor(tmp * ng), -1)
                        g[m] = np.clip(gg, -1, ng - 1).astype(np.int8)
        elif dim == "dur":
            from eval_structure_v50 import build as build_struct, _lgbm_reg
            from trend.data import TrendData as _TD
            tb = build_struct(self.td, self.H, self.stride)
            dur = tb["dur"]
            XS = np.clip(np.nan_to_num(np.column_stack([self.X, self.S]), nan=0.0,
                                       posinf=0.0, neginf=0.0), -1e6, 1e6)
            for fd in self.folds:
                tr = (self.didx + self.H <= fd["start"]) & np.isfinite(dur)
                te = (self.didx >= fd["start"]) & (self.didx < fd["end"])
                if tr.sum() < 5000 or te.sum() < 500:
                    continue
                p = _lgbm_reg(XS[tr], dur[tr], XS[te])
                q = np.quantile(p, np.linspace(0, 1, ng + 1)[1:-1])
                g[te] = np.digitize(p, q).astype(np.int8)
        self._grp_cache[dim] = g
        return g

    def fold_rows(self, fo, max_rows, seed=0):
        fd = self.folds[fo]
        rows = np.flatnonzero((self.didx >= fd["start"]) & (self.didx < fd["end"]))
        rows = rows[np.isfinite(self.sig[self.didx[rows], self.jidx[rows]])]
        rows = rows[self.didx[rows] + self.H <= self.T - 1]
        if rows.size > max_rows:
            rng = np.random.default_rng(seed)
            rows = rng.choice(rows, max_rows, replace=False)
            rows.sort()
        return rows


def scan(gear, which_folds, dims=("vol",), extra=None, dim_for_extra="vol", ng_extra=None,
         max_rows=40000, seed=0):
    """测覆盖率。`extra` 是候选系数向量（长度 ng_extra），按 `dim_for_extra` 的分组逐行乘到 σ 上。"""
    acc = {}          # key → [hit, tot]

    def add(key, h, t):
        a = acc.setdefault(key, [0, 0])
        a[0] += int(h)
        a[1] += int(t)

    grp = {dm: gear.groups(dm) for dm in dims}
    if extra is not None and dim_for_extra is not None:
        grp[dim_for_extra] = gear.groups(dim_for_extra)
    for fo in which_folds:
        if fo >= len(gear.folds):
            continue
        rows = gear.fold_rows(fo, max_rows, seed)
        if rows.size < 500:
            continue
        for i in np.unique(gear.didx[rows]):
            zv = z_for(gear.td, gear.H, int(i))
            if zv is None:
                continue
            zl = {int(x["k"]): float(x["z_lo"]) for x in zv["z"]}
            zh = {int(x["k"]): float(x["z_hi"]) for x in zv["z"]}
            m = gear.didx[rows] == i
            sel = rows[m]
            js = gear.jidx[sel]
            base = gear.Lg[i, js]
            sig = gear.sig[i, js] * np.atleast_1d(vol_scale_for(gear.td, gear.H, int(i), js))
            f = np.ones(sel.size)
            if extra is not None:
                if dim_for_extra is None:
                    # 整档（全局）系数：所有行都乘同一个数
                    f = np.full(sel.size, float(np.ravel(extra)[0]))
                else:
                    g = grp[dim_for_extra][sel]
                    for q in range(len(np.ravel(extra))):
                        f = np.where(g == q, float(np.ravel(extra)[q]), f)
            for k in range(1, gear.H + 1):
                lo, hi = zl.get(k), zh.get(k)
                if lo is None or hi is None or not (np.isfinite(lo) and np.isfinite(hi)):
                    continue
                u = (gear.Lg[i + k, js] - base) / (sig * f * np.sqrt(k))
                ok = np.isfinite(u) & (sig > 0)
                hit = ok & (u >= lo) & (u <= hi)
                add(("all", 0), hit.sum(), ok.sum())
                for dm in dims:
                    g = grp[dm][sel]
                    for q in range(DIM_NG[dm]):
                        mm = ok & (g == q)
                        if mm.sum() >= 50:
                            add((dm, q), hit[mm].sum(), mm.sum())

    def cov(key):
        h, t = acc.get(key, [0, 0])
        return (100.0 * h / t) if t else float("nan")

    out = dict(cov_all=cov(("all", 0)), n=acc.get(("all", 0), [0, 0])[1], groups={})
    for dm in dims:
        out["groups"][dm] = [dict(group=q, cov=cov((dm, q)),
                                  n=acc.get((dm, q), [0, 0])[1]) for q in range(DIM_NG[dm])
                             if acc.get((dm, q), [0, 0])[1] > 0]
    return out


def solve(gear, dim, fit_folds, lo=0.7, hi=2.2, target=NOMINAL, tol=0.5, rounds=12):
    """逐分组二分：该组的 σ 放大系数，使该组覆盖率 = target（其它组固定 1）。"""
    ng = DIM_NG[dim]
    sc = np.ones(ng)
    for q in range(ng):
        a, b = lo, hi
        best = 1.0
        for _ in range(rounds):
            mid = 0.5 * (a + b)
            cand = sc.copy()
            cand[q] = mid
            r = scan(gear, fit_folds, dims=(dim,), extra=cand, dim_for_extra=dim)
            gs = {x["group"]: x["cov"] for x in r["groups"][dim]}
            c = gs.get(q, float("nan"))
            if not np.isfinite(c):
                break
            best = mid
            if abs(c - target) <= tol:
                sc[q] = mid
                break
            if c < target:      # 覆盖不足 → 带宽要放大
                a = mid
            else:
                b = mid
        sc[q] = best
    return sc


def validate(gear, dim, hold_folds, sc, tol=5.0, span=5.0, target=NOMINAL):
    raw = scan(gear, hold_folds, dims=(dim,))
    adj = scan(gear, hold_folds, dims=(dim,), extra=sc, dim_for_extra=dim)
    gs_raw = {x["group"]: x["cov"] for x in raw["groups"][dim]}
    gs_adj = {x["group"]: x["cov"] for x in adj["groups"][dim]}
    vals = [v for v in gs_adj.values() if np.isfinite(v)]
    ok = bool(vals) and all(abs(v - target) <= tol for v in vals) and (max(vals) - min(vals)) <= span
    return dict(raw=gs_raw, adj=gs_adj, raw_span=(max(gs_raw.values()) - min(gs_raw.values()))
                if len(gs_raw) > 1 else 0.0,
                adj_span=(max(vals) - min(vals)) if len(vals) > 1 else 0.0, passed=ok)


def write_scale(period, H, kind, payload):
    """把系数写进 z 文件：kind='gear' → cov_scale；kind='vol' → cov_scale_vol。"""
    from trend.path_band import _zfile
    fp = _zfile(period, H)
    if not os.path.exists(fp):
        return None
    j = json.load(open(fp, encoding="utf-8"))
    j["cov_scale" if kind == "gear" else "cov_scale_vol"] = payload
    json.dump(j, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    return fp
