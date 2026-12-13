# -*- coding: utf-8 -*-
"""P2：**S2（趋势剩余持续时间）的增量信息检验**——它到底比"波动率"多给了什么？

S2 已证明"20 期动量符号还能维持多少期"可预测（MAE 改善 20~28%，两档位 × 两基线 3/3 折）。
但必须排除一种可能：**它只是波动率自相关的另一种说法**。所以这组基线是层层加码的：

| 基线 | 用到的信息 | 说明 |
|---|---|---|
| C0 | 全训练段中位 | 无信息 |
| C_own | 该股自己训练段中位 | 个股层面无信息 |
| C_vol | 训练段**波动状态三分位**内中位 | 只有波动率信息 |
| C_vol_own | 该股 × 波动状态 内中位 | 波动率 + 个股 |
| C_struct | 训练段**结构类型（KMeans 8）**内中位 | 结构类别信息 |
| M_vol | LightGBM，**只给波动类特征** | 波动率的最强形态 |
| M_s2 | LightGBM，面板 42 + 结构 6（S2 本体） | 完整信息 |

判据（预注册）：M_s2 要**同时**显著优于 C_vol、C_vol_own、C_struct 和 M_vol
（三折都更好 + 日期块 bootstrap 95%CI 上界<0 + Holm），才算"在波动率之外有增量"。
另外报三折 × 行业 × 波动状态的分组稳定性。

用法：
    python scripts/audit_s2_increment.py            # w H=26 与 d H=20
    python scripts/audit_s2_increment.py --period w --H 26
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
from trend.upside import struct_features  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from eval_xs_path_v42 import _boot_diff, _holm, _load_industry  # noqa: E402
from eval_structure_v50 import build as build_struct, _lgbm_reg  # noqa: E402

CFG = [("w", 26, 3), ("d", 20, 10)]
VOL_COLS = ("rv5", "rv_ratio")          # 结构里的波动两维
NCLU = 8


def _groups(x, ng):
    g = np.full(len(x), -1, dtype=np.int8)
    ok = np.isfinite(x)
    if ok.sum() < ng * 50:
        return g
    q = np.quantile(x[ok], np.linspace(0, 1, ng + 1)[1:-1])
    g[ok] = np.digitize(x[ok], q)
    return g


def _cond_median(vec_tr, y_tr, vec_te, fallback):
    out = np.full(vec_te.size, fallback)
    for gi in np.unique(vec_tr):
        if gi < 0:
            continue
        m = vec_tr == gi
        if m.sum() >= 50:
            out[vec_te == gi] = float(np.median(y_tr[m]))
    return out


def run(period="w", H=26, stride=3, seed=0, verbose=True, pg=None):
    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, PANEL_H.get(period, H), stride, 40, require_label=False)
    X = np.asarray(P["X"], dtype=np.float32)
    didx, jidx = np.asarray(P["didx"]), np.asarray(P["jidx"])
    S, _ = struct_features(d, didx, jidx, H)
    XS = np.clip(np.nan_to_num(np.column_stack([X, S]), nan=0.0, posinf=0.0, neginf=0.0),
                 -1e6, 1e6)
    Xv = np.clip(np.nan_to_num(S[:, [1, 2]], nan=0.0, posinf=0.0, neginf=0.0), -1e6, 1e6)
    tb = build_struct(td, H, stride)
    dur = tb["dur"]
    ind = _load_industry(td)
    ind_row = ind[jidx] if ind is not None else np.zeros(len(jidx), dtype=np.int16)
    vol_state = _groups(S[:, 1], 3)

    res = dict(period=period, H=H, stride=stride, folds=[])
    for fd in _folds(td, H, folds=3, stride=stride, min_hist=max(80, 2 * H)):
        tr = (didx + H <= fd["cal_start"]) & np.isfinite(dur)
        te = (didx >= fd["start"]) & (didx < fd["end"]) & np.isfinite(dur)
        if tr.sum() < 15000 or te.sum() < 2000:
            continue
        y_tr, y_te = dur[tr], dur[te]
        te_rows = np.flatnonzero(te)
        # ---- 基线 ----
        med = float(np.median(y_tr))
        own = np.array([np.median(y_tr[jidx[tr] == j]) if (jidx[tr] == j).sum() >= 30 else med
                        for j in jidx[te]])
        c_vol = _cond_median(vol_state[tr], y_tr, vol_state[te], med)
        key_tr = jidx[tr].astype(np.int64) * 10 + (vol_state[tr] + 1)
        key_te = jidx[te].astype(np.int64) * 10 + (vol_state[te] + 1)
        c_vol_own = _cond_median(key_tr, y_tr, key_te, med)
        # 结构类别：KMeans(8) 只用训练段拟合
        from sklearn.cluster import KMeans
        Sz = np.clip(np.nan_to_num(S, nan=0.0), -6, 6)
        mu_, sd_ = Sz[tr].mean(axis=0), Sz[tr].std(axis=0)
        sd_[sd_ < 1e-9] = 1.0
        Sz = (Sz - mu_) / sd_
        sub = np.flatnonzero(tr)
        rng = np.random.default_rng(seed)
        if sub.size > 60000:
            sub = rng.choice(sub, 60000, replace=False)
        cl = KMeans(n_clusters=NCLU, random_state=seed, n_init=10).fit(Sz[sub]).predict(Sz)
        c_struct = _cond_median(cl[tr], y_tr, cl[te], med)
        # ---- 模型 ----
        m_vol = _lgbm_reg(Xv[tr], y_tr, Xv[te], seed=seed)
        m_s2 = _lgbm_reg(XS[tr], y_tr, XS[te], seed=seed)
        preds = dict(C0=np.full(y_te.size, med), C_own=own, C_vol=c_vol,
                     C_vol_own=c_vol_own, C_struct=c_struct, M_vol=m_vol, M_s2=m_s2)
        base = np.abs(preds["C0"] - y_te)
        stats = {}
        ps, names = [], []
        cand = ("C_own", "C_vol", "C_vol_own", "C_struct", "M_vol", "M_s2")
        for v in cand:
            e = np.abs(preds[v] - y_te)
            diff = e - base
            lo, hi, p = _boot_diff(didx[te], diff, seed=seed)
            stats[v] = dict(mae=float(e.mean()), delta=float(diff.mean()),
                            lo=lo, hi=hi, p=p)
            ps.append(min(p, 1.0))
            names.append(v)
        hol = dict(zip(names, _holm(np.array(ps))))
        for v in stats:
            stats[v]["holm"] = float(hol.get(v, float("nan")))
        # ---- 增量：M_s2 直接对比各基线 ----
        inc = {}
        for v in ("C_vol", "C_vol_own", "C_struct", "M_vol"):
            diff = np.abs(m_s2 - y_te) - np.abs(preds[v] - y_te)
            lo, hi, p = _boot_diff(didx[te], diff, seed=seed)
            inc[v] = dict(delta=float(diff.mean()), lo=lo, hi=hi, p=p)
        # ---- 稳定性拆解（M_s2 vs C_vol）----
        dv = inc["C_vol"]["delta"] and (np.abs(m_s2 - y_te) - np.abs(c_vol - y_te))
        by = {}
        for name, vec in (("vol", vol_state[te]), ("ind", ind_row[te])):
            acc = {}
            for gi in np.unique(vec):
                m = vec == gi
                if gi < 0 or m.sum() < 200:
                    continue
                acc[int(gi)] = dict(n=int(m.sum()), delta=float(dv[m].mean()))
            by[name] = acc
        res["folds"].append(dict(idx=int(fd["idx"]), n_tr=int(tr.sum()), n_te=int(te.sum()),
                                 test=(str(d.dates[int(fd["start"])]),
                                       str(d.dates[int(fd["end"]) - 1])),
                                 stats=stats, inc=inc, by=by))
        if verbose:
            print("\n  ── S2 %s H=%d 折 %d：训练 %d / 测试 %d" % (period, H, fd["idx"],
                                                            tr.sum(), te.sum()), flush=True)
            print("     %-10s %8s %8s %8s %7s %7s" % ("方法", "MAE", "ΔvsC0", "p", "Holm", ""))
            for v in ("C_own", "C_vol", "C_vol_own", "C_struct", "M_vol", "M_s2"):
                s2 = stats[v]
                print("     %-10s %8.3f %+8.3f %8.3f %7.3f" % (v, s2["mae"], s2["delta"],
                                                             s2["p"], s2["holm"]), flush=True)
            print("     M_s2 相对各基线的增量：" + "  ".join(
                "%s %+.3f(p=%.3f)" % (k, v["delta"], v["p"]) for k, v in inc.items()), flush=True)
            print("     波动分组 Δ：" + "  ".join("%+.3f" % v["delta"]
                                                for v in by["vol"].values()), flush=True)
        if pg is not None:
            pg.tick(extra="（S2 %s H=%d 折%d）" % (period, H, fd["idx"]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="")
    ap.add_argument("--H", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfgs = [(a.period, a.H, 3 if a.period != "d" else 10)] if (a.period and a.H) else CFG
    pg = Progress(total=len(cfgs) * 3, label="进度")
    t0 = time.time()
    out = []
    for p, h, st in cfgs:
        r = run(p, h, st, pg=pg)
        if r["folds"]:
            out.append(r)
    fp = a.out or os.path.join(ROOT, "data", "trend", "s2_increment.json")
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pg.finish("S2 增量检验跑完")

    print("\n" + "=" * 100)
    print("  P2 判据：M_s2 要在三折都显著优于 C_vol / C_vol_own / C_struct / M_vol（CI 上界<0）")
    print("=" * 100)
    for r in out:
        for v in ("C_vol", "C_vol_own", "C_struct", "M_vol"):
            ds = [f["inc"][v]["delta"] for f in r["folds"]]
            sig = [f["inc"][v]["hi"] < 0 for f in r["folds"]]
            n = len(ds)
            ok = (n >= 2 and all(x < 0 for x in ds) and all(sig))
            print("  %s H=%-3d vs %-9s 三折 Δ %s → 显著 %d/%d  %s"
                  % (r["period"], r["H"], v, " ".join("%+.3f" % x for x in ds),
                     sum(sig), n, "✔ 有增量" if ok else "✗ 无增量"))
    print("\n结果写入 %s（用时 %s）" % (fp, fmt_sec(time.time() - t0)))


if __name__ == "__main__":
    main()
