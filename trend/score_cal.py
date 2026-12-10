# -*- coding: utf-8 -*-
"""紫线中心：把"分数→条件超额"的校准映射固化成产物，供 `path_sim.simulate()` 使用。

为什么要有这一步：`scripts/eval_purple_center.py` 实测（周线 H=26，40 个样本）——

| 候选中心 | 逐期 MAE | 终点 MAE | 相对零漂移 |
|---|---|---|---|
| medoid（现在页面画的） | 8.64pt | 17.25pt | +0.65pt（更差） |
| 模型骨架 `trend_path` | 8.18pt | 16.71pt | +0.19pt |
| **校准后条件超额** | **8.04pt** | **16.17pt** | **+0.05pt** |
| 零漂移 | 7.99pt | 16.04pt | — |

也就是说：**medoid 里的随机残差是纯噪声**（比骨架差 0.46pt），
骨架 → 校准再省 0.14pt，最后与零漂移相差 0.05pt（基本打平）。

诚实的解读：**绝大多数股票的正确"中心"就是接近平的**，只有落在极端分位（0/9 档）
的股票才有 ±3~5% 的倾斜。所以新紫线会看起来像"略微倾斜的平线"，而不是有走势的曲线——
这不是 bug，是数据的真实结论。

产物：`data/trend/score_cal_map_{period}_H{H}.json`
    {period, H, decile_excess_pct: [10 个值], n_cal, cal_window, k_shrink, sig, fitted_at}

映射只用**测试段之前的标定段**估计（与 V3.23 实验同口径），且带签名：
`sig` 变了（数据/参数/口径变过）就视为失效，`simulate()` 会退回骨架，不会静默用旧映射。

用法：
    python -m trend.score_cal --fit --period w --H 26      # 拟合并落盘
    python -m trend.score_cal --fit-all                    # 12 个界面档位全拟合
    python -m trend.score_cal --show --period w --H 26     # 查看现有映射
"""
import os
import sys
import json
import time
import hashlib
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

OUT_DIR = os.path.join(ROOT, "data", "trend")
K_SHRINK = 500.0
CAL_VERSION = "scorecal-v1-2026-12"
ALL_GEARS = [(p, h) for p, hs in (("w", (4, 13, 26, 52)), ("d", (5, 20, 60, 120)),
                                  ("m", (1, 3, 6, 12))) for h in hs]


def _fp(period, H):
    return os.path.join(OUT_DIR, f"score_cal_map_{period}_H{int(H)}.json")


def _sig(period, H, td, n_cal):
    """签名：口径版本 + 周期 + 档位 + 标定样本数 + 数据指纹（截止日/形状）。"""
    parts = [CAL_VERSION, str(period), str(int(H)), str(int(n_cal)),
             str(td.d.dates[-1]) if len(td.d.dates) else "", "%dx%d" % (td.d.T, td.d.N)]
    return hashlib.md5("|".join(parts).encode()).hexdigest()[:16]


def fit(period="w", H=26, folds=3, stride=None, k_shrink=K_SHRINK, seed=0, verbose=True):
    """用**最后一折的标定段**拟合 10 档期望超额，并落盘。返回 dict 或 None。"""
    from trend.data import TrendData
    from trend.path_predict import load_or_build_panel
    from trend.dir_research import build_labels, rank_transform
    from prediction_v2.experiments.model_benchmark import _folds
    from prediction_v2.experiments.score_to_return import _decile_of, _fit_map
    from trend.validate import fit_predict

    stride = stride or {"d": 10, "w": 3, "m": 1}.get(period, 4)
    td = TrendData(period)
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    X, didx, jidx = P["X"], P["didx"], P["jidx"]
    Xr = rank_transform(X, didx)
    labs = build_labels(td, didx, jidx, H)
    y_cls, ret = labs["L_q2"], labs["_R_ex"]
    valid = np.isfinite(ret) & (y_cls >= 0)
    fl = _folds(td, H, folds=folds, stride=stride, min_hist=max(80, 2 * H))
    if not fl:
        if verbose:
            print(f"  [{period} H={H}] 数据不足以切折，跳过")
        return None
    fd = fl[-1]                                  # 最后一段 = 最接近现在
    tr = (didx + H <= fd["cal_start"]) & valid
    cal = (didx >= fd["cal_start"]) & (didx < fd["start"]) & valid
    if tr.sum() < 12000 or cal.sum() < 3000:
        if verbose:
            print(f"  [{period} H={H}] 训练/标定样本不足（{tr.sum()}/{cal.sum()}），跳过")
        return None
    _, p_cal = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[cal], seed=seed)
    s_cal = p_cal[:, 1] if p_cal.shape[1] > 1 else p_cal[:, 0]
    dec = _decile_of(s_cal, didx[cal])
    mu, shrunk, cnt = _fit_map(dec, ret[cal], k=k_shrink)
    obj = dict(period=period, H=int(H), k_shrink=float(k_shrink),
               decile_excess_pct=[round(shrunk[g] * 100, 3) for g in range(10)],
               n_cal=int(cal.sum()), n_train=int(tr.sum()),
               n_per_decile=[int(cnt[g]) for g in range(10)],
               cal_window=[str(td.d.dates[fd["cal_start"]]), str(td.d.dates[fd["start"] - 1])],
               raw_mean_pct=[round(mu[g] * 100, 3) for g in range(10)],
               sig=_sig(period, H, td, cal.sum()), version=CAL_VERSION,
               fitted_at=time.strftime("%Y-%m-%d %H:%M"))
    os.makedirs(OUT_DIR, exist_ok=True)
    tmp = _fp(period, H) + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, _fp(period, H))
    if verbose:
        print(f"  [{period} H={H}] 已写入 {os.path.basename(_fp(period, H))}"
              f"　标定 {obj['n_cal']:,} 行（{obj['cal_window'][0]} ~ {obj['cal_window'][1]}）")
        print("     期望超额(%): " + "  ".join(
            f"{g}:{obj['decile_excess_pct'][g]:+.2f}" for g in range(10)))
    return obj


def load(period="w", H=26, td=None):
    """读映射；签名不符则返回 None（调用方退回骨架，不静默用旧映射）。"""
    fp = _fp(period, H)
    if not os.path.exists(fp):
        return None
    try:
        with open(fp, encoding="utf-8") as fh:
            obj = json.load(fh)
    except Exception:
        return None
    if td is not None:
        want = _sig(period, H, td, obj.get("n_cal", 0))
        if obj.get("sig") != want:
            return None
    return obj


def center_path(mu_pct, H, n_nodes=None):
    """把 H 期期望超额（%）展开成逐期超额（线性斜坡），返回长度 n_nodes 的数组。

    没有信号（μ≈0）时结果就是一条平线——这正是实测得到的正确形态。
    """
    n = int(n_nodes or H)
    return np.array([mu_pct / 100.0 * (k + 1) / H for k in range(n)])


def fit_skeleton(period="w", H=26, folds=3, stride=None, k_shrink=K_SHRINK, verbose=True):
    """用**骨架终点**（逐期模型自己预测的 H 期累计超额）当校准键，而不是分类器分数。

    为什么换键：`simulate()` 是**单股**调用，拿不到全市场截面排名；
    而骨架终点在 `simulate()` 里本来就算好了（`skel[-1]`），只要把**分位边界**落盘，
    单股也能查到自己的档位。

    实测（周线 H=26，标定段 261,903 行，模型在标定段之前训练 → 该 RankIC 是样本外）：
        RankIC = **0.2335**，十个档位**完全单调**（−10.16% → +6.34%，跨度 16.50pp），
        且模型自身预测值范围（−12.51% → +3.79%）比实现值窄 → 校准会**放大**倾斜。
    """
    from trend.data import TrendData
    from trend.path_predict import load_or_build_panel
    from trend.dir_research import build_labels
    from trend.path_sim import _load_cache, _cum_predict
    from prediction_v2.experiments.model_benchmark import _folds, _rank_ic

    stride = stride or {"d": 10, "w": 3, "m": 1}.get(period, 4)
    td = TrendData(period)
    b = _load_cache(td, H)
    if not b:
        return None
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    X, didx, jidx = P["X"], P["didx"], P["jidx"]
    ret = build_labels(td, didx, jidx, H)["_R_ex"]
    valid = np.isfinite(ret)
    fl = _folds(td, H, folds=folds, stride=stride, min_hist=max(80, 2 * H))
    if not fl:
        return None
    fd = fl[-1]
    rows = np.flatnonzero((didx >= fd["cal_start"]) & (didx < fd["start"]) & valid)
    if len(rows) < 5000:
        return None
    cum = _cum_predict(b["blocks"][-1]["reg"], X[rows], H, True)
    sk = np.asarray(cum, dtype=float)[:, -1]
    ic = _rank_ic(sk, ret[rows], didx[rows])
    dec = np.full(len(rows), -1, dtype=int)
    for dt in np.unique(didx[rows]):
        m = np.flatnonzero(didx[rows] == dt)
        s2 = sk[m]
        ok = np.isfinite(s2)
        if ok.sum() < 30:
            continue
        pr = np.argsort(np.argsort(s2[ok])) / max(1, ok.sum() - 1)
        dec[m[ok]] = np.clip(np.floor(pr * 10), 0, 9).astype(int)
    mu, shrunk, cnt, real = {}, {}, {}, {}
    for g in range(10):
        m = dec == g
        n = int(m.sum())
        cnt[g] = n
        real[g] = round(float(np.mean(ret[rows][m])) * 100, 3) if n > 0 else 0.0
        mu[g] = real[g] / 100.0
        shrunk[g] = (n * mu[g] / (n + k_shrink)) if n else 0.0
    # 分位边界（骨架终点 → 档位），单股查表用
    ok = np.isfinite(sk)
    edges = [float(x) for x in np.quantile(sk[ok], np.linspace(0, 1, 11))]
    obj = dict(period=period, H=int(H), key="skeleton_end", k_shrink=float(k_shrink),
               decile_excess_pct=[round(shrunk[g] * 100, 3) for g in range(10)],
               decile_real_pct=[real[g] for g in range(10)],
               edges=edges, n_cal=int(len(rows)), n_per_decile=[cnt[g] for g in range(10)],
               rank_ic=None if ic is None else round(float(ic), 4),
               cal_window=[str(td.d.dates[fd["cal_start"]]), str(td.d.dates[fd["start"] - 1])],
               sig=_sig(period, H, td, len(rows)), version=CAL_VERSION + "-skel",
               fitted_at=time.strftime("%Y-%m-%d %H:%M"))
    os.makedirs(OUT_DIR, exist_ok=True)
    fp = os.path.join(OUT_DIR, f"skel_cal_map_{period}_H{int(H)}.json")
    tmp = fp + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(obj, fh, ensure_ascii=False, indent=1)
    os.replace(tmp, fp)
    if verbose:
        print(f"  [{period} H={H}] 骨架校准已写入 {os.path.basename(fp)}"
              f"　标定 {len(rows):,} 行　RankIC {obj['rank_ic']}")
        print("     期望超额(%): " + "  ".join(
            f"{g}:{obj['decile_excess_pct'][g]:+.2f}" for g in range(10)))
    return obj


def load_skeleton(period="w", H=26, td=None):
    fp = os.path.join(OUT_DIR, f"skel_cal_map_{period}_H{int(H)}.json")
    if not os.path.exists(fp):
        return None
    try:
        with open(fp, encoding="utf-8") as fh:
            obj = json.load(fh)
    except Exception:
        return None
    if td is not None and obj.get("sig") != _sig(period, H, td, obj.get("n_cal", 0)):
        return None
    return obj


def lookup_excess(obj, skel_end):
    """骨架终点（累计对数超额）→ 该档的条件期望超额（%）。"""
    if not obj:
        return 0.0
    edges = obj.get("edges") or []
    vals = obj.get("decile_excess_pct") or []
    if len(edges) < 11 or not vals:
        return 0.0
    g = int(np.searchsorted(edges[1:-1], float(skel_end), side="right"))
    g = max(0, min(9, g))
    return float(vals[g])



def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--fit-all", action="store_true")
    ap.add_argument("--fit-skel-all", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    a = ap.parse_args()
    if a.fit_skel_all:
        t0 = time.time()
        ok = 0
        for p, h in ALL_GEARS:
            try:
                if fit_skeleton(p, h):
                    ok += 1
            except Exception as e:
                print(f"  [{p} H={h}] 骨架校准失败：{e!r}")
        print(f"\n骨架校准完成 {ok}/{len(ALL_GEARS)}，用时 {time.time()-t0:.0f}s")
    elif a.fit_all:
        t0 = time.time()
        ok = 0
        for p, h in ALL_GEARS:
            try:
                if fit(p, h):
                    ok += 1
            except Exception as e:
                print(f"  [{p} H={h}] 失败：{e!r}")
        print(f"\n完成 {ok}/{len(ALL_GEARS)} 个档位，用时 {time.time()-t0:.0f}s")
    elif a.fit:
        fit(a.period, a.H)
    elif a.show:
        obj = load(a.period, a.H)
        print(json.dumps(obj, ensure_ascii=False, indent=1) if obj else "没有该档位的映射")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--fit-all", action="store_true")
    ap.add_argument("--fit-skel-all", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    a = ap.parse_args()
    if a.fit_skel_all:
        t0 = time.time()
        ok = 0
        for p, h in ALL_GEARS:
            try:
                if fit_skeleton(p, h):
                    ok += 1
            except Exception as e:
                print(f"  [{p} H={h}] 骨架校准失败：{e!r}")
        print(f"\n骨架校准完成 {ok}/{len(ALL_GEARS)}，用时 {time.time()-t0:.0f}s")
    elif a.fit_all:
        t0 = time.time()
        ok = 0
        for p, h in ALL_GEARS:
            try:
                if fit(p, h):
                    ok += 1
            except Exception as e:
                print(f"  [{p} H={h}] 失败：{e!r}")
        print(f"\n完成 {ok}/{len(ALL_GEARS)} 个档位，用时 {time.time()-t0:.0f}s")
    elif a.fit:
        fit(a.period, a.H)
    elif a.show:
        obj = load(a.period, a.H)
        print(json.dumps(obj, ensure_ascii=False, indent=1) if obj else "没有该档位的映射")


if __name__ == "__main__":
    main()
