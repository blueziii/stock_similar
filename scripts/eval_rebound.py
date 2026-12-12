# -*- coding: utf-8 -*-
"""V3.51 实验：**回调之后的反弹幅度/时机**能不能被条件预测。

协议（预注册，判定条件写死在 docs/rebound-protocol.md）：
  事件   = 回撤深度 ≤ 该折**训练段** 20% 分位、且 ≤ -3%
  标签   = reb（从回调低点到其后的高点，≥0）、lowpos（低点位置）、hold（事件后 H 期收益）
  基线   = Z 零 / C0 训练段中位 / C1 按回撤深度分档中位 / C2 波动标定
  模型   = M1 LightGBM(L1) 只用结构特征；M2 = 面板 42 维 + 结构特征
  判定   = 每折都优于 C0 + 配对块 bootstrap CI 上界 <0 + Holm 后 p<0.05

用法：
    python scripts/eval_rebound.py                       # 默认 w13/w26/d20
    python scripts/eval_rebound.py --period w --H 26 --folds 0,1,2
    python scripts/eval_rebound.py --all --out data/trend/rebound_v351.json
"""
import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "web")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import warnings  # noqa: E402
warnings.filterwarnings("ignore")

from trend.data import TrendData, FEATURE_ORDER  # noqa: E402
from trend.path_predict import load_or_build_panel, PANEL_H  # noqa: E402
from trend.trajectory_forecast import ewma_sigma  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from eval_regime_path import block_bootstrap, holm  # noqa: E402

CFG = [("w", 13, 3), ("w", 26, 3), ("d", 20, 10)]
VARIANTS = ["Z", "C0", "C1", "C2", "M1", "M2"]
VDESC = {"Z": "零（不反弹）", "C0": "训练段中位（主基线）", "C1": "按回撤深度分档中位",
         "C2": "波动标定 reb/(σ√H)", "M1": "LightGBM 只用结构特征",
         "M2": "LightGBM 面板42+结构"}


# ---------------------------------------------------------------- 行与标签

def build_table(td, H, stride):
    """把面板行 + 回撤结构 + 成熟标签拼成一张表（全部按 as_of 因果）。"""
    d = td.d
    T = int(d.T)
    mh = 40
    P = load_or_build_panel(td, PANEL_H.get(td.period, H), stride, mh, require_label=False)
    X, didx, jidx = P["X"], np.asarray(P["didx"]), np.asarray(P["jidx"])
    n = didx.size
    date_str = np.asarray([str(x) for x in d.dates], dtype=object)

    # ---- 回撤结构（只用 as_of 及之前）----
    K = int(H)
    peak = np.full(n, -np.inf)
    peak_off = np.zeros(n, dtype=np.int32)
    for off in range(K):                       # 逐 offset 取历史对数价的最大值
        idx = np.clip(didx - off, 0, T - 1)
        v = np.asarray(d.Lg[idx, jidx], dtype=np.float64)
        ok = (didx - off >= 0) & np.isfinite(v)
        better = ok & (v > peak)
        peak = np.where(better, v, peak)
        peak_off = np.where(better, off, peak_off)
    L0 = np.asarray(d.Lg[didx, jidx], dtype=np.float64)
    dd = L0 - peak                              # ≤0
    n_peak = peak_off.astype(np.float64)
    dd_slope = dd / np.maximum(1.0, n_peak)

    # 近 5 / 20 根的波动与均线位置（只用历史）
    r = np.full((n, 5), np.nan)
    for k in range(1, 6):
        a = np.asarray(d.Lg[np.clip(didx - k + 1, 0, T - 1), jidx], dtype=np.float64)
        b = np.asarray(d.Lg[np.clip(didx - k, 0, T - 1), jidx], dtype=np.float64)
        r[:, k - 1] = np.where(didx - k >= 0, a - b, np.nan)
    rv5 = np.nanstd(r, axis=1)
    r20 = np.full((n, 20), np.nan)
    for k in range(1, 21):
        a = np.asarray(d.Lg[np.clip(didx - k + 1, 0, T - 1), jidx], dtype=np.float64)
        b = np.asarray(d.Lg[np.clip(didx - k, 0, T - 1), jidx], dtype=np.float64)
        r20[:, k - 1] = np.where(didx - k >= 0, a - b, np.nan)
    rv20 = np.nanstd(r20, axis=1)
    rv_ratio = rv5 / np.where(rv20 > 1e-9, rv20, np.nan)
    ma20 = np.full(n, np.nan)
    for k in range(20):
        ma20 = np.nansum(np.vstack([ma20, np.asarray(
            d.Lg[np.clip(didx - k, 0, T - 1), jidx], dtype=np.float64)]), axis=0)
    ma20 = ma20 / 20.0
    ma_gap = L0 - ma20

    S = np.column_stack([dd, n_peak, dd_slope, rv5, rv_ratio, ma_gap]).astype(np.float32)
    S_names = ["dd", "n_peak", "dd_slope", "rv5", "rv5_rv20", "ma20_gap"]

    # ---- 标签（要成熟：i+H ≤ T-1）----
    fut = np.full((n, H), np.nan)
    for k in range(1, H + 1):
        idx = didx + k
        ok = idx <= T - 1
        v = np.asarray(d.Lg[np.clip(idx, 0, T - 1), jidx], dtype=np.float64)
        fut[:, k - 1] = np.where(ok, v, np.nan)
    mat = np.isfinite(fut).all(axis=1)
    lowpos = np.argmin(np.where(np.isfinite(fut), fut, np.inf), axis=1)   # 0-based
    low = fut[np.arange(n), lowpos]
    after = np.where(np.arange(H)[None, :] >= lowpos[:, None], fut, -np.inf)
    high = np.max(after, axis=1)
    reb = np.expm1(high - low)                    # ≥0，反弹幅度
    hold = np.expm1(fut[:, -1] - L0)              # 事件后 H 期收益

    ok = mat & np.isfinite(dd) & np.isfinite(reb) & np.isfinite(low) & np.isfinite(hold)
    ok &= np.isfinite(S).all(axis=1)
    Xs = np.asarray(X, dtype=np.float32)
    return dict(X=Xs, S=S, S_names=S_names, didx=didx, jidx=jidx, dates=date_str[didx],
                dd=dd, reb=reb, lowpos=lowpos.astype(np.float64), hold=hold, ok=ok)


# ---------------------------------------------------------------- 模型

def _lgbm(Xtr, ytr, seed=0):
    import lightgbm as lgb
    m = lgb.LGBMRegressor(objective="l1", n_estimators=400, learning_rate=0.05,
                          num_leaves=31, min_child_samples=300, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, n_jobs=6,
                          random_state=seed, deterministic=True, force_row_wise=True,
                          verbose=-1)
    m.fit(np.nan_to_num(Xtr, nan=0.0), ytr)
    return m


def _pred(m, X):
    return np.asarray(m.predict(np.nan_to_num(X, nan=0.0)), dtype=np.float64)


# ---------------------------------------------------------------- 单档位

def run_config(period="w", H=26, stride=3, folds_used=(0, 1, 2), seed=0, verbose=True,
               pg=None):
    td = TrendData(period)
    d = td.d
    T = int(d.T)
    tb = build_table(td, H, stride)
    if verbose:
        print("\n=== %s H=%d：面板行 %d，其中标签已成熟且特征完整 %d ==="
              % (period, H, tb["ok"].size, int(tb["ok"].sum())), flush=True)
    sig = ewma_sigma(d, period)
    fl = _folds(td, H, folds=3, stride=stride, min_hist=max(80, 2 * H))
    if not fl:
        print("  折切不出来", flush=True)
        return None
    res = dict(period=period, H=H, stride=stride, folds=[])
    for fo in folds_used:
        fo = int(fo)
        if fo >= len(fl):
            continue
        fd = fl[fo]
        cutoff = int(fd["start"]) - 1
        te_lo, te_hi = int(fd["start"]), int(min(fd["end"], T - H - 1))
        # ---- 训练行：标签已成熟，且只用训练段分位定阈值 ----
        tr_m = tb["ok"] & (tb["didx"] + H <= cutoff)
        if tr_m.sum() < 5000:
            print("  折 %d 训练行太少（%d），跳过" % (fo, int(tr_m.sum())), flush=True)
            continue
        q20 = float(np.nanquantile(tb["dd"][tr_m], 0.20))
        ev_tr = tr_m & (tb["dd"] <= q20) & (tb["dd"] <= -0.03)
        te_m = tb["ok"] & (tb["didx"] >= te_lo) & (tb["didx"] < te_hi)
        ev_te = te_m & (tb["dd"] <= q20) & (tb["dd"] <= -0.03)
        if ev_tr.sum() < 500 or ev_te.sum() < 100:
            print("  折 %d 事件样本不足（训练 %d / 测试 %d），跳过"
                  % (fo, int(ev_tr.sum()), int(ev_te.sum())), flush=True)
            continue

        reb_tr, reb_te = tb["reb"][ev_tr], tb["reb"][ev_te]
        dd_tr, dd_te = tb["dd"][ev_tr], tb["dd"][ev_te]
        s_tr, s_te = sig[tb["didx"][ev_tr], tb["jidx"][ev_tr]], sig[tb["didx"][ev_te], tb["jidx"][ev_te]]
        sq = np.sqrt(H)

        preds = {"Z": np.zeros_like(reb_te),
                 "C0": np.full(reb_te.size, float(np.median(reb_tr)))}
        # C1：按训练段 dd 深度三分位分档中位
        e1, e2 = np.quantile(dd_tr, [1 / 3, 2 / 3])
        c1 = np.empty(reb_te.size)
        for lo_, hi_, msk_tr, msk_te in (("-inf", e1, dd_tr <= e1, dd_te <= e1),
                                         (e1, e2, (dd_tr > e1) & (dd_tr <= e2),
                                          (dd_te > e1) & (dd_te <= e2)),
                                         (e2, "inf", dd_tr > e2, dd_te > e2)):
            base = float(np.median(reb_tr[msk_tr])) if msk_tr.sum() >= 30 else float(np.median(reb_tr))
            c1[msk_te] = base
        c1[~np.isfinite(c1)] = float(np.median(reb_tr))
        preds["C1"] = c1
        # C2：reb/(σ√H) 的训练段中位 × 当前 σ√H（与 D4 的幅度标定同口径）
        ok_tr = np.isfinite(s_tr) & (s_tr > 0)
        k = (float(np.median(reb_tr[ok_tr] / (s_tr[ok_tr] * sq)))
             if ok_tr.sum() >= 100 else float(np.median(reb_tr)))
        s_te2 = np.where(np.isfinite(s_te) & (s_te > 0), s_te,
                         float(np.nanmedian(s_tr[ok_tr])) if ok_tr.any() else 1.0)
        preds["C2"] = k * s_te2 * sq
        # M1 / M2
        y = np.log1p(np.maximum(reb_tr, 0.0))      # L1 回归在 log1p 上做，再变换回来
        m1 = _lgbm(tb["S"][ev_tr], y, seed=seed)
        preds["M1"] = np.expm1(_pred(m1, tb["S"][ev_te]))
        m2 = _lgbm(np.column_stack([tb["X"][ev_tr], tb["S"][ev_tr]]), y, seed=seed)
        preds["M2"] = np.expm1(_pred(m2, np.column_stack([tb["X"][ev_te], tb["S"][ev_te]])))

        # ---- 低点时机（lowpos）----
        lp_tr, lp_te = tb["lowpos"][ev_tr], tb["lowpos"][ev_te]
        mlp = _lgbm(np.column_stack([tb["X"][ev_tr], tb["S"][ev_tr]]), lp_tr, seed=seed)
        lp_pred = _pred(mlp, np.column_stack([tb["X"][ev_te], tb["S"][ev_te]]))
        lp_base = float(np.median(lp_tr))

        # ---- 指标：反弹幅度 MAE（百分点）----
        dates_te = tb["dates"][ev_te]
        agg = {}
        for v in VARIANTS:
            err = np.abs(preds[v] - reb_te) * 100
            agg[v] = float(np.mean(err))
        mae_lowpos = dict(model=float(np.mean(np.abs(lp_pred - lp_te))),
                          const=float(np.mean(np.abs(lp_base - lp_te))))
        # 持有收益口径：谁更能说出"事件之后 H 期涨跌"（不主张能赢，只作对照）
        hold_te = tb["hold"][ev_te]
        base_hold = np.abs(hold_te) * 100

        # ---- 配对块 bootstrap + Holm（相对 C0，负=更准）----
        du = np.unique(dates_te)
        block = int(np.ceil(H / max(1, stride))) + 1
        stats, plist, plab = {}, [], []
        err0 = np.abs(preds["C0"] - reb_te) * 100
        for v in ("C1", "C2", "M1", "M2"):
            diff = np.abs(preds[v] - reb_te) * 100 - err0
            bb = block_bootstrap(list(dates_te), diff, du, block, n_boot=1000, seed=seed)
            stats[v] = bb
            if bb:
                plist.append(min(bb["p"], 1.0))
                plab.append(v)
        hh = holm(plist, plab) if plist else {}

        if verbose:
            print("\n  ── %s H=%d 折 %d：事件样本 训练 %d / 测试 %d，回撤阈值 dd≤%.2f%%（训练段 20%% 分位）"
                  % (period, H, fo, int(ev_tr.sum()), int(ev_te.sum()), q20 * 100), flush=True)
            print("     真实反弹幅度：中位 %.2f%% / 均值 %.2f%%（测试段）；同期持有收益绝对中位 %.2f%%"
                  % (np.median(reb_te) * 100, np.mean(reb_te) * 100,
                     float(np.median(base_hold))), flush=True)
            print("     %-22s %8s %10s" % ("方法", "MAE(pp)", "相对C0"), flush=True)
            for v in VARIANTS:
                b = stats.get(v)
                print("     %-22s %8.2f %10s" % (
                    "%s %s" % (v, VDESC[v]), agg[v],
                    ("%+0.2f" % (agg[v] - agg["C0"])) if v != "C0" else "——"), flush=True)
            for v in ("C1", "C2", "M1", "M2"):
                b, h2 = stats.get(v), hh.get(v, {})
                if not b:
                    continue
                print("       %-3s 配对差 %+6.2f pp  CI [%+6.2f, %+6.2f]  p=%.3f  Holm=%.3f %s"
                      % (v, b["mean"], b["lo"], b["hi"], h2.get("p_raw", np.nan),
                         h2.get("p_holm", np.nan), "✔ 显著更准" if h2.get("sig") else ""),
                      flush=True)
            print("     低点时机 MAE：模型 %.2f 期 / 常数基线 %.2f 期"
                  % (mae_lowpos["model"], mae_lowpos["const"]), flush=True)
        res["folds"].append(dict(idx=fo, n_train=int(ev_tr.sum()), n_test=int(ev_te.sum()),
                                 dd_q=round(q20, 5), mae=agg, paired=stats, holm=hh,
                                 lowpos=mae_lowpos,
                                 reb_median_test=float(np.median(reb_te)),
                                 hold_abs_median=float(np.median(base_hold))))
        if pg is not None:
            pg.tick(extra="（%s H=%d 折%d）" % (period, H, fo))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--folds", default="0,1,2")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = CFG if a.all else [(a.period, a.H, 3)]
    folds = tuple(int(x) for x in a.folds.split(",") if x.strip() != "")
    pg = Progress(total=len(cfg) * len(folds), label="进度")
    t0 = time.time()
    out = []
    MARK = "①②③④⑤"
    for i, (p, h, st) in enumerate(cfg, 1):
        print("\n########## 档位 %s %s H=%d ##########" % (MARK[min(i, 5) - 1], p, h), flush=True)
        r = run_config(p, h, stride=st, folds_used=folds, pg=pg)
        if r:
            out.append(r)
    fp = a.out or os.path.join(ROOT, "data", "trend", "rebound_v351.json")
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pg.finish("全部档位跑完")
    print("结果写入 %s（用时 %s）" % (fp, fmt_sec(time.time() - t0)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
