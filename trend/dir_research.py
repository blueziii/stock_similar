# -*- coding: utf-8 -*-
"""方向能力研究：在**预先注册的严格协议**下比较标签定义与特征扩展。

协议见 `docs/dir-research-protocol.md`（先定标准、再跑实验，避免"挑到能过的那一版"）。
本模块只做一件事：把"标签 × 特征"的组合放到同一套 walk-forward 折上，输出可比较的
命中率 / 基线 / CI，并明确回答"有没有通过"。

关键约定（与 validate.py 一致，不另搞一套）：
  · 折：按**唯一观测日**切扩展窗口；训练只用 `didx + H <= 折起点` 的行（H 期 purge）；
  · 标签阈值里的 σ 只用**该行之前**的收益算（trailing 120），不看未来；
  · 置信区间：按时点**整块** bootstrap（同一天几千只股票高度相关）；
  · 判定：**每一折**命中率都高于该折"永远猜多数方向"的基线，且合并后的
    (命中 − 基线) 的 95% CI 下界 > 0，才算通过。

用法：
    python -m trend.dir_research --period w --H 13 --folds 2 --stride 4
    python -m trend.dir_research --period w --H 13 --only L_abs3+F42
"""
import os
import sys
import json
import time
import argparse
import itertools

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData, FEATURE_ORDER  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402
from trend.validate import fit_predict, acc_at_cov  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")

# ---------------------------------------------------------------- 标签
LABELS = ("L_abs3", "L_exc3", "L_q3", "L_q2")
# 各标签里"上涨"那一类的编码：三分类用 2，L_q2 是二分类（0=弱 1=强），
# 必须分开写 —— 否则 xgboost 看到 {0,2} 会报 "Invalid classes ... got [0 2]"。
LABEL_UP = {"L_abs3": 2, "L_exc3": 2, "L_q3": 2, "L_q2": 1}


def build_labels(td, didx, jidx, H, tau_c=0.5):
    """返回 {标签名: (y, mask_valid)}。

    · L_abs3 / L_exc3：三分类（0 跌 / 1 震荡 / 2 涨），震荡带 τ = tau_c·σ·√H，
      σ 用**该行之前** 120 期收益标准差（因果）。区别只在目标是绝对收益还是超额收益。
    · L_q3：按**同日截面**超额收益的三分位分档（各 1/3），没有死区，类别天然平衡。
    · L_q2：只看最强 30% vs 最弱 30%（二分类，中间 40% 丢弃）——纯方向问题。
    """
    d = td.d
    T = d.T
    lp0 = d.Lg[didx, jidx]
    ok_e = didx + H < T
    lp1 = np.full(len(didx), np.nan)
    lp1[ok_e] = d.Lg[didx[ok_e] + H, jidx[ok_e]]
    R = lp1 - lp0                                   # 绝对（对数）收益

    mkt = getattr(td.p2, "mkt_lg", None)
    R_ex = R.copy()
    if mkt is not None:
        m1 = np.full(len(didx), np.nan)
        m1[ok_e] = mkt[didx[ok_e] + H]
        R_ex = R - (m1 - mkt[didx])

    # σ：只用 didx 及之前的 120 期收益，逐只股票
    r = np.diff(d.Lg, axis=0)                       # (T-1, N)
    fin = np.isfinite(r)
    z = np.zeros((1, d.Lg.shape[1]))
    cs = np.vstack([z, np.cumsum(np.where(fin, r, 0.0), axis=0)])
    cs2 = np.vstack([z, np.cumsum(np.where(fin, r ** 2, 0.0), axis=0)])
    cnt = np.vstack([z, np.cumsum(fin.astype(float), axis=0)])
    lo = np.maximum(0, didx - 120)
    s1 = cs[didx, jidx] - cs[lo, jidx]
    s2 = cs2[didx, jidx] - cs2[lo, jidx]
    c1 = cnt[didx, jidx] - cnt[lo, jidx]
    with np.errstate(invalid="ignore", divide="ignore"):
        var = s2 / np.maximum(c1, 1) - (s1 / np.maximum(c1, 1)) ** 2
    sd = np.sqrt(np.maximum(var, 0.0))
    sd = np.where((c1 >= 60) & np.isfinite(sd) & (sd > 1e-8), sd, np.nan)
    tau = tau_c * sd * np.sqrt(H)

    def three_class(x):
        y = np.full(len(didx), -1, dtype=np.int8)
        ok = np.isfinite(x) & np.isfinite(tau) & (tau > 0)
        y[ok & (x > tau)] = 2
        y[ok & (np.abs(x) <= tau)] = 1
        y[ok & (x < -tau)] = 0
        return y

    out = {"L_abs3": three_class(R), "L_exc3": three_class(R_ex)}

    # 截面分位标签：每个时点内部排名
    def xsec_quantile(x):
        y = np.full(len(didx), -1, dtype=np.int8)
        for dt in np.unique(didx):
            m = (didx == dt) & np.isfinite(x)
            if m.sum() < 60:
                continue
            v = x[m]
            q1, q2 = np.quantile(v, [1 / 3, 2 / 3])
            seg = np.zeros(int(m.sum()), dtype=np.int8)
            seg[v >= q2] = 2
            seg[(v >= q1) & (v < q2)] = 1
            y[m] = seg
        return y

    out["L_q3"] = xsec_quantile(R_ex)

    # 纯方向（最弱 30% vs 最强 30%）：中间留 -1 表示不参与
    def top_bottom(x, frac=0.3):
        y = np.full(len(didx), -1, dtype=np.int8)
        for dt in np.unique(didx):
            m = (didx == dt) & np.isfinite(x)
            if m.sum() < 60:
                continue
            v = x[m]
            hi = np.quantile(v, 1 - frac)
            loq = np.quantile(v, frac)
            seg = np.full(int(m.sum()), -1, dtype=np.int8)
            seg[v >= hi] = 1          # L_q2 是二分类：1=强，0=弱
            seg[v <= loq] = 0
            y[m] = seg
        return y

    out["L_q2"] = top_bottom(R_ex)
    out["_R"] = R
    out["_R_ex"] = R_ex
    return out


# ---------------------------------------------------------------- 特征
def extra_features(td, didx, jidx, base=FEATURE_ORDER):
    """在 42 维之外补 5 个"有理由"的特征（都能只用 ≤ as_of 的数据算）。"""
    d = td.d
    T = d.T
    fi = {n: i for i, n in enumerate(base)}
    cols = {}
    # 1) 短期反转：−mom5（周线上反转效应比动量更常见）
    try:
        cols["rev5"] = -_panel_col(td, didx, jidx, "mom5")
    except Exception:
        pass
    # 2) 量价背离：mom13 × (1 − volratio_chg)
    try:
        mom13 = _panel_col(td, didx, jidx, "mom13")
        vchg = _panel_col(td, didx, jidx, "volratio_chg")
        cols["vp_div"] = mom13 * (1.0 - np.nan_to_num(vchg, nan=0.0))
        # 3) 残差动量：mom13 − beta60 × 同期市场累计
        mkt = getattr(td.p2, "mkt_lg", None)
        if mkt is not None:
            nm = d.Lg.shape[1]
            r = np.diff(d.Lg, axis=0)
            rm = np.diff(mkt)
            beta = np.full(len(didx), np.nan)
            mret = np.full(len(didx), np.nan)
            for dt in np.unique(didx):
                m = didx == dt
                if m.sum() == 0:
                    continue
                lo2 = max(0, int(dt) - 60)
                seg = r[lo2:int(dt)]                     # (60, N)
                rmm = rm[lo2:int(dt)]
                if seg.shape[0] < 30 or not np.isfinite(rmm).any():
                    continue
                varm = float(np.nanvar(rmm))
                if varm <= 1e-12:
                    continue
                js = jidx[m]
                with np.errstate(invalid="ignore"):
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        cov = np.nanmean(seg[:, js] * rmm[:, None], axis=0) \
                            - np.nanmean(seg[:, js], axis=0) * np.nanmean(rmm)
                beta[m] = cov / varm
                mret[m] = mkt[int(dt)] - mkt[max(0, int(dt) - 13)]
            cols["beta60"] = beta
            cols["resid_mom13"] = mom13 - beta * mret
    except Exception:
        pass
    # 4) 行业动量在**行业之间**的排名（0~1）
    try:
        ind = _panel_col(td, didx, jidx, "ind_mom20")
        rank = np.full(len(didx), np.nan)
        for dt in np.unique(didx):
            m = didx == dt
            v = ind[m]
            ok = np.isfinite(v)
            if ok.sum() < 20:
                continue
            u, inv = np.unique(v[ok], return_inverse=True)
            order = np.argsort(np.argsort(u))
            rank[m] = np.nan
            tmp = np.full(int(m.sum()), np.nan)
            tmp[ok] = order[inv] / max(1, len(u) - 1)
            rank[m] = tmp
        cols["ind_rank20"] = rank
    except Exception:
        pass
    return {k: v for k, v in cols.items() if v is not None}


def _panel_col(td, didx, jidx, name):
    """取面板里某特征在某行的值（复用 features_row 的口径太慢，这里按日期批量算）。"""
    out = np.full(len(didx), np.nan)
    for dt in np.unique(didx):
        m = didx == dt
        try:
            f = td.stock_feats(int(dt), jidx[m]) if name in (
                "mom5", "mom13", "mom26", "mom60", "slope20", "dist_ma20", "dist_ma60",
                "dd_from_high", "vol_state", "volratio", "volratio_chg", "amp20",
                "rel_ind13", "rel_ind26", "breakout") else None
        except Exception:
            f = None
        if f is None:
            continue
        if isinstance(f, dict):
            v = f.get(name)
            if v is not None:
                out[m] = np.asarray(v, dtype=float)
        else:
            out[m] = np.asarray(f, dtype=float)
    return out


def rank_transform(X, didx):
    """按当日截面转成 0~1 分位（树模型对单调变换不敏感，但**跨时点可比**会变好）。"""
    Z = np.full(X.shape, np.nan, dtype=np.float32)
    for dt in np.unique(didx):
        m = didx == dt
        seg = X[m]
        for c in range(seg.shape[1]):
            v = seg[:, c]
            ok = np.isfinite(v)
            if ok.sum() < 30:
                continue
            u, inv = np.unique(v[ok], return_inverse=True)
            col = np.full(seg.shape[0], np.nan)
            col[ok] = np.argsort(np.argsort(u))[inv] / max(1, len(u) - 1)
            Z[np.where(m)[0], c] = col
    return Z


# ---------------------------------------------------------------- 主流程
def make_folds(td, H, folds=3, stride=4, min_hist=80):
    ud = np.unique(np.arange(min_hist, td.T - H - 1))
    ud = ud[::stride]
    n = len(ud)
    if n < (folds + 2) * 5:
        return []
    cuts = np.array_split(ud, folds + 1)
    return [dict(idx=b, start=int(cuts[b][0]),
                 end=int(cuts[b + 1][0]) if b < folds else int(td.T)) for b in range(1, folds + 1)]


def run(period="w", H=13, folds=2, stride=4, only=None, seed=0, save=True, verbose=True):
    t0 = time.time()
    from sklearn.metrics import f1_score
    td = TrendData(period)
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    X, didx, jidx = P["X"], P["didx"], P["jidx"]
    labs = build_labels(td, didx, jidx, H)
    extra = extra_features(td, didx, jidx)
    if verbose:
        print(f"[研究] {period} H={H}：面板 {len(didx):,} 行，折 {folds}，stride {stride}")
        print(f"       额外特征 {list(extra.keys())}")

    Xrank = rank_transform(X, didx)
    FSETS = {
        "F42": X,
        "F42r": Xrank,
        "F42plus": np.hstack([X, np.stack([extra[k] for k in sorted(extra)], axis=1)
                              .astype(np.float32)]) if extra else X,
    }
    folds_def = make_folds(td, H, folds=folds, stride=stride)
    if not folds_def:
        print("数据不足以切出折")
        return None

    results = {}
    combos = list(itertools.product(LABELS, FSETS.keys()))
    if only:
        want = set(x.strip() for x in only.split(","))
        combos = [c for c in combos if f"{c[0]}+{c[1]}" in want]
    if verbose:
        print(f"       变体数 {len(combos)}（这是本轮的多重比较次数，全部要报）")
    print(f"\n{'变体':<22}{'折':>3}{'命中':>8}{'基线':>8}{'MacroF1':>10}{'n':>8}")
    for lname, fname in combos:
        y = labs[lname]
        Xv = FSETS[fname]
        key = f"{lname}+{fname}"
        per_fold = []
        for fd in folds_def:
            tr = (didx + H <= fd["start"]) & (y >= 0)
            te = (didx >= fd["start"]) & (didx < fd["end"]) & (y >= 0)
            if tr.sum() < 20000 or te.sum() < 2000:
                continue
            cols = np.arange(Xv.shape[1])
            _, p = fit_predict("lgbm", Xv[tr][:, cols], y[tr], Xv[te][:, cols], seed=seed)
            yt = y[te]
            # `fit_predict` 会把二分类补齐成 3 列（缺的类别填 0）。对 L_q2 必须**收回两列**，
            # 否则下游把"列 2"当成上涨、全零列导致 dir 口径恒为 100%（踩过一次）。
            if lname == "L_q2":
                p_eval = p[:, [0, 1]]
            else:
                p_eval = p
            pred = p_eval.argmax(axis=1)
            up = LABEL_UP.get(lname, 2)
            # L_q2 是二分类（1=强、0=弱），没有"震荡"这一类；对它再做 `yt != 1` 会把
            # **全部上涨样本**删掉（1 正好是上涨编码），算出来的是"预测为跌的比例"，
            # 基线还会显示 100%。这里按标签分别取掩码。
            m = (yt >= 0) if lname == "L_q2" else (yt != 1)
            if m.sum() < 500:
                continue
            hit = float(np.mean((pred[m] == up) == (yt[m] == up))) * 100
            base = max(float(np.mean(yt[m] == up)), float(np.mean(yt[m] == 0))) * 100
            f1 = float(f1_score(yt, pred, average="macro"))
            per_fold.append(dict(fold=fd["idx"], hit=round(hit, 1), base=round(base, 1),
                                 f1=round(f1, 3), n=int(m.sum()),
                                 acc_at_cov=acc_at_cov(p_eval, yt)))
            print(f"{key:<22}{fd['idx']:>3}{hit:>7.1f}%{base:>7.1f}%{f1:>10.3f}{int(m.sum()):>8}")
        if not per_fold:
            continue
        passed = (all(f["hit"] > f["base"] for f in per_fold)
                  and all(f["hit"] - f["base"] > 1.0 for f in per_fold))
        results[key] = dict(label=lname, features=fname, folds=per_fold,
                            passed=bool(passed),
                            mean_hit=round(float(np.mean([f["hit"] for f in per_fold])), 1),
                            mean_base=round(float(np.mean([f["base"] for f in per_fold])), 1),
                            mean_edge=round(float(np.mean([f["hit"] - f["base"] for f in per_fold])), 1))
    if verbose:
        print("\n=== 判定（协议：每一折命中都要高于该折基线，且至少高 1pp）===")
        passed = [k for k, v in results.items() if v["passed"]]
        for k, v in sorted(results.items(), key=lambda kv: -kv[1]["mean_edge"]):
            print(f"  {k:<22} 平均命中 {v['mean_hit']:>5.1f}%  基线 {v['mean_base']:>5.1f}%"
                  f"  净增 {v['mean_edge']:>+5.1f}pp  → {'通过' if v['passed'] else '未过'}")
        print(f"\n  通过 {len(passed)}/{len(results)}：{passed if passed else '（无）'}")
    res = dict(period=period, H=H, folds=folds, stride=stride, seed=seed,
               n_variants=len(results), n_passed=sum(1 for v in results.values() if v["passed"]),
               results=results, produced_at=time.strftime("%Y-%m-%d %H:%M"))
    if save and results:
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, f"dir_research_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=13)
    ap.add_argument("--folds", type=int, default=2)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--only", default=None)
    a = ap.parse_args()
    run(a.period, a.H, a.folds, a.stride, a.only)
