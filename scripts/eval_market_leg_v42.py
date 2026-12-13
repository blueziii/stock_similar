# -*- coding: utf-8 -*-
"""V4.2 P1：**市场腿独立验证**——市场自身的未来收益路径能不能被预测？

用户要求（原话口径）：
  · 与 P0 相同的路径锚点与 MAE 口径；
  · 相同的时间切分 / 样本外规则 / 块 bootstrap；
  · **只对市场指数建模**，不混入个股横截面信号；
  · 与零漂移基线比较；
  · 不因 V3.33 失败而预判，重新按新判据验一遍。

口径说明（为什么这样选）：
  · 市场序列用**等权对数指数** `mkt[t] = mean_j Lg[t, j]`（与 P0 里"超额 = 个股 − 市场"用的是同一条，
    这样 P1 与 P2 的结果能直接相加）；另给**市值加权**版本作为稳健性对照（
    权重 = 收盘价 × 总股本，股本按 `nd` 公告日 PIT）。
  · 特征**只用市场自己的历史**：动量、波动、回撤、距均线、市场宽度、成交额水平（全部因果）。
  · 每期只有**一个样本**（一个交易日/周），所以样本量很小（周线约 300 个时点）——
    这正是市场腿的根本困难，必须如实呈现。模型用低容量：Ridge（主）+ 浅层 LightGBM（对照）。
  · 三个基线并排：**零漂移**（预测 0）、**训练段无条件中位**（把"市场长期正漂移"也算进来）、模型。
    只看零漂移会高估模型（市场的正漂移本身就能白送一点精度），只看中位会低估。

判据（与 P0 同构，预注册）：
  1. 三折的**逐期路径 MAE 都优于零漂移**；
  2. 配对块 bootstrap 95% CI 上界 < 0；
  3. 终点不恶化；
  4. 各锚点同号 ≥ 锚点数−2；
  5. Holm 校正后仍显著。
  额外要求（市场腿专用）：**还必须优于训练段无条件中位**，否则只是"猜到了漂移"。

用法：
    python scripts/eval_market_leg_v42.py --all
    python scripts/eval_market_leg_v42.py --period w --H 26 --index ew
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
from eval_xs_path_v42 import _boot_diff, _holm, _load_size  # noqa: E402

CFG = [("w", 26, 3), ("d", 20, 10)]
ANCHORS = [1, 2, 3, 5, 8, 13, 20, 26]


# ------------------------------------------------------------------ 市场序列
def market_series(td, kind="ew"):
    """返回市场对数价格序列（长度 T）。ew = 等权；cw = 市值加权。"""
    d = td.d
    Lg = np.asarray(d.Lg, dtype=np.float64)
    if kind == "ew":
        return np.nanmean(Lg, axis=1)
    # 市值加权：用 (收盘 × 总股本) 做权重，把价格加权成组合价值
    size = _load_size(td, np.arange(Lg.shape[0]), np.arange(Lg.shape[1])[None, :])
    px = np.asarray(d.ohlc[:, :, 3], dtype=np.float64).T          # (T, N)
    cap = np.where(np.isfinite(size), np.exp(size), np.nan)        # size 是 log(市值)
    m = np.isfinite(cap) & np.isfinite(px)
    out = np.full(Lg.shape[0], np.nan)
    for t in range(Lg.shape[0]):
        ok = m[t]
        if ok.sum() < 100:
            continue
        w = cap[t, ok] / np.nansum(cap[t, ok])
        out[t] = float(np.log(np.nansum(w * px[t, ok])))
    return out


def market_features(mkt):
    """市场自身的历史特征（全部因果：t 时点只用 ≤ t 的数据）。"""
    T = mkt.size
    r = np.full(T, np.nan)
    r[1:] = mkt[1:] - mkt[:-1]
    F = {}
    for k in (5, 13, 20, 60):
        v = np.full(T, np.nan)
        v[k:] = mkt[k:] - mkt[:-k]
        F["mom%d" % k] = v
    for k in (13, 20, 60):
        v = np.full(T, np.nan)
        for t in range(k, T):
            seg = r[t - k + 1:t + 1]
            seg = seg[np.isfinite(seg)]
            if seg.size >= max(5, k // 2):
                v[t] = float(np.std(seg))
        F["vol%d" % k] = v
    # 距 60 期高点（回撤）与距 20 期均线
    hi = np.full(T, np.nan)
    ma = np.full(T, np.nan)
    for t in range(20, T):
        hi[t] = np.nanmax(mkt[max(0, t - 59):t + 1])
        ma[t] = np.nanmean(mkt[t - 19:t + 1])
    F["dd_high"] = mkt - hi
    F["ma_gap"] = mkt - ma
    return F


# ------------------------------------------------------------------ 模型
def _ridge(Xtr, ytr, Xte, alpha=30.0):
    from sklearn.linear_model import Ridge
    m = Ridge(alpha=alpha)
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def _lgbm(Xtr, ytr, Xte, seed=0):
    import lightgbm as lgb
    m = lgb.LGBMRegressor(objective="l1", n_estimators=120, learning_rate=0.05,
                          num_leaves=7, min_child_samples=25, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, n_jobs=4,
                          random_state=seed, deterministic=True, force_row_wise=True,
                          verbose=-1)
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def _time_folds(okrow, H, folds=3, tail=0.55):
    """把可用时点的**最后 tail 比例**按时间顺序切 folds 个连续测试块；训练取该块起点之前的全部历史。"""
    use = np.flatnonzero(okrow)
    if use.size < 120:
        return []
    cut = int(use.size * (1.0 - tail))
    blocks = np.array_split(use[cut:], folds)
    out = []
    for i, blk in enumerate(blocks):
        if blk.size < 20:
            continue
        st, en = int(blk[0]), int(blk[-1]) + 1
        tr_ok = use[use + H < st]
        if tr_ok.size < 80:
            continue
        out.append(dict(idx=i + 1, start=st, end=en,
                        cal_start=st,  # 市场腿没有独立标定段（样本太少），统一并入训练
                        n_train=int(tr_ok.size)))
    return out


def run(period="w", H=26, stride=3, index="ew", seed=0, verbose=True, pg=None):
    td = TrendData(period)
    d = td.d
    T = int(d.T)
    mkt = market_series(td, index)
    F = market_features(mkt)
    names = sorted(F)
    X = np.column_stack([F[n] for n in names])
    anchors = [k for k in ANCHORS if k <= H]

    # 标签：市场 k 期累计对数收益
    Y = {}
    for k in anchors:
        v = np.full(T, np.nan)
        v[:T - k] = mkt[k:] - mkt[:-k]
        Y[k] = v

    fl = _time_folds(np.isfinite(X).all(axis=1) & np.isfinite(Y[anchors[-1]]), H)
    res = dict(period=period, H=H, stride=stride, index=index, anchors=anchors,
               n_dates=int(T), folds=[])
    okrow = np.isfinite(X).all(axis=1) & np.isfinite(Y[anchors[-1]])
    if verbose:
        print("\n=== 市场腿 %s H=%d 指数=%s：%d 个时点（可用 %d），特征 %d 个 ==="
              % (period, H, index, T, int(okrow.sum()), X.shape[1]), flush=True)

    for fd in fl:
        idx = np.arange(T)
        tr = (idx + H < fd["start"]) & okrow
        cal = np.zeros(T, dtype=bool)          # 无独立标定段
        te = (idx >= fd["start"]) & (idx < fd["end"]) & okrow
        if tr.sum() < 80 or te.sum() < 20:
            print("  折%d 样本不足（%d/%d/%d）" % (fd["idx"], tr.sum(), cal.sum(), te.sum()), flush=True)
            continue
        Xtr, Xcal, Xte = X[tr], X[cal], X[te]
        mu_, sd_ = Xtr.mean(axis=0), Xtr.std(axis=0)
        sd_[sd_ < 1e-9] = 1.0
        Ztr, Zcal, Zte = (Xtr - mu_) / sd_, (Xcal - mu_) / sd_, (Xte - mu_) / sd_
        # 标定段并进训练（市场腿样本本来就少；标定段只用于选模型宽度，这里直接合并训练）
        Zfit = np.vstack([Ztr, Zcal])
        Yfit = {k: np.concatenate([Y[k][tr], Y[k][cal]]) for k in anchors}

        per_k, pred_path, act_path, pred_lgb = {}, [], [], []
        for k in anchors:
            y_fit, y_te = Yfit[k], Y[k][te]
            p_r = _ridge(Zfit, y_fit, Zte)
            p_g = _lgbm(Zfit, y_fit, Zte, seed=seed)
            base_med = float(np.median(y_fit))
            ok = np.isfinite(y_te)
            per_k[k] = dict(
                mae_ridge=float(np.mean(np.abs(p_r[ok] - y_te[ok])) * 100),
                mae_lgbm=float(np.mean(np.abs(p_g[ok] - y_te[ok])) * 100),
                mae_zero=float(np.mean(np.abs(y_te[ok])) * 100),
                mae_med=float(np.mean(np.abs(base_med - y_te[ok])) * 100),
                med=base_med)
            pred_path.append(np.where(ok, p_r, np.nan))
            pred_lgb.append(np.where(ok, p_g, np.nan))
            act_path.append(np.where(ok, y_te, np.nan))
        P2 = np.column_stack(pred_path)
        PL = np.column_stack(pred_lgb)
        A2 = np.column_stack(act_path)

        def _path_stats(P):
            mae_m = float(np.nanmean(np.abs(P - A2)) * 100)
            mae_z = float(np.nanmean(np.abs(A2)) * 100)
            rowd = np.nanmean(np.abs(P - A2), axis=1) - np.nanmean(np.abs(A2), axis=1)
            dd = np.arange(T)[te]
            ok2 = np.isfinite(rowd)
            lo, hi, pv = _boot_diff(dd[ok2], rowd[ok2], seed=seed)
            per = {k: float(np.nanmean(np.abs(P[:, i] - A2[:, i])) * 100
                            - np.nanmean(np.abs(A2[:, i])) * 100)
                   for i, k in enumerate(anchors)}
            return dict(mae_path=mae_m, mae_zero=mae_z, delta=mae_m - mae_z,
                        ci=[lo * 100, hi * 100], p=pv,
                        sign_agree=int(sum(1 for v in per.values() if v < 0)),
                        end_delta=per[anchors[-1]], per_k=per)

        st_r, st_g = _path_stats(P2), _path_stats(PL)
        # 与"无条件中位"比：把中位当常数路径
        med_path = np.column_stack([
            np.full(int(te.sum()), per_k[k]["med"]) for k in anchors])
        mae_med_path = float(np.nanmean(np.abs(med_path - A2)) * 100)
        f = dict(idx=int(fd["idx"]), n_tr=int(tr.sum()), n_cal=int(cal.sum()), n_te=int(te.sum()),
                 test=(str(d.dates[int(fd["start"])]), str(d.dates[int(fd["end"]) - 1])),
                 ridge=st_r, lgbm=st_g,
                 mae_med_path=mae_med_path,
                 mae_zero_path=st_r["mae_zero"],
                 detail={str(k): per_k[k] for k in anchors})
        res["folds"].append(f)
        if verbose:
            print("\n  ── 市场腿 %s H=%d 折 %d：训练 %d + 标定 %d 个时点 / 测试 %d（%s~%s）"
                  % (period, H, f["idx"], f["n_tr"], f["n_cal"], f["n_te"],
                     f["test"][0], f["test"][1]), flush=True)
            print("     %-6s %10s %10s %10s %10s" % ("锚点", "Ridge MAE", "LGBM MAE", "零漂移", "无条件中位"))
            for k in anchors:
                v = per_k[k]
                print("     %-6d %10.2f %10.2f %10.2f %10.2f"
                      % (k, v["mae_ridge"], v["mae_lgbm"], v["mae_zero"], v["mae_med"]), flush=True)
            print("     路径：Ridge %.2f（Δ %+0.2f，CI[%+.2f,%+.2f] p=%.3f，同号 %d/%d）｜"
                  "无条件中位 %.2f｜零漂移 %.2f"
                  % (st_r["mae_path"], st_r["delta"], st_r["ci"][0], st_r["ci"][1], st_r["p"],
                     st_r["sign_agree"], len(anchors), mae_med_path, st_r["mae_zero"]), flush=True)
        if pg is not None:
            pg.tick(extra="（市场腿 %s H=%d 折%d）" % (period, H, f["idx"]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--index", default="ew", choices=["ew", "cw"])
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = CFG if a.all else [(a.period, a.H, 3)]
    pg = Progress(total=len(cfg) * 3, label="进度")
    t0 = time.time()
    out = []
    for p, h, st in cfg:
        r = run(p, h, st, index=a.index, pg=pg)
        if r and r["folds"]:
            out.append(r)
    fp = a.out or os.path.join(ROOT, "data", "trend", "market_leg_v42.json")
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pg.finish("市场腿跑完")

    print("\n" + "=" * 100)
    print("  V4.2 P1 判据：三折路径 MAE 全优于零漂移 + CI 上界<0 + 终点不恶化 + 同号 + Holm + **优于无条件中位**")
    print("=" * 100)
    keys, pv = [], []
    for res in out:
        for name in ("ridge", "lgbm"):
            keys.append((res["period"], res["H"], res["index"], name))
            ps = [f[name]["p"] for f in res["folds"]]
            pv.append(float(np.median(ps)) if ps else 1.0)
    adj = _holm(np.array(pv)) if pv else np.array([])
    for i, (p, h, idx, name) in enumerate(keys):
        res = [r for r in out if r["period"] == p and r["H"] == h][0]
        fs = [f[name] for f in res["folds"]]
        n = len(fs)
        ok_pm = sum(1 for v in fs if v["delta"] < 0)
        ok_ci = sum(1 for v in fs if v["ci"][1] < 0)
        ok_ed = sum(1 for v in fs if v["end_delta"] <= 0.05)
        ok_sg = sum(1 for v in fs if v["sign_agree"] >= len(res["anchors"]) - 2)
        ok_med = sum(1 for v, f in zip(fs, res["folds"]) if v["mae_path"] < f["mae_med_path"])
        passed = (n >= 2 and ok_pm == n and ok_ci == n and ok_ed == n and ok_sg == n
                  and ok_med == n and adj[i] < 0.05)
        print("  %s H=%-3d %s %-5s 路径更优 %d/%d  CI<0 %d/%d  终点 %d/%d  同号 %d/%d  胜中位 %d/%d"
              "  Holm p=%.4f → %s"
              % (p, h, idx, name, ok_pm, n, ok_ci, n, ok_ed, n, ok_sg, n, ok_med, n,
                 adj[i], "✔通过" if passed else "不通过"))
    print("\n结果写入 %s（用时 %s）" % (fp, fmt_sec(time.time() - t0)))


if __name__ == "__main__":
    main()
