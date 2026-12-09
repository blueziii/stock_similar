# -*- coding: utf-8 -*-
"""P1 可行性探针：逐期累计收益的多分位预测 R_{t,k} = ln(C_{t+k} / C_t)。

要回答三个问题（一个探针全答完，再决定要不要全力投入）：

  1. 中心路径 P50 能不能赢**零漂移**（R=0，即"不涨不跌"）？
  2. P50 能不能赢**历史均值**基线？
  3. P10~P90 的**区间覆盖率**是不是接近名义的 80%？

目标口径（按 spec）：
    R_{t,k} = ln(C_{t+k} / C_t)   k = 1..H
  对每个 k 用分位数回归（LightGBM objective=quantile, alpha=0.1/0.5/0.9）各训一个模型。

刻意**不做**的事：
  - 不抽残差、不造随机波动 —— 路径的每一格都是模型输出；
  - 不跨 k 插值造平滑（只验 k 的子集，相邻 k 之间不做插值，避免"看起来连续"骗自己）；
  - 不拿分类模型的分数换算收益率。

验收（时间顺序样本外，单折，带 purge）：
  - 训练集只用到"标签在测试段开始前已经成熟"的时点（didx + H < test_start）；
  - 逐 k 报：P50 的 MAE（百分点）、相对零漂移/历史均值的改进、方向命中；
  - 逐 k 报：80% 区间覆盖率、Winkler 分数；
  - 汇总：全路径平均 MAE、终点 MAE、平均覆盖率。

输出 data/trend/path_quantile_probe_{period}_H{H}.json
"""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, "data", "trend")
Q = (0.1, 0.5, 0.9)          # 分位
MIN_TRAIN = 20_000           # 训练行数下限，不够就直接判证据不足


def build_targets(td, H=60, stride=10, ks=None, min_hist=80, max_rows=None, seed=0,
                  panel=None):
    """面板特征 + 逐期累计对数收益矩阵。

    panel：可传入已经建好的面板（`load_or_build_panel(..., require_label=False)`），
    避免每次标定都重跑一遍特征工程。

    返回 dict(X, Y, didx, dates, ks, features)；Y[:, q] 对应 ks[q] 期的 R_{t,k}。
    标签用对数价格直接相减（cache 里存的就是 ln 价），t+k 越界或停牌 → NaN，训练/验收各自过滤。
    """
    P = panel if panel is not None else td.panel(H=H, stride=stride, min_hist=min_hist,
                                                 require_label=False)
    d = td.d
    j = P["jidx"]
    i = P["didx"]
    ks = list(ks or [1, 5, 10, 20, 30, 40, 50, H])
    Y = np.full((len(i), len(ks)), np.nan, dtype=np.float32)
    base = d.Lg[i, j].astype(np.float64)
    for c, k in enumerate(ks):
        tgt = i + k
        ok = tgt < d.T
        v = np.full(len(i), np.nan)
        v[ok] = d.Lg[tgt[ok], j[ok]].astype(np.float64) - base[ok]
        Y[:, c] = v
    keep = np.isfinite(Y).any(1) & np.isfinite(P["X"]).any(1)
    X, Y = P["X"][keep], Y[keep]
    i2, dates, j2 = i[keep], P["dates"][keep], j[keep]
    if max_rows and len(X) > max_rows:
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(X), size=max_rows, replace=False)
        sel.sort()
        X, Y, i2, dates, j2 = X[sel], Y[sel], i2[sel], dates[sel], j2[sel]
    return dict(X=X, Y=Y, didx=i2, jidx=j2, dates=dates, ks=ks, features=P["features"])


def winkler(y, lo, hi, alpha=0.2):
    """区间分数（越小越好）。名义覆盖率 1-alpha。"""
    w = hi - lo
    pen = np.where(y < lo, lo - y, np.where(y > hi, y - hi, 0.0))
    return float(np.mean(w + (2.0 / alpha) * pen))


def _boot_mae_ci(abs_err, didx, B=400, seed=0):
    """MAE 的区块 bootstrap 置信区间（按**时点整块**重抽）。

    同一时点上的几千只股票高度相关，按行重抽会把 CI 压得极窄（假的"很确定"）。
    返回 [lo, hi]，单位与 mae_pt 一致（百分点）；时点太少返回 None。
    """
    try:
        u = np.array(sorted(set(didx.tolist())))
        if len(u) < 5:
            return None
        idx_of = {d: np.where(didx == d)[0] for d in u}
        rng = np.random.default_rng(seed)
        vals = []
        for _ in range(B):
            pick = rng.choice(u, len(u), replace=True)
            ii = np.concatenate([idx_of[d] for d in pick])
            vals.append(float(np.mean(abs_err[ii])) * 100)
        vals = np.array(vals)
        return [round(float(np.percentile(vals, 2.5)), 3),
                round(float(np.percentile(vals, 97.5)), 3)]
    except Exception:
        return None


def run(period="d", H=60, stride=10, ks=None, test_frac=0.25, n_estimators=60,
        seed=0, save=True, max_train=None):
    t0 = time.time()
    from trend.data import TrendData
    td = TrendData(period)
    P = build_targets(td, H=H, stride=stride, ks=ks, max_rows=None)
    X, Y, didx, ks = P["X"], P["Y"], P["didx"], P["ks"]
    uniq = np.unique(didx)
    n_date = len(uniq)
    cut_i = int(round(n_date * (1 - test_frac)))
    test_start = uniq[cut_i]
    tr = didx + H < test_start          # purge：标签必须在测试段开始前成熟
    te = didx >= test_start
    print(f"[probe] {period} H={H} stride={stride}：{len(X):,} 行 / {n_date} 个时点；"
          f"训练 {int(tr.sum()):,} 行，测试 {int(te.sum()):,} 行；k = {ks}")
    if int(tr.sum()) < MIN_TRAIN or int(te.sum()) < 500:
        print("[probe] 样本不足，无法验收")
        return dict(period=period, H=H, status="insufficient",
                    n_train=int(tr.sum()), n_test=int(te.sum()))

    try:
        import lightgbm as lgb
    except Exception as e:
        print(f"[probe] 没有 lightgbm：{e!r}")
        return dict(period=period, H=H, status="no_lightgbm")

    Xtr_all, Xte_all = X[tr], X[te]
    # 测试段的时点下标单独留一份：`didx` 是全量长度，先按 `te` 取子集才能与 `ok` 对齐
    # （原来直接 `didx[ok]`，ok 是测试子集上的掩码 → 长度不匹配，整份脚本 IndexError）
    didx_te = didx[te]
    if max_train and len(Xtr_all) > max_train:
        rng = np.random.default_rng(seed)
        sel = rng.choice(len(Xtr_all), size=max_train, replace=False)
        sel.sort()
        Xtr_all = Xtr_all[sel]
        Ytr_all = Y[tr][sel]
    else:
        Ytr_all = Y[tr]
    Yte_all = Y[te]

    params = dict(objective="quantile", learning_rate=0.06, num_leaves=31,
                  min_child_samples=200, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.7, reg_lambda=1.0, n_jobs=6, verbose=-1, seed=seed)

    pred = {q: np.full(Yte_all.shape, np.nan) for q in Q}
    for c, k in enumerate(ks):
        ok_tr = np.isfinite(Ytr_all[:, c])
        if ok_tr.sum() < 5000:
            continue
        Xt, yt = Xtr_all[ok_tr], Ytr_all[ok_tr, c]
        for q in Q:
            m = lgb.LGBMRegressor(objective="quantile", alpha=q, n_estimators=n_estimators,
                                  **{kk: vv for kk, vv in params.items() if kk != "objective"})
            m.fit(Xt, yt)
            pred[q][:, c] = m.predict(Xte_all)
        print(f"  k={k:>3} 训练 {len(yt):,} 行 → 完成", flush=True)
    # 逐 k 单调投影：P10 ≤ P50 ≤ P90（分位数模型各自独立训练，交叉必须强制修掉）
    viol = 0
    for c in range(len(ks)):
        p10, p50, p90 = pred[0.1][:, c], pred[0.5][:, c], pred[0.9][:, c]
        m = np.isfinite(p10) & np.isfinite(p50) & np.isfinite(p90)
        viol += int((p10[m] > p50[m]).sum() + (p50[m] > p90[m]).sum()
                    + (p10[m] > p90[m]).sum())
        # 逐个样本把三个分位**排序**成正序。原来的 np.clip(p50, p10, p90) 在 p10>p90 时
        # 直接返回 p90（因为 amin>amax 时 clip 取 amax），于是 p50:=p90 仍然 < p10，
        # 留下 lo>hi 的**负宽度**区间：Winkler 里的 w=hi-lo 变负 → 分数被压低（看起来更好），
        # 覆盖率又把这类行记为未覆盖，两个指标互相矛盾。
        if m.any():
            stacked = np.sort(np.stack([p10[m], p50[m], p90[m]], axis=1), axis=1)
            p10[m], p50[m], p90[m] = stacked[:, 0], stacked[:, 1], stacked[:, 2]
        pred[0.1][:, c], pred[0.5][:, c], pred[0.9][:, c] = p10, p50, p90

    # ---- 逐 k 评分 ----
    rows = []
    for c, k in enumerate(ks):
        y = Yte_all[:, c]
        ok = np.isfinite(y) & np.isfinite(pred[0.5][:, c])
        if ok.sum() < 100:
            continue
        yk = y[ok]
        p50, p10, p90 = pred[0.5][ok, c], pred[0.1][ok, c], pred[0.9][ok, c]
        mae = np.abs(p50 - yk)
        mae0 = np.abs(yk)                                   # 零漂移
        ytr_k = Ytr_all[:, c]
        ytr_k = ytr_k[np.isfinite(ytr_k)]
        mu = float(np.mean(ytr_k)) if ytr_k.size else 0.0
        mae_mu = np.abs(mu - yk)                            # 历史均值
        # 常数分位区间基线：训练集的分位数固定不动，完全不看特征。
        # 这是"区间到底有没有条件信息"的正确对照——零宽区间的 Winkler 没有意义。
        c10, c90 = (np.percentile(ytr_k, [10, 90]) if ytr_k.size > 100 else (-np.inf, np.inf))
        cov = float(np.mean((yk >= p10) & (yk <= p90)))
        cov_c = float(np.mean((yk >= c10) & (yk <= c90)))
        # 方向命中：预测符号 == 实际符号（实际恰为 0 视为不中）；
        # 基线取"永远猜多数方向"的命中率（原来只给 mean(yk<=0)，不是可比的基线）
        hit = (np.sign(p50) == np.sign(yk)) & (np.sign(yk) != 0)
        rows.append(dict(
            k=int(k), n=int(ok.sum()),
            # n 是**面板行数**（同一时点上几千只股票），不是独立样本量；
            # 独立样本数 ≈ 不同时点个数。两个都给，报告里不许只引用 n。
            n_dates=int(len(set(didx_te[ok].tolist()))),
            # MAE 的区块 bootstrap CI（按时点整块重抽，保留同期截面相关）
            mae_ci_pt=_boot_mae_ci(np.abs(p50 - yk), didx_te[ok]),
            mae_pt=round(float(np.mean(mae)) * 100, 3),
            mae_zero_pt=round(float(np.mean(mae0)) * 100, 3),
            mae_mean_pt=round(float(np.mean(mae_mu)) * 100, 3),
            gain_vs_zero_pt=round(float(np.mean(mae0 - mae)) * 100, 3),
            gain_vs_mean_pt=round(float(np.mean(mae_mu - mae)) * 100, 3),
            hit_pct=round(float(np.mean(hit)) * 100, 2),
            hit_zero_pct=round(float(max(np.mean(yk > 0), np.mean(yk <= 0))) * 100, 2),
            cov_pct=round(cov * 100, 2),
            width_pt=round(float(np.mean(p90 - p10)) * 100, 2),
            winkler=round(winkler(yk, p10, p90) * 100, 3),
            cov_const_pct=round(cov_c * 100, 2),
            width_const_pt=round(float(c90 - c10) * 100, 2),
            winkler_const=round(winkler(yk, np.full_like(yk, c10), np.full_like(yk, c90)) * 100, 3),
        ))

    gains = np.array([r["gain_vs_zero_pt"] for r in rows])
    covs = np.array([r["cov_pct"] for r in rows])
    wink = np.array([r["winkler"] for r in rows])
    winkc = np.array([r["winkler_const"] for r in rows])
    res = dict(period=period, H=H, stride=stride, ks=[int(k) for k in ks],
               status="ok", n_train=int(tr.sum()), n_test=int(te.sum()),
               test_start=str(td.d.dates[test_start]),
               quantile_violations_before_projection=int(viol),
               path_mae_pt=round(float(np.mean([r["mae_pt"] for r in rows])), 3),
               path_mae_zero_pt=round(float(np.mean([r["mae_zero_pt"] for r in rows])), 3),
               mean_gain_vs_zero_pt=round(float(gains.mean()), 3),
               folds_gain_pos=int((gains > 0).sum()), folds=int(gains.size),
               mean_cov_pct=round(float(covs.mean()), 2),
               cov_min_pct=round(float(covs.min()), 2), cov_max_pct=round(float(covs.max()), 2),
               mean_winkler=round(float(wink.mean()), 3),
               mean_winkler_const=round(float(winkc.mean()), 3),
               winkler_better_k=int((wink < winkc).sum()),
               per_k=rows,
               verdict=dict(
                   center=("P50 平均优于零漂移" if gains.mean() > 0 else "P50 平均输给零漂移"),
                   center_all_k=(bool((gains > 0).all())),
                   # 覆盖率闸门收紧到 68%~92%：原来 60%~95% 几乎不可能失败，
                   # 实测 73.27% 也被写成"接近名义 80%"（离名义差 6.7pt）。
                   interval=(("区间覆盖率接近名义 80%%（%.1f%%）" % covs.mean())
                             if 68 <= covs.mean() <= 92 else
                             ("区间过窄（覆盖率 %.1f%% < 68%%）" % covs.mean() if covs.mean() < 68
                              else "区间过宽（覆盖率 %.1f%% > 92%%）" % covs.mean())),
                   interval_skill=("条件区间优于常数分位区间" if wink.mean() < winkc.mean()
                                   else "条件区间没有优于常数分位区间"),
                   note="探针只跑单折，过与不过都要再看多折；这里先回答'有没有信号'"))
    print("\n=== 逐 k ===")
    print("   k      P50   零漂移   均值基线   改进/零   方向命中  覆盖率  (常数区间)  区间宽   Winkler  常数Winkler")
    for r in rows:
        print(f" {r['k']:>3} {r['mae_pt']:7.2f} {r['mae_zero_pt']:7.2f} {r['mae_mean_pt']:9.2f}"
              f" {r['gain_vs_zero_pt']:+9.2f} {r['hit_pct']:8.1f}% {r['cov_pct']:6.1f}% {r['cov_const_pct']:9.1f}%"
              f" {r['width_pt']:7.2f} {r['winkler']:9.2f} {r['winkler_const']:11.2f}")
    print("\n=== 结论 ===")
    print(f"  {res['verdict']['center']}（全路径平均改进 {res['mean_gain_vs_zero_pt']:+.2f}pt，"
          f"{res['folds_gain_pos']}/{res['folds']} 个 k 为正；每 k 都为正 = {res['verdict']['center_all_k']}）")
    print(f"  {res['verdict']['interval']}（平均覆盖 {res['mean_cov_pct']:.1f}%，"
          f"范围 {res['cov_min_pct']:.1f}%~{res['cov_max_pct']:.1f}%，名义 80%）")
    print(f"  {res['verdict']['interval_skill']}（Winkler 模型 {res['mean_winkler']:.2f} "
          f"vs 常数区间 {res['mean_winkler_const']:.2f}；{res['winkler_better_k']}/{len(rows)} 个 k 更优）")
    print(f"  分位数交叉（投影前）：{viol} 处")
    print(f"用时 {time.time()-t0:.0f}s")
    if save:
        fp = os.path.join(OUT, f"path_quantile_probe_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"已写入 {fp}")
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="d")
    ap.add_argument("--H", type=int, default=60)
    ap.add_argument("--stride", type=int, default=10)
    ap.add_argument("--ks", default="", help="逗号分隔，默认 1,5,10,20,30,40,50,H")
    ap.add_argument("--test-frac", type=float, default=0.25)
    ap.add_argument("--trees", type=int, default=60)
    ap.add_argument("--max-train", type=int, default=300000)
    a = ap.parse_args()
    ks = [int(x) for x in a.ks.split(",") if x.strip()] or None
    run(a.period, a.H, a.stride, ks, a.test_frac, a.trees, max_train=a.max_train)
