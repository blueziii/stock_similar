# -*- coding: utf-8 -*-
"""V2.7 P0：市场趋势预测（独立组件）。

紫线现在缺的是"大盘往哪走"。这里单独建一个市场模型，并且**先验证它值不值得进紫线**：

    基线与候选
    A 零漂移      R̂_m,k = 0                      （随机游走，现紫线的隐含假设）
    B 历史均值    R̂_m,k = 过去所有(N-k)期市场收益的均值（只用已成熟样本）
    C 动量回归    ridge 回归：动量/距高点/波动 → R_m,k，只用截至测试段之前的样本
    D 状态模型    LightGBM：同样的市场特征（样本很少，很可能过拟合，作为对照）

    判定：只有当某个候选在**每一折**的终点 MAE 都优于零漂移，且改进的
    时间块 bootstrap 95% CI 下界 > 0，才允许把市场漂移加进紫线；否则保持零漂移。

输出 data/trend/path_market_{period}_H{H}.json
"""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from trend.data import TrendData  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")


def market_series(td):
    """等权市场对数指数 + 由它派生的状态特征（每期一行）。"""
    m = np.asarray(td.p2.mkt_lg, dtype=float)
    T = len(m)
    F = np.full((T, 5), np.nan)
    dm = np.diff(m, prepend=np.nan)
    for i in range(60, T):
        F[i, 0] = m[i] - m[i - 20]                      # 20 期动量
        F[i, 1] = m[i] - m[i - 60]                      # 60 期动量
        lo = max(0, i - 250)
        F[i, 2] = m[i] - np.nanmax(m[lo:i + 1])         # 距一年高点
        seg = dm[max(0, i - 20):i + 1]
        F[i, 3] = np.nanstd(seg)                        # 20 期波动
        F[i, 4] = np.nanmean(seg[-10:])                 # 近 10 期均值
    return m, F


def boot_ci(diff, didx, L=2, n_boot=200, seed=3):
    uniq = sorted(set(didx.tolist()))
    nb = len(uniq)
    if nb < 5:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        picks = []
        while len(picks) < nb:
            st = int(rng.integers(0, nb))
            picks += [uniq[(st + k) % nb] for k in range(L)]
        s = np.isin(didx, picks[:nb])
        if s.sum() >= 5:
            vals.append(float(np.mean(diff[s])))
    if not vals:
        return np.nan, np.nan, np.nan
    v = np.array(vals)
    return float(np.mean(diff)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def run(period="w", H=26, folds=3, seed=0, save=True):
    t0 = time.time()
    td = TrendData(period)
    m, F = market_series(td)
    T = len(m)
    # 候选日期：与面板一致（每 stride 期一个），这里用全部可用起点
    stride = {"d": 10, "w": 3, "m": 1}.get(period, 3)
    starts = np.arange(60, T - H, stride)
    print(f"[market] {period} H={H}：{len(starts)} 个起点（{td.d.dates[starts[0]]} ~ {td.d.dates[starts[-1]]}）")

    n = len(starts)
    test_size = max(2, int(round(n / (folds + 1))))
    res = {"period": period, "H": H, "n_start": int(n), "folds": []}
    for f in range(folds):
        te_start = n - (folds - f) * test_size
        te_end = te_start + test_size
        if te_start < 5:
            continue
        te_idx = starts[te_start:te_end]
        tr_i = starts[starts + H <= te_idx[0]]          # 标签成熟
        if len(tr_i) < 8:
            continue
        y_all = np.array([m[i + H] - m[i] for i in starts])
        # A 零漂移
        pA = np.zeros(len(te_idx))
        # B 历史均值（只用成熟样本）
        y_tr = np.array([m[i + H] - m[i] for i in tr_i])
        pB = np.full(len(te_idx), float(np.mean(y_tr)))
        # C ridge（市场特征）
        from sklearn.linear_model import Ridge
        Ftr, Fte = F[tr_i], F[te_idx]
        ok_tr = np.isfinite(Ftr).all(1) & np.isfinite(y_tr)
        pC = np.full(len(te_idx), float(np.mean(y_tr)))
        if ok_tr.sum() >= 8:
            rg = Ridge(alpha=10.0).fit(Ftr[ok_tr], y_tr[ok_tr])
            ok_te = np.isfinite(Fte).all(1)
            pC[ok_te] = rg.predict(Fte[ok_te])
        # D 状态模型（LightGBM/RF，样本很少，作为对照）
        pD = pB.copy()
        try:
            from sklearn.ensemble import RandomForestRegressor
            if ok_tr.sum() >= 12:
                rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                           random_state=seed, n_jobs=4)
                rf.fit(Ftr[ok_tr], y_tr[ok_tr])
                ok_te = np.isfinite(Fte).all(1)
                pD[ok_te] = rf.predict(Fte[ok_te])
        except Exception:
            pass
        a = y_all[te_start:te_end]
        row = {}
        for name, p in (("A_zero", pA), ("B_mean", pB), ("C_ridge", pC), ("D_rf", pD)):
            mae = float(np.mean(np.abs(p - a)) * 100)
            hit = float(np.mean((p > 0) == (a > 0)) * 100)
            row[name] = dict(mae=mae, hit=hit, mean_pred=float(np.mean(p) * 100),
                             gain=float(np.mean(np.abs(pA - a)) - np.mean(np.abs(p - a))) * 100)
        # 相对零漂移的块 bootstrap（按测试起点做块）
        base = np.abs(pA - a)
        for name, p in (("B_mean", pB), ("C_ridge", pC), ("D_rf", pD)):
            diff = base - np.abs(p - a)
            gm, lo, hi = boot_ci(diff, te_idx, L=2)
            row[name]["gain_pt"] = gm * 100
            row[name]["ci"] = [lo * 100, hi * 100]
        res["folds"].append(dict(fold=f + 1,
                                 test_dates=[str(td.d.dates[te_idx[0]]), str(td.d.dates[te_idx[-1]])],
                                 n_test=int(len(te_idx)), n_train=int(len(tr_i)), rows=row))
        print(f"\n折 {f+1}（{td.d.dates[te_idx[0]]} ~ {td.d.dates[te_idx[-1]]}，训练 {len(tr_i)} 个起点）")
        for name in ("A_zero", "B_mean", "C_ridge", "D_rf"):
            r = row[name]
            ci = r.get("ci")
            gain = r.get("gain_pt")
            print(f"  {name:<8} MAE {r['mae']:5.2f}pt  方向命中 {r['hit']:5.1f}%  "
                  f"均值预测 {r['mean_pred']:+.2f}%  "
                  + (f"相对零漂移 {gain:+.2f}pt [{ci[0]:+.2f},{ci[1]:+.2f}]" if ci else "（基准）"))

    # 判定：每折都要优于零漂移且 CI 下界 > 0
    best = None
    for name in ("C_ridge", "B_mean", "D_rf"):
        ok = all((fd["rows"][name].get("gain_pt", -1) > 0 and fd["rows"][name].get("ci", [-1])[0] > 0)
                 for fd in res["folds"] if "ci" in fd["rows"][name] and res["folds"])
        if ok:
            best = name
            break
    res["verdict"] = dict(enabled=best is not None, method=best or "A_zero",
                          note=("市场漂移可通过独立验证，允许加入紫线" if best else
                                "市场模型未通过验证 → 紫线保持零漂移（不得人为加趋势）"))
    print("\n=== 判定 ===")
    print(res["verdict"]["note"])
    if save:
        fp = os.path.join(OUT, f"path_market_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--folds", type=int, default=3)
    a = ap.parse_args()
    run(a.period, a.H, a.folds)
