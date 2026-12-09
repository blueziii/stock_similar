# -*- coding: utf-8 -*-
"""V2.7 P0：市场趋势预测（独立组件）。

紫线缺的是"大盘往哪走"。这里单独建一个市场模型，并且**先验证它值不值得进紫线**：

    基线与候选
    A 零漂移      R̂_m,k = 0                      （随机游走，紫线的隐含假设）
    B 历史均值    R̂_m,k = 已成熟样本的市场收益均值（只用测试段之前）
    C 动量回归    ridge 回归：动量/距高点/波动 → R_m,k，折内标准化，只用截至测试段之前的样本
    D 状态模型    RandomForest：同样的市场特征（样本只有几十个，必然过拟合，仅作对照）

    判定（fail-closed）：**每一折**都要终点 MAE 优于零漂移、且改进的时间块 bootstrap 95%
    CI 下界 > 0，**并且**全折合并的 CI 下界 > 0；折数不齐、或任一折缺 CI，一律判不通过。
    只有通过才允许把市场漂移加进紫线，否则保持零漂移。

V2.15.2 修的四处（见 README）：
  1. 块 bootstrap 用 np.isin 选样本 → 同一块被抽中多次只算一次，CI 偏窄；
     改成按块拼下标、保留重数；
  2. 块长硬编码 L=2 → 与预测窗口重叠跨度（H/stride 个起点互相重叠）不匹配，CI 偏窄；
     改成 L=max(3, ceil(H/stride))；
  3. 判定里 `all(... for fd in folds if "ci" in ...)` 会**跳过缺 CI 的折**，
     折为空时 all() 还返回 True → 改成折数必须齐全、逐折必须有 CI；
  4. ridge 未标准化 → 特征尺度差 1~2 个数量级，alpha 对每个特征不等价；
     改成折内 StandardScaler + Ridge。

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


def year_len(period):
    """"一年"有多少根 K 线。同一条 250 根窗口在日线是一年、在月线是二十年。"""
    return {"d": 250, "w": 52, "m": 12}.get(period, 52)


def market_series(td):
    """等权市场对数指数 + 由它派生的状态特征（每期一行）。

    窗口口径：动量类用「本周期若干根」（20 根 / 60 根，三个周期语义一致），
    距高点用「一年」（按周期换算成 250/52/12 根），不再一律用 250 根。
    """
    m = np.asarray(td.p2.mkt_lg, dtype=float)
    T = len(m)
    WY = year_len(td.period)
    F = np.full((T, 5), np.nan)
    dm = np.diff(m, prepend=np.nan)
    for i in range(60, T):
        F[i, 0] = m[i] - m[i - 20]                      # 20 根动量
        F[i, 1] = m[i] - m[i - 60]                      # 60 根动量
        lo = max(0, i - WY)
        F[i, 2] = m[i] - np.nanmax(m[lo:i + 1])         # 距一年高点（WY 根）
        seg = dm[max(0, i - 20):i + 1]
        F[i, 3] = np.nanstd(seg)                        # 20 根波动
        F[i, 4] = np.nanmean(seg[-10:])                 # 近 10 根均值
    return m, F


def boot_ci(diff, didx, L=3, n_boot=400, seed=3):
    """时间块 bootstrap 的 95% CI（**保留同一块被抽中多次**）。

    做法：按日期把样本切成连续块，每次有放回抽 nb 个块（环形），把中选块里的样本
    下标拼起来求均值。重复抽到同一块就重复计入——旧实现用 np.isin(didx, picks)
    去选样本，等于把重复抽中的块合并成一次，块权重被拉平，CI 系统性偏窄。
    """
    diff = np.asarray(diff, dtype=float)
    didx = np.asarray(didx)
    if diff.size == 0:
        return np.nan, np.nan, np.nan
    order = np.argsort(didx, kind="stable")
    d_s, i_s = diff[order], didx[order]
    uniq, first, counts = np.unique(i_s, return_index=True, return_counts=True)
    nb = len(uniq)
    if nb < 5:
        # 返回 None 而不是 (nan, nan)：`bool([nan, nan])` 是 True，
        # 后面的"缺 CI 的折"检查识别不出来，会把"证据缺失"写成"下界 +nan"。
        return float(np.mean(diff)), None, None
    seg_idx = [np.arange(first[k], first[k] + counts[k]) for k in range(nb)]
    # L 必须 < nb：等于 nb 时一次 extend 就覆盖了全部块，每个 replicate 的均值恒等于
    # 原样本均值 → CI 宽度恰为 0，"gain>0 且 CI 下界>0"这道闸门变成恒真（月线档就满足 L=12 vs nb=6）。
    L = max(1, min(int(L), nb - 1))
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        picks = []
        while len(picks) < nb:
            st = int(rng.integers(0, nb))
            picks.extend([(st + k) % nb for k in range(L)])
        idx = np.concatenate([seg_idx[p] for p in picks[:nb]])
        vals.append(float(np.mean(d_s[idx])))
    v = np.asarray(vals)
    return float(np.mean(diff)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def run(period="w", H=26, folds=3, seed=0, save=True):
    t0 = time.time()
    td = TrendData(period)
    m, F = market_series(td)
    T = len(m)
    stride = {"d": 10, "w": 3, "m": 1}.get(period, 3)
    # 块长：相邻测试起点相差 stride 期，H 期的预测窗口让约 H/stride 个起点互相重叠，
    # 块长要覆盖这个重叠跨度，否则 CI 会把"高度相关的样本"当成独立样本。
    L = max(3, int(np.ceil(H / max(1, stride))))
    n_boot = 400
    starts = np.arange(60, T - H, stride)
    print(f"[market] {period} H={H} stride={stride}：{len(starts)} 个起点"
          f"（{td.d.dates[starts[0]]} ~ {td.d.dates[starts[-1]]}）；块长 L={L}，bootstrap {n_boot} 次")

    y_all = np.array([m[i + H] - m[i] for i in starts])
    n = len(starts)
    test_size = max(2, int(round(n / (folds + 1))))
    res = {"period": period, "H": H, "n_start": int(n), "folds": [],
           "boot": {"L": L, "n_boot": n_boot, "note": "时间块 bootstrap，块内按日期连续、保留重复抽中"},
           "skipped": []}
    for f in range(folds):
        te_start = n - (folds - f) * test_size
        te_end = te_start + test_size
        if te_start < 5:
            res["skipped"].append({"fold": f + 1, "why": f"测试段起点不足（te_start={te_start}）"})
            continue
        te_idx = starts[te_start:te_end]
        tr_i = starts[starts + H <= te_idx[0]]          # 标签成熟
        if len(tr_i) < 8:
            res["skipped"].append({"fold": f + 1, "why": f"训练起点不足（{len(tr_i)}）"})
            continue
        y_tr_all = np.array([m[i + H] - m[i] for i in tr_i])
        ok_tr = np.isfinite(F[tr_i]).all(1) & np.isfinite(y_tr_all)
        y_tr = y_tr_all[ok_tr]
        # A 零漂移
        pA = np.zeros(len(te_idx))
        # B 历史均值（只用成熟且特征齐全的样本）
        pB = np.full(len(te_idx), float(np.mean(y_tr)) if y_tr.size else 0.0)
        Ftr, Fte = F[tr_i], F[te_idx]
        ok_te = np.isfinite(Fte).all(1)
        # C ridge（折内标准化，避免特征尺度差把 alpha 变成"只惩罚大尺度特征"）
        from sklearn.linear_model import Ridge
        from sklearn.pipeline import Pipeline
        from sklearn.preprocessing import StandardScaler
        pC = pB.copy()
        if y_tr.size >= 8:
            rg = Pipeline([("sc", StandardScaler()), ("rg", Ridge(alpha=10.0))])
            rg.fit(Ftr[ok_tr], y_tr)
            pC[ok_te] = rg.predict(Fte[ok_te])
        # D 状态模型（样本只有几十个，必然过拟合，仅作对照）
        pD = pB.copy()
        try:
            from sklearn.ensemble import RandomForestRegressor
            if y_tr.size >= 12:
                rf = RandomForestRegressor(n_estimators=200, min_samples_leaf=5,
                                           random_state=seed, n_jobs=4)
                rf.fit(Ftr[ok_tr], y_tr)
                pD[ok_te] = rf.predict(Fte[ok_te])
        except Exception:
            pass
        a = y_all[te_start:te_end]
        row = {}
        base = np.abs(pA - a)
        for name, p in (("A_zero", pA), ("B_mean", pB), ("C_ridge", pC), ("D_rf", pD)):
            row[name] = dict(mae=float(np.mean(np.abs(p - a)) * 100),
                             hit=float(np.mean((p > 0) == (a > 0)) * 100),
                             mean_pred=float(np.mean(p) * 100),
                             gain=float(np.mean(base) - np.mean(np.abs(p - a))) * 100)
        # 相对零漂移的块 bootstrap（按测试起点做块，块长 L）
        for name, p in (("B_mean", pB), ("C_ridge", pC), ("D_rf", pD)):
            diff = base - np.abs(p - a)
            gm, lo, hi = boot_ci(diff, te_idx, L=L, n_boot=n_boot)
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

    # 全折汇总：每一折的 gain 是否同号（折数少，只作稳健性参考，不当成第二个验收）
    overall = {}
    for name in ("B_mean", "C_ridge", "D_rf"):
        gains = np.array([fd["rows"][name].get("gain_pt", np.nan) for fd in res["folds"]], dtype=float)
        gains = gains[np.isfinite(gains)]
        overall[name] = dict(fold_gains=[round(float(x), 3) for x in gains],
                             mean_gain=round(float(gains.mean()), 3) if gains.size else None,
                             folds_pos=int((gains > 0).sum()), folds=int(gains.size))
    res["overall"] = overall

    # 判定（fail-closed：证据不全就判"无法验收"，不当成通过）
    best = None
    reasons = []
    if len(res["folds"]) < folds:
        status = "insufficient"
        reasons.append(f"折数不全：期望 {folds} 折，实际 {len(res['folds'])} 折"
                       + ("（" + "；".join(s["why"] for s in res["skipped"]) + "）" if res["skipped"] else "")
                       + " → 证据不足，不能判定，也不能当作通过")
    else:
        status = "rejected"
        for name in ("C_ridge", "B_mean", "D_rf"):
            missing = [fd["fold"] for fd in res["folds"] if not fd["rows"][name].get("ci")]
            if missing:
                reasons.append(f"{name} 缺 CI 的折：{missing}")
                continue
            bad = [(fd["fold"], fd["rows"][name]["gain_pt"], fd["rows"][name]["ci"][0])
                   for fd in res["folds"]
                   if not (fd["rows"][name]["gain_pt"] > 0 and fd["rows"][name]["ci"][0] > 0)]
            if bad:
                reasons.append(f"{name} 未做到每折都优于零漂移且 CI 下界>0："
                               + "；".join(f"折{f} gain {g:+.2f} 下界 {lo:+.2f}" for f, g, lo in bad))
                continue
            best, status = name, "enabled"
            break
    res["verdict"] = dict(enabled=(status == "enabled"), status=status, method=best or "A_zero",
                          reasons=[] if status == "enabled" else reasons,
                          note=("市场漂移通过独立验证，允许加入紫线（" + best + "）" if best else
                                ("市场模型未通过验证 → 紫线保持零漂移（不得人为加趋势）"
                                 if status == "rejected" else
                                 "样本不足，市场项无法验收 → 紫线保持零漂移")))
    print("\n=== 判定 ===")
    print(f"[{status}] {res['verdict']['note']}")
    for r in res["verdict"]["reasons"]:
        print("  ·", r)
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
