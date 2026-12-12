# -*- coding: utf-8 -*-
"""震荡区间「上沿会拓展多少」的条件预测（V3.51 唯一通过预注册判据的结构，V3.52 接入用）。

V3.51 收口结论（`scripts/eval_struct_v351.py`，三档位 × 三折）：
  · 事件 = 效率比 ER ≤ 该折训练段 20% 分位（最近 H 期最"磨"的震荡）；
  · 标签 = `up = max_{k≤H} L[t+k] − max(L[t−K..t])`（上沿突破幅度，可负），K = H；
  · 只用 6 维结构特征 + LightGBM(L1) 就能相对"训练段中位"改善 0.83~2.06pp（7%~15%），
    九格 Holm 后全部显著；而"只按 ER 分档查表"几乎零增量 → 增量来自**连续结构量**。
  · 注意口径：它改善的是**幅度**（区间会向上沿拓展多少），不是方向。

本模块把同一套特征/标签/模型抽出来，供 `scripts/eval_regime_path.py --d6` 做接入检验：
用它预测的 `up` 代替 D4 里 `|MDD| = k·σ√H` 的幅度标定（把形态的上沿摆到预测位置），
比较逐期价格 MAE 是否真的下降。

特征 6 维（全部只用 as_of 及之前）：
    距前 K 期高点 (L[t] − max L[t−K..t−1])、近 5 期波动、近 5/20 期波动比、
    距 20 期均线、效率比 ER、当前 K 期振幅
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

FEATS = ["gap_hi", "rv5", "rv_ratio", "ma20_gap", "eff", "range_w"]


def _g(d, i, j, off, T):
    idx = i + off
    ok = (idx >= 0) & (idx <= T - 1)
    v = np.asarray(d.Lg[np.clip(idx, 0, T - 1), j], dtype=np.float64)
    return np.where(ok, v, np.nan)


def struct_features(d, i, j, H):
    """(n,) 索引 → (n, 6) 结构特征。i/j 必须是数组。"""
    i = np.atleast_1d(np.asarray(i, dtype=np.int64))
    j = np.atleast_1d(np.asarray(j, dtype=np.int64))
    T = int(d.T)
    K = int(H)
    L0 = _g(d, i, j, 0, T)
    hi_prev = np.full(i.size, -np.inf)
    hi_incl = np.full(i.size, -np.inf)
    lo_incl = np.full(i.size, np.inf)
    absum = np.zeros(i.size)
    for off in range(K + 1):
        v = _g(d, i, j, -off, T)
        ok = np.isfinite(v)
        if off >= 1:
            hi_prev = np.where(ok & (v > hi_prev), v, hi_prev)
        hi_incl = np.where(ok & (v > hi_incl), v, hi_incl)
        lo_incl = np.where(ok & (v < lo_incl), v, lo_incl)
        if off >= 1:
            p = _g(d, i, j, -off + 1, T)
            absum = absum + np.where(np.isfinite(v) & np.isfinite(p), np.abs(p - v), 0.0)
    net = L0 - _g(d, i, j, -K, T)
    eff = np.abs(net) / np.where(absum > 1e-9, absum, np.nan)
    r5 = np.column_stack([_g(d, i, j, -k + 1, T) - _g(d, i, j, -k, T) for k in range(1, 6)])
    r20 = np.column_stack([_g(d, i, j, -k + 1, T) - _g(d, i, j, -k, T) for k in range(1, 21)])
    rv5 = np.nanstd(r5, axis=1)
    rv20 = np.nanstd(r20, axis=1)
    ma20 = np.nanmean(np.column_stack([_g(d, i, j, -k, T) for k in range(20)]), axis=1)
    S = np.column_stack([
        L0 - hi_prev,
        rv5,
        rv5 / np.where(rv20 > 1e-9, rv20, np.nan),
        L0 - ma20,
        eff,
        hi_incl - lo_incl,
    ]).astype(np.float32)
    return S, dict(L0=L0, hi_incl=hi_incl, lo_incl=lo_incl, eff=eff,
                   hi_prev=hi_prev)


def label_up(d, i, j, H):
    """up = max_{k≤H} L[t+k] − max(L[t−K..t])；未成熟的给 nan。"""
    i = np.atleast_1d(np.asarray(i, dtype=np.int64))
    j = np.atleast_1d(np.asarray(j, dtype=np.int64))
    T = int(d.T)
    fut = np.full((i.size, int(H)), np.nan)
    for k in range(1, int(H) + 1):
        fut[:, k - 1] = _g(d, i, j, k, T)
    mat = np.isfinite(fut).all(axis=1) & (i + int(H) <= T - 1)
    S, aux = struct_features(d, i, j, H)
    up = np.max(fut, axis=1) - aux["hi_incl"]
    up = np.where(mat, up, np.nan)
    return up, S, aux


def train_model(td, H, cutoff, n_rows=40000, q=0.20, seed=0):
    """在**训练段**（标签成熟且 i ≤ cutoff−H）上拟合"上沿拓展"模型。

    返回 dict(model, thr_eff, n, note)：
      · thr_eff 是"震荡事件"的效率比阈值（训练段 20% 分位），接入时用它判断样本在不在子集里；
      · 模型只在事件子集上训练（与 V3.51 验证过的口径一致）。
    """
    import lightgbm as lgb

    d = td.d
    T = int(d.T)
    lo = max(60, int(H))
    hi = int(cutoff - H)
    if hi - lo < 40:
        return None
    stride = {"d": 10, "w": 3, "m": 1}.get(td.period, 3)
    rng = np.random.default_rng(seed)
    I, J = [], []
    per = max(1, n_rows // max(1, (hi - lo) // max(1, stride)))
    for i in range(lo, hi, max(1, stride)):
        ok = np.isfinite(d.Lg[i]) & np.isfinite(d.Lg[min(i + H, T - 1)])
        idx = np.flatnonzero(ok)
        if idx.size == 0:
            continue
        pick = rng.choice(idx, size=min(per * 6, idx.size), replace=False)
        I.append(np.full(pick.size, i, dtype=np.int64))
        J.append(pick.astype(np.int64))
    if not I:
        return None
    i_all = np.concatenate(I)
    j_all = np.concatenate(J)
    up, S, aux = label_up(d, i_all, j_all, H)
    ok = np.isfinite(up) & np.isfinite(S).all(axis=1) & np.isfinite(aux["eff"])
    if int(ok.sum()) < 3000:
        return None
    thr = float(np.nanquantile(aux["eff"][ok], q))
    ev = ok & (aux["eff"] <= thr)
    if int(ev.sum()) < 1000:
        return None
    m = lgb.LGBMRegressor(objective="l1", n_estimators=400, learning_rate=0.05,
                          num_leaves=31, min_child_samples=300, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, n_jobs=6,
                          random_state=seed, deterministic=True, force_row_wise=True,
                          verbose=-1)
    m.fit(np.nan_to_num(S[ev], nan=0.0), up[ev])
    return dict(model=m, thr_eff=thr, n_train=int(ev.sum()),
                n_all=int(ok.sum()), feats=list(FEATS))


def predict(model, S):
    return np.asarray(model.predict(np.nan_to_num(np.atleast_2d(S), nan=0.0)),
                      dtype=np.float64)


def er_matrix(d, H):
    """整面板的**效率比** ER = |L[t]−L[t−K]| / Σ_{k=1..K}|ΔL|（向量化，只用历史）。

    用途：把"震荡事件子集"（ER ≤ 训练段 20% 分位）做成一张 (T, N) 掩码，
    这样取样时**直接从这个子集里抽**（否则随机抽 40 个样本只有 9 个落进子集，
    要做接入检验得跑十倍样本量）。
    """
    L = np.asarray(d.Lg, dtype=np.float64)
    T, N = L.shape
    K = int(H)
    dL = np.abs(np.diff(L, axis=0, prepend=np.full((1, N), np.nan)))
    cs = np.nancumsum(np.nan_to_num(dL, nan=0.0), axis=0)
    absum = np.array(cs)                                  # 复制
    absum[K:, :] = cs[K:, :] - cs[:-K, :]
    absum[:K, :] = np.nan
    net = np.full((T, N), np.nan)
    net[K:, :] = L[K:, :] - L[:-K, :]
    er = np.abs(net) / np.where(absum > 1e-9, absum, np.nan)
    return er

