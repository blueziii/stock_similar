# -*- coding: utf-8 -*-
"""Trend Path 模型：直接预测未来多个节点的累计收益，用来画预测路径（紫色线）。

为什么不复用三分类模型：分类器只给"涨/震荡/跌"的概率，没有中间节点，
用它拼路径等于伪造中间价格。所以单独训一个**多节点回归**：

    R_k = ln(P_{t+k} / P_t),  k ∈ 节点集合（周线 13 期 → 1/2/4/8/13，日线 60 期 → 5/10/20/40/60）

每个节点一个 LightGBM 分位数回归（objective=quantile, α=0.5，即中位路径）。
节点之间画图时线性连接，**这只是可视化连线，不是独立预测**。

铁律不变：特征只用 <= as_of；训练样本的标签必须已经成熟（含 Purge）；不看未来波动率。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

NODES = {13: (1, 2, 4, 8, 13), 26: (2, 4, 8, 13, 26), 60: (5, 10, 20, 40, 60),
         52: (4, 13, 26, 52), 12: (1, 3, 6, 12), 6: (1, 2, 4, 6)}


def nodes_for(H):
    return NODES.get(int(H)) or (1, max(1, H // 4), max(1, H // 2), int(H))


def make_regressor(seed=0, n_jobs=4):
    import lightgbm as lgb
    return lgb.LGBMRegressor(
        objective="quantile", alpha=0.5,
        n_estimators=300, learning_rate=0.05, num_leaves=31,
        min_child_samples=300, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0,
        n_jobs=n_jobs, random_state=seed, verbose=-1,
    )


def train_path_models(X, Y, H, seed=0, n_jobs=4, verbose=False):
    """在每个节点上训一个中位回归。

    X : (n, F) 特征；Y : {节点: (n,) 累计 log 收益}（调用方已按训练掩码切好）。
    """
    models = {}
    for k in nodes_for(H):
        y = Y.get(int(k))
        if y is None:
            continue
        ok = np.isfinite(y)
        if ok.sum() < 2000:
            continue
        m = make_regressor(seed=seed, n_jobs=n_jobs)
        m.fit(X[ok], y[ok])
        models[int(k)] = m
        if verbose:
            print(f"    节点 {k}: 训练 {int(ok.sum())} 行", flush=True)
    return models


def predict_path(models, x_row):
    """返回 {节点: 累计 log 收益}。"""
    out = {}
    x = np.asarray(x_row, dtype=np.float32).reshape(1, -1)
    for k, m in models.items():
        out[int(k)] = float(m.predict(x)[0])
    return out
