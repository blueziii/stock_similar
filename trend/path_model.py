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


def dense_nodes(H):
    """细节点：让曲线不再只有 4 段。控制在约 12~14 个点（每点都是一个真模型）。

    注意（实测，见 docs/experiments.md）：把周线 26 期拆成 26 个逐期模型，测试段 MAE 18.94，
    反而比"5 个粗节点 + 线性连接"的 18.67 更差——相邻期目标高度相关，多训只是加噪。
    所以这里取中间密度：13 期逐期、26 期每 2 期、60 期每 5 期，视觉上够细、模型数不失控。
    """
    H = int(H)
    if H <= 13:
        return tuple(range(1, H + 1))
    if H <= 26:
        return tuple(sorted(set(list(range(2, H + 1, 2)) + [H])))
    step = 5 if H <= 60 else 10
    return tuple(sorted(set(list(range(5, H + 1, step)) + [H])))


def make_regressor(seed=0, n_jobs=4, alpha=0.5, **kw):
    """中位/分位回归：GPU(XGBoost CUDA) 优先，回退 LightGBM CPU。"""
    from trend.backend import regressor
    return regressor(quantile=True, alpha=alpha, n_jobs=n_jobs, seed=seed, **kw)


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
