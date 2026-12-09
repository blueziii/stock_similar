# -*- coding: utf-8 -*-
"""XGBoost 基准模型（与生产 `trend/path_sim.py:_train_nodes` 的口径对齐）。

生产里逐期模型用的是 **quantile(α=0.5)** 回归；方向任务上我们换成分类，
但其余超参保持一致，这样"换模型"这一个变量才干净：

    max_depth=5, learning_rate=0.15, n_estimators=80, max_bin=64

实验里两种任务都要跑：
    · `clf`：方向分类（3 类或 2 类），输出概率
    · `reg`：逐期累计收益回归（quantile 中位数），输出 (n,1)
"""
import numpy as np


def make_xgb(seed=0, kind="clf", **kw):
    from xgboost import XGBClassifier, XGBRegressor
    base = dict(max_depth=5, learning_rate=0.15, n_estimators=80, max_bin=64,
                n_jobs=-1, random_state=int(seed), tree_method="hist",
                verbosity=0)
    base.update(kw)
    if kind == "reg":
        return XGBRegressor(objective="reg:quantileerror", quantile_alpha=0.5, **base)
    # **不要手动指定 objective / num_class**：二分类要 binary:logistic、多分类要 multi:softprob，
    # 指定 multi:softprob 而 num_class 又猜错时会直接报
    # "value 0 for Parameter num_class should be greater equal to 1"。
    # 让 XGBClassifier 按 y 的类别自动选（撞过这个坑）。
    return XGBClassifier(**base)


def make_lgbm(seed=0, kind="clf", **kw):
    """对照：与生产回退分支同参（LightGBM）。"""
    import lightgbm as lgb
    base = dict(max_depth=5, learning_rate=0.15, n_estimators=80, num_leaves=31,
                n_jobs=-1, random_state=int(seed), verbose=-1)
    base.update(kw)
    if kind == "reg":
        return lgb.LGBMRegressor(objective="quantile", alpha=0.5, **base)
    return lgb.LGBMClassifier(**base)
