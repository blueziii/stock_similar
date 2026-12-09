# -*- coding: utf-8 -*-
"""CatBoost 参赛模型。

两种任务：
    · `clf`：`CatBoostClassifier(loss_function="MultiClass")` 或 `Logloss`（二分类）
    · `reg`：`CatBoostRegressor(loss_function="Quantile", alpha=0.5)` —— 与生产的
      quantile 中位数口径对齐，方便和 XGBoost 直接比

超参见 `PARAMS`；**不要针对测试折调参**（协议见 `docs/dir-research-protocol.md`）。
"""
import numpy as np

PARAMS = dict(depth=6, learning_rate=0.12, iterations=300, l2_leaf_reg=3.0,
              random_seed=0, verbose=0, allow_writing_files=False,
              thread_count=-1)


def make_cat(seed=0, kind="clf", n_class=2, **kw):
    from catboost import CatBoostClassifier, CatBoostRegressor
    p = dict(PARAMS)
    p["random_seed"] = int(seed)
    p.update(kw)
    if kind == "reg":
        return CatBoostRegressor(loss_function="Quantile", alpha=0.5, **p)
    if int(n_class) <= 2:
        return CatBoostClassifier(loss_function="Logloss", **p)
    return CatBoostClassifier(loss_function="MultiClass", **p)


def make_cat_clf(n_class=2, seed=0, **kw):
    from catboost import CatBoostClassifier
    p = dict(PARAMS)
    p["random_seed"] = int(seed)
    p.update(kw)
    if "loss" not in kw and "loss_function" not in kw:
        p["loss_function"] = "Logloss" if int(n_class) <= 2 else "MultiClass"
    return CatBoostClassifier(**p)


class CatBoostWrap:
    """把 CatBoost 包成 `fit_predict(Xtr, ytr, Xte)` 接口（类别可能不连续时要补齐列）。"""

    name = "catboost"

    def __init__(self, kind="clf", seed=0, n_class=2):
        self.kind = kind
        self.seed = int(seed)
        self.n_class = int(n_class)

    def fit_predict(self, Xtr, ytr, Xte):
        keep = np.isfinite(Xtr).any(axis=1) & np.isfinite(ytr)
        Xtr, ytr = Xtr[keep], ytr[keep]
        if self.kind == "reg":
            m = make_cat(self.seed, "reg")
            m.fit(Xtr, ytr.astype(float), verbose=0)
            return m, np.asarray(m.predict(Xte), dtype=float).reshape(-1, 1)
        m = make_cat_clf(self.n_class, self.seed)
        m.fit(Xtr, ytr.astype(int), verbose=0)
        p = np.asarray(m.predict_proba(Xte), dtype=float)
        if p.shape[1] != self.n_class:                 # 训练集缺类时补齐
            full = np.zeros((len(Xte), self.n_class))
            classes = [int(c) for c in m.classes_]
            for ci, cls in enumerate(classes):
                if 0 <= cls < self.n_class:
                    full[:, cls] = p[:, ci]
            p = full
        return m, p
