# -*- coding: utf-8 -*-
"""统一的模型接口：所有参赛模型都实现 `fit_predict`，保证对照实验只差"模型"这一项。

约定（与 `trend/validate.fit_predict` 一致，不另立一套）：
  · `fit_predict(model, Xtr, ytr, Xte)` → `(model, p)`
  · 分类任务 `p` 是概率矩阵 (n, k)，列顺序 = 类别 0..k-1；
  · 回归任务 `p` 是 (n, 1)；
  · 缺失特征不做填充（树模型自己处理 NaN；神经网络由各模型内部决定怎么做）。

为什么要这个文件：以前"换模型"是直接改 `_train_nodes` 里的分支，导致
"改了 path_model 的训练函数"≠"生产紫线换模型"（`path_predict` 走的是因果折模型）。
这里把模型抽成可替换对象，实验目录只引用它，生产链路一行都不用动。
"""
import numpy as np


class BaseModel:
    name = "base"
    kind = "clf"          # clf | reg

    def fit_predict(self, Xtr, ytr, Xte, seed=0):
        raise NotImplementedError


def _finite_rows(X, y):
    keep = np.isfinite(X).any(axis=1) & np.isfinite(y)
    return keep


class SkModel(BaseModel):
    """sklearn 风格包装（xgboost / lightgbm / catboost 都吃这一套）。"""

    def __init__(self, maker, name, kind="clf"):
        self.maker = maker
        self.name = name
        self.kind = kind

    def fit_predict(self, Xtr, ytr, Xte, seed=0):
        m = self.maker(seed)
        keep = _finite_rows(Xtr, ytr)
        m.fit(Xtr[keep], ytr[keep])
        if self.kind == "reg":
            return m, np.asarray(m.predict(Xte), dtype=float).reshape(-1, 1)
        p = m.predict_proba(Xte)
        k = int(np.max(ytr[keep])) + 1
        if p.shape[1] != k:                 # 兜底：补齐缺失类别
            full = np.zeros((len(Xte), k))
            for ci, cls in enumerate(np.asarray(m.classes_).astype(int)):
                full[:, cls] = p[:, ci]
            p = full
        return m, p
