# -*- coding: utf-8 -*-
"""趋势模型：Logistic 基准 + LightGBM 多分类，全市场面板训练。

为什么不逐股训练：全 A 股在不同交易日形成的面板里，市场/行业特征是共享的，
个股特征是截面可比的，一起训练才能学到"这种环境下这类股票会怎么走"。

类别不平衡：三类标签天然不平衡（震荡最多），统一用 balanced 权重，
验收看 Macro-F1 / Balanced Accuracy / MCC，不看总体准确率。
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

try:
    import lightgbm as lgb
    HAS_LGB = True
except Exception:                                    # pragma: no cover
    HAS_LGB = False


def make_model(kind="lgbm", seed=0, n_jobs=4):
    if kind == "logit":
        return Pipeline([
            ("imp", SimpleImputer(strategy="median")),   # LightGBM 自带缺失处理，logit 需要补
            ("sc", StandardScaler()),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", C=1.0)),
        ])
    if not HAS_LGB:
        raise RuntimeError("lightgbm 未安装")
    return lgb.LGBMClassifier(
        objective="multiclass", num_class=3,
        n_estimators=400, learning_rate=0.05, num_leaves=31,
        min_child_samples=300, subsample=0.8, subsample_freq=1,
        colsample_bytree=0.8, reg_lambda=1.0,
        class_weight="balanced", n_jobs=n_jobs, random_state=seed,
        verbose=-1,
    )


def fit_predict(kind, Xtr, ytr, Xte, seed=0, n_jobs=4):
    """训练 + 预测概率（shape = (n, 3)），列顺序 0=下跌 1=震荡 2=上涨。"""
    m = make_model(kind, seed=seed, n_jobs=n_jobs)
    keep = np.isfinite(Xtr).any(axis=1)
    m.fit(Xtr[keep], ytr[keep])
    p = m.predict_proba(Xte)
    # 缺失类别兜底（极端情况下训练集没有某一类）
    if p.shape[1] != 3:
        full = np.zeros((len(Xte), 3))
        for ci, cls in enumerate(m.classes_):
            full[:, int(cls)] = p[:, ci]
        p = full
    return m, p
