# -*- coding: utf-8 -*-
"""训练后端：优先用 GPU（XGBoost CUDA），否则回退 LightGBM CPU。

为什么要换：树模型在我们这个规模（30~50 万行 × 42 特征）上，LightGBM 的 pip wheel
**不带 GPU 支持**（实测 `device_type='gpu'` 报 "GPU Tree Learner was not enabled"），
而 XGBoost 的 pip wheel 自带 CUDA。所以 GPU 加速走 XGBoost。

实测（340k × 42，300 棵树）：LightGBM CPU 分位回归 2.5s，XGBoost GPU hist 1.7s（约 1.4×）。
规模越大差距越明显（500k 行以上约 1.5~2×）。

开关：环境变量 TREND_GPU=0 强制走 CPU；默认自动检测。
"""
import os

import numpy as np

_FORCE = os.environ.get("TREND_GPU", "auto").lower()


def _cuda_ok():
    try:
        import xgboost as xgb
        if not xgb.build_info().get("CUDA_VERSION"):
            return False
        # 真跑一次极小的模型，确认驱动/CUDA 可用
        X = np.random.rand(200, 4).astype(np.float32)
        y = np.random.rand(200)
        xgb.XGBRegressor(n_estimators=2, tree_method="hist", device="cuda",
                         verbosity=0).fit(X, y)
        return True
    except Exception:
        return False


_status = {}


def gpu_available():
    if "ok" not in _status:
        if _FORCE in ("0", "false", "no", "off"):
            _status["ok"] = False
            _status["why"] = "环境变量 TREND_GPU=0"
        else:
            _status["ok"] = _cuda_ok()
            _status["why"] = "XGBoost CUDA 可用" if _status["ok"] else "无 CUDA 构建或驱动不可用"
    return _status["ok"]


def info():
    return dict(gpu=bool(gpu_available()), reason=_status.get("why"))


def regressor(quantile=True, alpha=0.5, n_estimators=140, learning_rate=0.11,
              n_jobs=4, seed=0, max_bin=128, early_stopping=None, **kw):
    """中位/分位回归器：优先 GPU，失败回退 LightGBM。

    速度取舍（实测）：300 棵/lr0.05 → 140 棵/lr0.11 + max_bin 128，
    单节点 2.7s → 1.1s，测试段 MAE 20.58→20.59、截面 IC 0.103→0.101（基本等价）。
    """
    if gpu_available():
        import xgboost as xgb
        params = dict(
            tree_method="hist", device="cuda", n_estimators=n_estimators,
            learning_rate=learning_rate, max_depth=7, min_child_weight=40,
            subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0, max_bin=max_bin,
            random_state=seed, verbosity=0, n_jobs=n_jobs,
        )
        if early_stopping:
            params.update(early_stopping_rounds=int(early_stopping), eval_metric="mae")
        if quantile:
            params.update(objective="reg:quantileerror", quantile_alpha=alpha)
        return xgb.XGBRegressor(**params)
    import lightgbm as lgb
    params = dict(objective="quantile" if quantile else "regression",
                  alpha=alpha, n_estimators=n_estimators, learning_rate=learning_rate,
                  num_leaves=31, min_child_samples=300, subsample=0.8, subsample_freq=1,
                  colsample_bytree=0.8, reg_lambda=1.0, max_bin=int(max_bin), n_jobs=n_jobs,
                  random_state=seed, verbose=-1)
    if not quantile:
        params.pop("alpha")
    return lgb.LGBMRegressor(**params)


class BalancedClassifier:
    """在 `fit` 里按类别频率补 `sample_weight`，让"平衡"这件事对两个后端都成立。

    背景：`model.py` 的文档承诺"三类标签天然不平衡，统一用 balanced 权重"，
    但 XGBoost 的 sklearn 封装**没有** `class_weight`，原先只有 LightGBM 分支有；
    本机 `gpu_available()` 为 True，于是线上跑的一直是不平衡版本，
    `state_proba` 天然偏「震荡」，而页面把它当"模型倾向"的百分比展示。
    权重公式与 LightGBM 的 `class_weight="balanced"` 一致：n / (k · n_c)。
    """

    def __init__(self, model, balanced=True):
        self.model = model
        self.balanced = bool(balanced)

    def fit(self, X, y, sample_weight=None, **kw):
        if self.balanced and sample_weight is None:
            yy = np.asarray(y).astype(int)
            k = int(yy.max()) + 1 if yy.size else 1
            cnt = np.bincount(yy, minlength=k).astype(float)
            w = cnt.sum() / (k * np.maximum(cnt, 1.0))
            sample_weight = w[yy]
        self.model.fit(X, y, sample_weight=sample_weight, **kw)
        return self

    def predict_proba(self, X):
        return self.model.predict_proba(X)

    def predict(self, X):
        return self.model.predict(X)

    @property
    def classes_(self):
        return getattr(self.model, "classes_", None)

    @property
    def n_features_in_(self):
        return getattr(self.model, "n_features_in_", None)


def classifier(n_estimators=250, learning_rate=0.08, n_jobs=4, seed=0,
               balanced=True, max_bin=128, **kw):
    """三分类器：优先 GPU（XGBoost softprob），失败回退 LightGBM。

    两者都被 `BalancedClassifier` 包一层，保证"平衡"这件事不会因为换了后端而悄悄失效。
    """
    if gpu_available():
        import xgboost as xgb
        return BalancedClassifier(xgb.XGBClassifier(
            objective="multi:softprob", num_class=3, tree_method="hist", device="cuda",
            n_estimators=n_estimators, learning_rate=learning_rate, max_depth=7,
            min_child_weight=40, subsample=0.8, colsample_bytree=0.8, reg_lambda=1.0,
            max_bin=int(max_bin), random_state=seed, verbosity=0, n_jobs=n_jobs,
        ), balanced=balanced)
    import lightgbm as lgb
    return BalancedClassifier(lgb.LGBMClassifier(
        objective="multiclass", num_class=3, n_estimators=n_estimators,
        learning_rate=learning_rate, num_leaves=31, min_child_samples=300,
        subsample=0.8, subsample_freq=1, colsample_bytree=0.8, reg_lambda=1.0,
        max_bin=int(max_bin),
        n_jobs=n_jobs, random_state=seed, verbose=-1,
    ), balanced=balanced)


def predict_proba(model, X):
    p = model.predict_proba(X)
    return np.asarray(p)
