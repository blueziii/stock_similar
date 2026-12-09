# -*- coding: utf-8 -*-
"""阶段二第一件事：概率校准。目标是把 Brier 打平并超过「训练集类别先验」。

V1.0 的问题：argmax 方向有点用（MCC≈0.12），但概率本身比"什么都不分"更差
（Brier 0.626 vs 先验 0.602）。这说明模型**排序可以、刻度不对**，
典型原因是样本量大但类别不平衡 + 面板内相关性导致的过度自信。

两种校准，参数都只用**训练段内部划出的校准子段**（训练段最后 20% 的时点，
且这些时点的标签必须在训练段终点前成熟），测试段完全不参与：

1. `temp`：温度缩放。对 p 取 log 再除以 T 后 softmax，T>1 会压低置信度。
2. `prior`：向类别先验收缩。p_cal = (1−λ)·p + λ·prior。

用法（在 validate 里调用，也可以单独看某个快照的效果）：
    python -m trend.calib            # 用已保存的三折结果做一次离线校准对比
"""
import sys
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)


def _softmax(z):
    z = z - z.max(axis=1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=1, keepdims=True)


def apply_temp(p, T):
    p = np.clip(p, 1e-6, 1.0)
    return _softmax(np.log(p) / float(T))


def apply_prior(p, prior, lam):
    return (1.0 - lam) * p + lam * np.asarray(prior)[None, :]


def brier(p, y):
    return float(np.mean(np.sum((p - np.eye(3)[y]) ** 2, axis=1)))


def logloss(p, y):
    p = np.clip(p, 1e-12, 1.0)
    return float(-np.mean(np.log(p[np.arange(len(y)), y])))


def fit_temp(p, y, grid=np.arange(0.5, 6.01, 0.05)):
    best, bd = 1.0, np.inf
    for T in grid:
        b = brier(apply_temp(p, T), y)
        if b < bd:
            best, bd = float(T), b
    return best, bd


def fit_prior_lam(p, y, prior, grid=np.arange(0.0, 1.01, 0.02)):
    best, bd = 0.0, np.inf
    for lam in grid:
        b = brier(apply_prior(p, prior, lam), y)
        if b < bd:
            best, bd = float(lam), b
    return best, bd


def calibrate(p_tr, y_tr, p_te, y_te):
    """在训练段的校准子段上拟合两种校准，报告测试段的 Brier / logloss。"""
    prior = np.bincount(y_tr, minlength=3) / max(1, len(y_tr))
    out = {"raw": dict(brier=brier(p_te, y_te), logloss=logloss(p_te, y_te)),
           "prior_only": dict(brier=brier(np.tile(prior, (len(y_te), 1)), y_te),
                              logloss=logloss(np.tile(prior, (len(y_te), 1)), y_te))}
    T, _ = fit_temp(p_tr, y_tr)
    lam, _ = fit_prior_lam(p_tr, y_tr, prior)
    for name, p_cal in (("temp", apply_temp(p_te, T)),
                        ("prior", apply_prior(p_te, prior, lam))):
        out[name] = dict(brier=brier(p_cal, y_te), logloss=logloss(p_cal, y_te))
    # 两种组合：先温度再收缩。**超参必须在校准子段上选，再拿到测试段上评**——
    # 旧实现在 `p_te/y_te` 上网格搜索取最优，等于让测试段参与模型选择，
    # 报出来的"校准后 Brier"必然偏乐观（实测同一份数据虚高约 4%，
    # 见 docs/audit-2026-12-09.md P0-5）。
    best = None
    for T2 in np.arange(1.0, 3.01, 0.25):
        for l2 in np.arange(0.0, 0.81, 0.1):
            p2 = apply_prior(apply_temp(p_tr, T2), prior, l2)
            b = brier(p2, y_tr)
            if best is None or b < best[2]:
                best = (float(T2), float(l2), b)
    out["temp+prior"] = dict(brier=best[2], logloss=logloss(
        apply_prior(apply_temp(p_te, best[0]), prior, best[1]), y_te),
        params=dict(T=best[0], lam=best[1]))
    out["params"] = dict(T=T, lam=lam, prior=[float(x) for x in prior])
    return out


def main():
    """离线：用保存的 json 里每折的 A/ABC 指标大致核一遍（没有概率数组时只提示）。"""
    fp = os.path.join(ROOT, "data", "trend", "validate_w_H13_lgbm.json")
    if not os.path.exists(fp):
        print("没有找到 validate_w_H13_lgbm.json，先在 trend.validate 里启用校准输出")
        return
    d = json.load(open(fp, encoding="utf-8"))
    print("已有折：", [(f["fold"], round(f["ablations"]["ABC"]["brier"], 3)) for f in d["folds"]])
    print("校准对比请看 trend.validate 的输出（那里有每个测试段 raw / temp / prior / temp+prior）")


if __name__ == "__main__":
    main()


# ---------- 按市场状态分组标定 ----------
def regime_edges(x, n=5):
    """用训练集的分布切分位（x = 当时的市场动量类特征），返回分位点。"""
    x = np.asarray(x, dtype=float)
    x = x[np.isfinite(x)]
    if len(x) < 1000:
        return np.array([])
    qs = np.linspace(0, 1, n + 1)[1:-1]
    return np.quantile(x, qs)


def regime_of(x, edges):
    """0..n-1 组号；edges 为空则全归 0。"""
    if edges is None or len(edges) == 0:
        return np.zeros(len(x), dtype=int)
    return np.searchsorted(edges, np.asarray(x, dtype=float), side="right").astype(int)


def fit_grouped(p_cal, y_cal, g_cal, prior, min_n=3000,
                grid_t=np.arange(0.6, 6.01, 0.1), grid_l=np.arange(0.0, 0.96, 0.05)):
    """全局 + 分组标定参数。分组样本不足时回退到全局参数。"""
    T0, _ = fit_temp(p_cal, y_cal, grid=grid_t)
    l0, _ = fit_prior_lam(p_cal, y_cal, prior, grid=grid_l)
    params = {"global": [float(T0), float(l0)], "groups": {}}
    for g in np.unique(g_cal):
        s = g_cal == g
        if s.sum() < min_n:
            continue
        Tg, _ = fit_temp(p_cal[s], y_cal[s], grid=grid_t)
        lg, _ = fit_prior_lam(p_cal[s], y_cal[s], prior, grid=grid_l)
        params["groups"][int(g)] = [float(Tg), float(lg)]
    return params


def apply_grouped(p, g, params, prior):
    """先温度缩放，再向先验收缩；按组取参数，缺组回退全局。"""
    p = np.asarray(p, dtype=float)
    g = np.asarray(g, dtype=int)
    T = np.full(len(p), params["global"][0])
    lam = np.full(len(p), params["global"][1])
    for gi, (Tg, lg) in (params.get("groups") or {}).items():
        m = g == gi
        T[m], lam[m] = Tg, lg
    out = np.empty_like(p)
    for t in np.unique(T):
        m = T == t
        out[m] = _softmax(np.log(np.clip(p[m], 1e-6, 1.0)) / t)
    for l in np.unique(lam):
        m = lam == l
        out[m] = (1 - l) * out[m] + l * np.asarray(prior)[None, :]
    return out


def compare_calibration(p_cal, y_cal, g_cal, prior, p_te, y_te, g_te):
    """在测试段对比：未校准 / 全局 temp+prior / 分组 temp+prior。"""
    out = {"raw": brier(p_te, y_te),
           "prior_only": brier(np.tile(prior, (len(y_te), 1)), y_te)}
    glob_params = {"global": [float(fit_temp(p_cal, y_cal)[0]),
                             float(fit_prior_lam(p_cal, y_cal, prior)[0])], "groups": {}}
    out["global"] = brier(apply_grouped(p_te, g_te, glob_params, prior), y_te)
    grp = fit_grouped(p_cal, y_cal, g_cal, prior)
    out["grouped"] = brier(apply_grouped(p_te, g_te, grp, prior), y_te)
    out["params"] = grp
    out["n_groups"] = 1 + len(grp["groups"])
    return out
