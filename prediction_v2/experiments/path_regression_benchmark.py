# -*- coding: utf-8 -*-
"""绝对收益**路径回归**对抗实验（用户复核 P1 最优先项）。

与 `model_benchmark.py`（方向分类，`L_q2` 相对强弱）**完全分开**：这里预测的是
**这只股票自己的**未来价格路径，直接对应紫线。

目标（多节点，一次预测整条路径）：

    Y[t, h] = ln( C_{t+h} / C_t )        h = 1 … H        （绝对累计对数收益）

对照方案（同一面板、同一时间折、同一训练样本、同一基准）：

| 模型 | 说明 |
|---|---|
| `zero` | **零漂移**：预测不涨不跌（必须打赢的底线） |
| `hist` | **历史均值**：训练段每个节点的平均累计收益（因果） |
| `xgb` | XGBoost 多输出回归 |
| `cat` | CatBoost `MultiRMSE` |
| `lgbm` | LightGBM 逐节点回归（每个节点一个模型） |
| `tcn` | **多任务 TCN**：一次输出 H 个节点（漏斗式共享时序编码器） |
| `xgb+tcn` | 样本外等权集成（权重只在标定段可选，默认等权） |

验收指标（都比"越小越好"或"越大越好"，分开报，不混成一个分数）：

    · 终点方向准确率（全部 / 仅 |实际涨跌| > 3% 的子集）
    · 终点 MAE（百分点）
    · 逐期 MAE（整条路径的平均节点误差，百分点）
    · 路径相关性（预测增量与真实增量的逐行相关，越大越贴近节奏）
    · 最大回撤误差（|预测最大回撤 − 实际最大回撤|，百分点）
    · 分周期方向准确率（短 / 中 / 长三段）

切分：按唯一交易日扩展窗口，训练只用 `didx + H ≤ 折起点`（H 期 purge），
第 1 段作标定，其后各段测试。所有模型共用同一 `_folds`（从 model_benchmark 复用）。

用法：
    python -m prediction_v2.experiments.path_regression_benchmark --period w --H 20 \
        --models zero,hist,xgb,cat,tcn --folds 3 --stride 4
"""
import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402
from trend.dir_research import rank_transform  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend", "path_bench")


# ---------------------------------------------------------------- 目标与指标
def _paired_boot(didx, diff, block_dates=2, n_boot=400, seed=11):
    """按**交易日块**对配对差值 (模型 − 零漂移) 做 bootstrap，给出 95%CI。

    为什么必须配对 + 按块：同一批测试行、同一个真实回撤，两个模型只差预测；
    而相邻预测日的未来窗口重叠，独立同分布假设不成立（块长按 H/stride 取）。
    返回 (mean, lo, hi)；lo>0 表示"模型比零漂移差"，hi<0 表示"模型更好"。
    """
    uniq = np.unique(didx)
    if len(uniq) < 5 or len(diff) == 0:
        return None, None, None
    pos = {int(u): np.flatnonzero(didx == u) for u in uniq}
    n = len(uniq)
    B = max(2, int(block_dates))
    blocks = [np.concatenate([pos[int(uniq[(st + k) % n])] for k in range(B)]) for st in range(n)]
    rng = np.random.default_rng(seed)
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, n, n)
        idx = np.concatenate([blocks[int(i)] for i in pick])
        means[b] = float(np.mean(diff[idx]))
    return (float(np.mean(diff)), float(np.percentile(means, 2.5)),
            float(np.percentile(means, 97.5)))


def build_targets(td, didx, jidx, H):
    """返回 (Y, valid)：Y[t,h] = ln(C_{t+h}/C_t)，h 从 1 开始；valid 标出窗口完整的行。"""
    d = td.d
    n = len(didx)
    Y = np.full((n, H), np.nan)
    for h in range(1, H + 1):
        ok = didx + h < d.T
        Y[ok, h - 1] = d.Lg[didx[ok] + h, jidx[ok]] - d.Lg[didx[ok], jidx[ok]]
    valid = np.isfinite(Y).all(axis=1)
    return Y, valid


def _mdd(path):
    """一行价格路径的最大回撤（负数，比例）。

    **必须把当前价格 1.0 作为初始峰值**：未来路径 [0.95, 0.90] 的真实回撤是 −10%
    （从现在的 1.00 跌到 0.90），若只拿 [0.95, 0.90] 算，0.95 会被当成历史最高点，
    算出 −5.26% —— 系统性低估。这个漏起点会让"回撤误差"整体偏小，
    进而把"模型学会了预测回撤"这种结论建立在错误口径上。
    """
    path = np.asarray(path, dtype=float)
    path = np.concatenate(([1.0], path))
    peak = np.maximum.accumulate(path)
    return float(np.min(path / peak - 1.0))


def path_metrics(P, Y, H, thr=0.03):
    """P, Y: (n, H) 同一批行。返回这套预测的验收指标（全部为百分点或相关系数）。"""
    n = len(P)
    if n == 0:
        return None
    end_p, end_y = P[:, H - 1], Y[:, H - 1]
    # 终点方向（用对数收益的符号；阈值子集剔除"几乎不动"的样本）
    sgn_ok = (np.sign(end_p) == np.sign(end_y))
    big = np.abs(end_y) >= thr
    # 价格路径（从 1 起算）用于回撤
    pp = np.exp(P)
    yy = np.exp(Y)
    mdd_err = np.array([abs(_mdd(pp[i]) - _mdd(yy[i])) for i in range(n)]) * 100
    # 路径相关性：逐行把预测增量与真实增量的相关
    dp = np.diff(np.concatenate([np.zeros((n, 1)), P], axis=1), axis=1)
    dy = np.diff(np.concatenate([np.zeros((n, 1)), Y], axis=1), axis=1)
    cors = []
    for i in range(n):
        a, b = dp[i], dy[i]
        sa, sb = a.std(), b.std()
        if sa <= 1e-12 or sb <= 1e-12:
            continue
        cors.append(float(np.mean((a - a.mean()) * (b - b.mean())) / (sa * sb)))
    # 分周期方向
    seg = max(1, H // 3)
    def seg_acc(lo, hi):
        p2, y2 = P[:, lo:hi], Y[:, lo:hi]
        return float(np.mean(np.sign(p2) == np.sign(y2))) * 100
    flat = bool(np.allclose(P, 0.0))
    # 方向基线必须是**最优恒定分类器**：对 sign(实际终点) 的三类计数取最大者。
    # 只用"上涨占比"会低估基线（下跌样本多时，恒猜下跌更强），把模型优势说大。
    sg = np.sign(end_y)
    c_up, c_dn = float(np.mean(sg > 0)), float(np.mean(sg < 0))
    c_fl = float(np.mean(sg == 0))
    major = max(c_up, c_dn, c_fl)
    return dict(
        n=int(n),
        up_rate=round(c_up * 100, 1),
        down_rate=round(c_dn * 100, 1),
        major_rate=round(major * 100, 1),                    # 最优恒定分类器准确率
        dir_edge=(None if flat else round((float(np.mean(sgn_ok)) - major) * 100, 1)),
        dir_end=(None if flat else round(float(np.mean(sgn_ok)) * 100, 1)),
        _mdd_row=mdd_err,                                    # 逐行回撤误差（配对 bootstrap 用）
        dir_end_big=(None if flat else
                     (round(float(np.mean(sgn_ok[big])) * 100, 1) if big.sum() > 30 else None)),
        n_big=int(big.sum()),
        end_mae=round(float(np.mean(np.abs(end_p - end_y))) * 100, 2),
        path_mae=round(float(np.mean(np.abs(P - Y))) * 100, 2),
        path_corr=(round(float(np.mean(cors)), 4) if cors else None),
        mdd_err=round(float(np.mean(mdd_err)), 2),
        dir_short=round(seg_acc(0, seg), 1),
        dir_mid=round(seg_acc(seg, max(seg + 1, 2 * seg)), 1),
        dir_long=round(seg_acc(H - 1, H), 1),
    )


# ---------------------------------------------------------------- 模型
def fit_predict_multi(name, Xtr, Ytr, Xte, H, seed=0):
    """返回 (n_te, H) 的预测。Ytr 里允许 NaN（该节点缺失），按节点掩码训练。"""
    name = name.lower()
    if name == "zero":
        return np.zeros((len(Xte), H))
    if name == "hist":                       # 历史均值：训练段每个节点的均值（因果）
        mu = np.nanmean(Ytr, axis=0)
        mu = np.where(np.isfinite(mu), mu, 0.0)
        return np.tile(mu, (len(Xte), 1))
    if name == "lgbm":
        import lightgbm as lgb
        P = np.zeros((len(Xte), H))
        for h in range(H):
            ok = np.isfinite(Ytr[:, h]) & np.isfinite(Xtr).any(axis=1)
            if ok.sum() < 2000:
                continue
            m = lgb.LGBMRegressor(objective="huber", n_estimators=80, learning_rate=0.15,
                                  max_depth=5, num_leaves=31, verbose=-1,
                                  random_state=int(seed), n_jobs=-1)
            m.fit(Xtr[ok], Ytr[ok, h])
            P[:, h] = m.predict(Xte)
        return P
    if name == "xgb":
        from xgboost import XGBRegressor
        ok = np.isfinite(Ytr).all(axis=1) & np.isfinite(Xtr).any(axis=1)
        m = XGBRegressor(max_depth=5, learning_rate=0.15, n_estimators=80, max_bin=64,
                         tree_method="hist", n_jobs=-1, random_state=int(seed),
                         verbosity=0, multi_strategy="one_output_per_tree")
        m.fit(Xtr[ok], Ytr[ok])
        return np.asarray(m.predict(Xte), dtype=float).reshape(len(Xte), H)
    if name == "cat":
        from catboost import CatBoostRegressor
        ok = np.isfinite(Ytr).all(axis=1) & np.isfinite(Xtr).any(axis=1)
        m = CatBoostRegressor(loss_function="MultiRMSE", depth=6, learning_rate=0.12,
                              iterations=300, l2_leaf_reg=3.0, random_seed=int(seed),
                              verbose=0, allow_writing_files=False, thread_count=-1)
        m.fit(Xtr[ok], Ytr[ok])
        pred = np.asarray(m.predict(Xte), dtype=float)
        return pred.reshape(len(Xte), H) if pred.ndim > 1 else pred.reshape(-1, 1)
    raise ValueError(f"未知模型 {name}")


# ---------------------------------------------------------------- 主流程
def run(period="w", H=20, models=("zero", "hist", "xgb", "cat", "tcn"),
        folds=3, stride=4, seed=0, save=True):
    t0 = time.time()
    td = TrendData(period)
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    X, didx, jidx = P["X"], P["didx"], P["jidx"]
    Xr = rank_transform(X, didx)
    Y, valid = build_targets(td, didx, jidx, H)
    print(f"[路径回归] {period} H={H} 面板 {len(didx):,} 行（窗口完整 {int(valid.sum()):,}）"
          f" 折={folds} stride={stride}", flush=True)

    rows = []
    # 长档位（如 H=60）必须把折的起点推后：面板最早一行 didx≈80（特征要吃 80 期历史），
    # 若按 min_hist=80 切，第一折训练集 = didx <= cal_start-H 会是 0 行，整档被静默跳过。
    min_hist = max(80, int(2 * H))
    for fd in _folds(td, H, folds=folds, stride=stride, min_hist=min_hist):
        tr = (didx + H <= fd["cal_start"]) & valid
        cal = (didx >= fd["cal_start"]) & (didx < fd["start"]) & valid
        te = (didx >= fd["start"]) & (didx < fd["end"]) & valid
        if tr.sum() < 12000 or te.sum() < 2000:
            print(f"  折{fd['idx']} 样本不足（tr={int(tr.sum())}, te={int(te.sum())}），跳过")
            continue
        idx_tr, idx_te = np.flatnonzero(tr), np.flatnonzero(te)
        preds = {}
        for name in models:
            t1 = time.time()
            try:
                if name == "tcn":
                    from prediction_v2.models.tcn_model import TCNRegWrap
                    w = TCNRegWrap(seed=seed, H=H, L=12, epochs=14)
                    w.set_index(didx, jidx)
                    preds[name] = w.fit_rows(Xr, Y, idx_tr, pred_idx=idx_te)
                else:
                    preds[name] = fit_predict_multi(name, Xr[tr], Y[tr], Xr[te], H, seed)
            except Exception as e:
                print(f"  折{fd['idx']} {name} 失败：{e!r}")
                continue
            print(f"  折{fd['idx']} {name:<5} {time.time()-t1:5.1f}s", flush=True)
        if "xgb" in preds and "tcn" in preds:
            preds["xgb+tcn"] = 0.5 * preds["xgb"] + 0.5 * preds["tcn"]
        Yte = Y[te]
        didx_te = didx[te]
        mdd_rows = {}
        for name, pr in preds.items():
            mt = path_metrics(np.asarray(pr, dtype=float), Yte, H)
            if mt is None:
                continue
            mdd_rows[name] = mt.pop("_mdd_row", None)
            rows.append(dict(model=name, fold=fd["idx"], **mt))
            de = "  —  " if mt["dir_end"] is None else f"{mt['dir_end']:5.1f}%"
            print(f"  折{fd['idx']} {name:<8} 终点方向 {de}  终点MAE {mt['end_mae']:>6.2f}pp"
                  f"  逐期MAE {mt['path_mae']:>6.2f}pp  路径相关 {mt['path_corr']}  回撤误差 {mt['mdd_err']:>5.2f}pp",
                  flush=True)
        # 配对块 bootstrap：模型 vs 零漂移 的回撤误差差（与终点 MAE 差）
        if "zero" in mdd_rows and mdd_rows["zero"] is not None:
            for name, mrow in mdd_rows.items():
                if name == "zero" or mrow is None:
                    continue
                d = mrow - mdd_rows["zero"]            # 负 = 模型回撤误差更小（更好）
                mn, lo, hi = _paired_boot(didx_te, d, block_dates=max(2, int(np.ceil(H / stride)) + 1))
                for r in rows:
                    if r["model"] == name and r["fold"] == fd["idx"]:
                        r["mdd_diff"] = round(mn, 2)
                        r["mdd_lo"] = round(lo, 2)
                        r["mdd_hi"] = round(hi, 2)
                        break
                sig = "显著更好" if hi < 0 else ("显著更差" if lo > 0 else "不显著")
                print(f"        {name:<8} 回撤误差配对差 {mn:+.2f}pp  CI [{lo:+.2f},{hi:+.2f}] → {sig}",
                      flush=True)

    if not rows:
        print("没有可用结果")
        return None

    print(f"\n{'='*20} 汇总（{period} H={H}，{folds} 折） {'='*20}")
    print(f"  {'模型':<9}{'终点方向':>9}{'多数类基线':>10}{'方向净增':>9}{'终点MAE':>9}{'逐期MAE':>9}"
          f"{'回撤误差':>9}{'回撤配对CI':>18}")
    summ = {}
    for name in models + (("xgb+tcn",) if ("xgb" in models and "tcn" in models) else ()):
        rs = [r for r in rows if r["model"] == name]
        if not rs:
            continue
        # 必须用 .get：`mdd_diff` 之类只存在于部分模型的行上（零漂移没有配对差），
        # 用 r[k] 会 KeyError 把整个汇总打挂。
        def g(k):
            vals = [r.get(k) for r in rs if r.get(k) is not None]
            return round(float(np.mean(vals)), 2) if vals else None
        s = dict(n_folds=len(rs), dir_end=g("dir_end"), dir_end_big=g("dir_end_big"),
                 end_mae=g("end_mae"), path_mae=g("path_mae"), path_corr=g("path_corr"),
                 up_rate=g("up_rate"), major_rate=g("major_rate"), dir_edge=g("dir_edge"),
                 mdd_err=g("mdd_err"), mdd_diff=g("mdd_diff"),
                 mdd_lo=round(float(np.mean([r["mdd_lo"] for r in rs if r.get("mdd_lo") is not None])), 2)
                 if any(r.get("mdd_lo") is not None for r in rs) else None,
                 mdd_hi=round(float(np.mean([r["mdd_hi"] for r in rs if r.get("mdd_hi") is not None])), 2)
                 if any(r.get("mdd_hi") is not None for r in rs) else None,
                 dir_short=g("dir_short"), dir_mid=g("dir_mid"),
                 dir_long=g("dir_long"), folds=rs)
        summ[name] = s
        de = "—" if s["dir_end"] is None else f"{s['dir_end']:.1f}%"
        ed = "—" if s["dir_edge"] is None else f"{s['dir_edge']:+.1f}pp"
        ci = ("—" if s["mdd_diff"] is None else
              f"{s['mdd_diff']:+.2f}[{s['mdd_lo']:+.2f},{s['mdd_hi']:+.2f}]")
        print(f"  {name:<9}{de:>9}{s['major_rate']:>9.1f}%{ed:>9}{s['end_mae']:>9.2f}"
              f"{s['path_mae']:>9.2f}{s['mdd_err']:>9.2f}{ci:>18}")
    z = summ.get("zero")
    if z:
        print("\n  === 相对零漂移基准 ===")
        for name, s in summ.items():
            if name == "zero":
                continue
            dd = ("—" if s["dir_end"] is None else
                  f"{s['dir_end']-s['up_rate']:+.1f}pp")
            print(f"  {name:<9} 终点MAE {s['end_mae']-z['end_mae']:+.2f}pp"
                  f"  逐期MAE {s['path_mae']-z['path_mae']:+.2f}pp"
                  f"  回撤误差 {s['mdd_err']-z['mdd_err']:+.2f}pp"
                  f"  方向(相对基线) {dd}"
                  f"  → {'优于' if s['end_mae'] < z['end_mae'] else '不优于'}零漂移")
    res = dict(period=period, H=H, stride=stride, folds=folds, seed=seed,
               summary=summ, rows=rows, produced_at=time.strftime("%Y-%m-%d %H:%M"))
    if save:
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, f"path_bench_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"\n已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=20)
    ap.add_argument("--models", default="zero,hist,xgb,cat,tcn")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--stride", type=int, default=4)
    a = ap.parse_args()
    run(a.period, a.H, tuple(x.strip() for x in a.models.split(",")), a.folds, a.stride)
