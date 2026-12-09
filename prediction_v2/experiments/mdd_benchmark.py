# -*- coding: utf-8 -*-
"""未来最大回撤（MDD）**直接预测**实验（用户复核 P1）。

标签（明确包含当前收盘价 C_t）：

    MDD_{t,H} = min_{1<=v<=H} ( C_{t+v} / max(C_t, C_{t+1}, …, C_{t+v}) − 1 )      （≤ 0）

建模时用**幅度** `dd = −MDD`（≥ 0），MAE 对称、解释直观。

为什么单独建这个模型，而不是从价格路径反推回撤：
路径回归（V3.18/19）的唯一亮点是"回撤幅度误差显著下降"，但那可能是"任何非零预测都改善"
的假象。要判断它有没有产品价值，必须和**用历史波动率估回撤**这个朴素对手正面比。

对照方案（同一面板 / 同一折 / 同一训练样本）：

| 名字 | 说明 |
|---|---|
| `zero` | 零漂移风险：预测"不会额外回撤"（dd=0） |
| `hist` | 训练段平均回撤幅度（常数，因果） |
| **`vol`** | **历史波动率基线**：`dd ≈ k · σ_EWMA · √H`，`k` 只用训练段最小二乘拟（无截距） |
| `xgb` | XGBoost 回归 dd |
| `cat` | CatBoost 回归 dd |
| `q50/q80/q90` | XGBoost **分位数**回归（α=0.5/0.8/0.9），用于给下行风险区间 |

验收：
  · `mdd_mae`（幅度，百分点）；`corr`（预测与实际的秩相关）
  · 分位数模型的**区间覆盖率**（P80/P90 的实际覆盖率应接近名义值）
  · 与 `vol` / `zero` 的**配对块 bootstrap**（按交易日分块，块长 `ceil(H/stride)+1`）
  · 牛/熊/震荡 × 高/低波动分组

用法：
    python -m prediction_v2.experiments.mdd_benchmark --period w --H 20 --folds 3 --stride 4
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
from prediction_v2.experiments.path_regression_benchmark import _paired_boot  # noqa: E402
from prediction_v2.experiments.model_benchmark import _regime  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend", "mdd_bench")
LAM = 0.94          # EWMA 衰减，与项目其他模块一致


# ---------------------------------------------------------------- 标签与基线
def build_label(td, didx, jidx, H):
    """返回 (dd, valid)：dd = −MDD ∈ [0, +∞)，DD 含当前收盘价 C_t 作为初始峰值。"""
    d = td.d
    n = len(didx)
    dd = np.full(n, np.nan)
    ok_rows = didx + H < d.T
    for i in np.flatnonzero(ok_rows):
        t, j = int(didx[i]), int(jidx[i])
        seg = d.Lg[t:t + H + 1, j]                      # 含 t（=当前价）与未来 H 期
        if not np.isfinite(seg).all():
            continue
        c = np.exp(seg)
        peak = np.maximum.accumulate(c)                 # 起点就是 C_t
        dd[i] = -float(np.min(c / peak - 1.0))          # 幅度（≥0）
    valid = np.isfinite(dd)
    return dd, valid


def ewma_sigma(td):
    """逐股 EWMA 波动（只用 ≤ t 的收益），返回 (T, N)。"""
    d = td.d
    r = np.diff(d.Lg, axis=0)                           # (T-1, N)
    T1, N = r.shape
    e = np.zeros((T1, N))
    prev = np.zeros(N)
    for t in range(T1):
        rt = np.where(np.isfinite(r[t]), r[t], 0.0)
        prev = LAM * prev + (1.0 - LAM) * rt ** 2
        e[t] = prev
    sig = np.sqrt(e)
    out = np.full((d.T, N), np.nan)
    out[1:] = sig
    return out


# ---------------------------------------------------------------- 模型
def fit_predict(name, Xtr, ytr, Xte, sig_tr, sig_te, H, seed=0):
    name = name.lower()
    if name == "zero":
        return np.zeros(len(Xte))
    if name == "hist":
        return np.full(len(Xte), float(np.mean(ytr)))
    if name == "vol":
        # dd ≈ k · σ·√H，k 只用训练段拟合（无截距最小二乘），充分因果
        x = sig_tr * np.sqrt(H)
        ok = np.isfinite(x) & np.isfinite(ytr) & (x > 0)
        if ok.sum() < 500:
            return np.full(len(Xte), float(np.mean(ytr)))
        k = float(np.sum(ytr[ok] * x[ok]) / max(1e-12, np.sum(x[ok] ** 2)))
        return np.clip(k * sig_te * np.sqrt(H), 0, None)
    ok = np.isfinite(Xtr).any(axis=1) & np.isfinite(ytr)
    if name == "xgb":
        from xgboost import XGBRegressor
        m = XGBRegressor(max_depth=5, learning_rate=0.15, n_estimators=80, max_bin=64,
                         tree_method="hist", n_jobs=-1, random_state=int(seed), verbosity=0)
        m.fit(Xtr[ok], ytr[ok])
        return np.clip(m.predict(Xte), 0, None)
    if name == "cat":
        from catboost import CatBoostRegressor
        m = CatBoostRegressor(loss_function="RMSE", depth=6, learning_rate=0.12,
                              iterations=300, l2_leaf_reg=3.0, random_seed=int(seed),
                              verbose=0, allow_writing_files=False, thread_count=-1)
        m.fit(Xtr[ok], ytr[ok])
        return np.clip(m.predict(Xte), 0, None)
    if name.startswith("q"):
        from xgboost import XGBRegressor
        a = float(name[1:]) / 100.0
        m = XGBRegressor(objective="reg:quantileerror", quantile_alpha=a, max_depth=5,
                         learning_rate=0.15, n_estimators=80, max_bin=64, tree_method="hist",
                         n_jobs=-1, random_state=int(seed), verbosity=0)
        m.fit(Xtr[ok], ytr[ok])
        return np.clip(m.predict(Xte), 0, None)
    raise ValueError(f"未知模型 {name}")


# ---------------------------------------------------------------- 主流程
def run(period="w", H=20, models=("zero", "hist", "vol", "xgb", "cat", "q50", "q80", "q90"),
        folds=3, stride=4, seed=0, save=True):
    t0 = time.time()
    td = TrendData(period)
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    X, didx, jidx = P["X"], P["didx"], P["jidx"]
    Xr = rank_transform(X, didx)
    dd, valid = build_label(td, didx, jidx, H)
    SIG = ewma_sigma(td)
    sig = SIG[didx, jidx]
    reg = _regime(td, didx)
    print(f"[MDD] {period} H={H} 面板 {len(didx):,} 行（标签完整 {int(valid.sum()):,}）"
          f" 折={folds} stride={stride}　平均回撤幅度 {np.nanmean(dd)*100:.2f}%", flush=True)

    rows = []
    min_hist = max(80, int(2 * H))
    for fd in _folds(td, H, folds=folds, stride=stride, min_hist=min_hist):
        tr = (didx + H <= fd["cal_start"]) & valid
        te = (didx >= fd["start"]) & (didx < fd["end"]) & valid
        if tr.sum() < 12000 or te.sum() < 2000:
            print(f"  折{fd['idx']} 样本不足（tr={int(tr.sum())}, te={int(te.sum())}）")
            continue
        preds = {}
        cal = (didx >= fd["cal_start"]) & (didx < fd["start"]) & valid
        for name in models:
            try:
                preds[name] = fit_predict(name, Xr[tr], dd[tr], Xr[te], sig[tr], sig[te], H, seed)
            except Exception as e:
                print(f"  折{fd['idx']} {name} 失败：{e!r}")
                continue
            # 分位数模型：**conformal 校准**。原始分位数区间系统性偏窄
            # （名义 80% 实测只有 72~77%），用标定段的残差分位数平移一次即可，
            # 且完全因果（标定段在测试段之前、且不参与训练）。
            if name.startswith("q") and cal.sum() > 3000:
                q = float(name[1:]) / 100.0
                pc = fit_predict(name, Xr[tr], dd[tr], Xr[cal], sig[tr], sig[cal], H, seed)
                shift = float(np.quantile(dd[cal] - pc, q))
                preds[name + "c"] = np.clip(preds[name] + shift, 0, None)
        yte = dd[te]
        didx_te = didx[te]
        for name, pr in preds.items():
            err = np.abs(pr - yte) * 100
            rk = np.argsort(np.argsort(pr)).astype(float)
            yk = np.argsort(np.argsort(yte)).astype(float)
            corr = (float(np.corrcoef(rk, yk)[0, 1])
                    if pr.std() > 0 and yte.std() > 0 else None)
            by = {}
            for dt in np.unique(didx_te):
                m0 = didx_te == dt
                if m0.sum() < 100:
                    continue
                for tg in reg.get(int(dt), ("未知", "未知")):
                    d0 = by.setdefault(tg, [0.0, 0])
                    d0[0] += float(err[m0].sum())
                    d0[1] += int(m0.sum())
            by = {k: round(v[0] / v[1], 2) for k, v in by.items() if v[1] >= 2000}
            rows.append(dict(model=name, fold=fd["idx"], n=int(len(yte)), by_regime=by,
                             mdd_mae=round(float(np.mean(err)), 2),
                             corr=None if corr is None else round(corr, 3),
                             pred_mean=round(float(np.mean(pr)) * 100, 2),
                             act_mean=round(float(np.mean(yte)) * 100, 2),
                             _err=err))
        # 配对块 bootstrap（相对 vol 与 zero）
        blk = max(2, int(np.ceil(H / stride)) + 1)
        base_err = {}
        for nm in ("vol", "zero"):
            if nm in preds:
                base_err[nm] = np.abs(preds[nm] - yte) * 100
        for name, pr in preds.items():
            err = np.abs(pr - yte) * 100
            for nm, be in base_err.items():
                if name == nm:
                    continue
                mn, lo, hi = _paired_boot(didx_te, err - be, block_dates=blk)
                for r in rows:
                    if r["model"] == name and r["fold"] == fd["idx"]:
                        r[f"vs_{nm}"] = round(mn, 2)
                        r[f"vs_{nm}_lo"] = round(lo, 2)
                        r[f"vs_{nm}_hi"] = round(hi, 2)
                        break
        # 分位数覆盖率（P80/P90 名义 0.8/0.9）
        for q in ("q80", "q90", "q80c", "q90c"):
            if q in preds:
                cov = float(np.mean(yte <= preds[q])) * 100
                for r in rows:
                    if r["model"] == q and r["fold"] == fd["idx"]:
                        r["coverage"] = round(cov, 1)
                        break
        if "vol" in preds:
            r_vol = [r for r in rows if r["model"] == "vol" and r["fold"] == fd["idx"]]
            r_xgb = [r for r in rows if r["model"] == "xgb" and r["fold"] == fd["idx"]]
            if r_vol and r_xgb:
                print(f"  折{fd['idx']}  vol MAE {r_vol[0]['mdd_mae']:>5.2f}pp  "
                      f"xgb MAE {r_xgb[0]['mdd_mae']:>5.2f}pp  "
                      f"配对差 {r_xgb[0].get('vs_vol', float('nan')):+.2f}pp", flush=True)

    if not rows:
        print("没有可用结果")
        return None

    def g(rs, k):
        vals = [r.get(k) for r in rs if r.get(k) is not None]
        return round(float(np.mean(vals)), 2) if vals else None

    print(f"\n{'='*18} 汇总（{period} H={H}，{folds} 折） {'='*18}")
    print(f"  {'模型':<7}{'MDD MAE':>9}{'秩相关':>8}{'预测均值':>9}{'实际均值':>9}"
          f"{'vs vol':>10}{'95%CI':>18}{'覆盖率':>8}")
    summ = {}
    for name in models:
        rs = [r for r in rows if r["model"] == name]
        if not rs:
            continue
        ci = "—"
        if g(rs, "vs_vol") is not None:
            ci = f"[{g(rs,'vs_vol_lo'):+.2f},{g(rs,'vs_vol_hi'):+.2f}]"
        s = dict(n_folds=len(rs), mdd_mae=g(rs, "mdd_mae"), corr=g(rs, "corr"),
                 pred_mean=g(rs, "pred_mean"), act_mean=g(rs, "act_mean"),
                 vs_vol=g(rs, "vs_vol"), vs_vol_lo=g(rs, "vs_vol_lo"),
                 vs_vol_hi=g(rs, "vs_vol_hi"), vs_zero=g(rs, "vs_zero"),
                 coverage=g(rs, "coverage"), folds=rs)
        summ[name] = s
        print(f"  {name:<7}{s['mdd_mae']:>8.2f}pp{str(s['corr']):>8}{s['pred_mean']:>8.2f}%"
              f"{s['act_mean']:>8.2f}%{str(s['vs_vol']):>10}{ci:>18}{str(s['coverage']):>8}")

    print("\n  === 分市场环境 MDD MAE（百分点）===")
    keys = ["牛", "震荡", "熊", "高波动", "低波动"]
    print(f"  {'模型':<7}" + "".join(f"{k:>9}" for k in keys))
    for name in summ:
        agg = {}
        for r in summ[name]["folds"]:
            for k, v2 in (r.get("by_regime") or {}).items():
                agg.setdefault(k, []).append(v2)
        line = f"  {name:<7}"
        for k in keys:
            line += f"{(f'{np.mean(agg[k]):.2f}' if k in agg else '—'):>9}"
        print(line)

    v = summ.get("vol")
    if v:
        print("\n  === 关键判定：能不能打过 EWMA 波动率基线 ===")
        for name, s in summ.items():
            if name == "vol" or s["vs_vol"] is None:
                continue
            sig = ("显著更好" if s["vs_vol_hi"] < 0 else
                   ("显著更差" if s["vs_vol_lo"] > 0 else "不显著"))
            print(f"  {name:<7} 配对差 {s['vs_vol']:+.2f}pp  "
                  f"CI [{s['vs_vol_lo']:+.2f},{s['vs_vol_hi']:+.2f}] → {sig}")
        print("  注：负值 = 模型 MAE 更小（更好）；CI 跨 0 表示打不过也说不清更差")
    clean = [{k: v2 for k, v2 in r.items() if k != "_err"} for r in rows]
    for nm in summ:
        summ[nm]["folds"] = [{k: v2 for k, v2 in r.items() if k != "_err"}
                             for r in summ[nm]["folds"]]
    res = dict(period=period, H=H, stride=stride, folds=folds, seed=seed, lam=LAM,
               summary=summ, rows=clean,
               produced_at=time.strftime("%Y-%m-%d %H:%M"))
    if save:
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, f"mdd_bench_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"\n已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=20)
    ap.add_argument("--models", default="zero,hist,vol,xgb,cat,q50,q80,q90")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--stride", type=int, default=4)
    a = ap.parse_args()
    run(a.period, a.H, tuple(x.strip() for x in a.models.split(",")), a.folds, a.stride)
