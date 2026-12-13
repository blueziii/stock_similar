# -*- coding: utf-8 -*-
"""V5.0：**路径结构**能不能提前预测？（S1 / S2 / S3）

研究目标变了：不再问"未来收益是多少"，改问"未来路径的**结构**能不能提前识别"。
预注册见 `docs/v4-final-report.md` 第七节。三个问题各配"必须赢的基线"：

| # | 问题 | 标签（本脚本实现） | 必须赢的基线 |
|---|---|---|---|
| S1 | **低点位置**能否预测？ | 未来 H 期内累计收益最低点出现在第几期（1..H） | 训练段该位置的中位数（常数预测） |
| S2 | **趋势持续**能否预测？ | 20 期动量的符号还能维持多少期（1..H，截断） | 训练段该持续时长的中位数 |
| S3 | **波动收缩→扩张**能否预测？ | 低波状态（vol20 的 250 期 z < −0.5）之后 H 期内是否出现 z > +0.5 | 训练段该事件的基础发生率（常数概率） |

判据（与 `docs/v4-protocol.md` 一致）：
  · **三折都要比基线好**（不是平均更好）；
  · 配对块 bootstrap（按交易日期）95% CI 不含 0；
  · Holm 校正后仍显著；
  · 训练标签必须在测试段前 H 期成熟；同股窗口不跨训练/测试。

注意：这只回答"结构能不能被预测"，**不改紫线**。是否用于带宽要等 S4。

用法：
    python scripts/eval_structure_v50.py --all
    python scripts/eval_structure_v50.py --period w --H 26
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "web")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import warnings  # noqa: E402
warnings.filterwarnings("ignore")

from trend.data import TrendData  # noqa: E402
from trend.path_predict import load_or_build_panel, PANEL_H  # noqa: E402
from trend.upside import struct_features  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from eval_xs_path_v42 import _boot_diff, _holm  # noqa: E402

CFG = [("w", 26, 3), ("d", 20, 10)]
VOL_WIN, Z_LO, Z_HI = 20, -0.5, 0.5
# 波动参考窗口：周线只有 407 个时点，用 250 期会让 z 在前 270 期全是 NaN（第一折训练里
# 一个低波样本都没有）。按周期给：周 60（≈1.2 年）、日 250、月 24。
VOL_REF = {"w": 60, "d": 250, "m": 24}


def _rolling(a, win, fn):
    """对 (T,) 或 (T,N) 沿时间做滚动统计（只用历史，窗口含当前）。"""
    T = a.shape[0]
    out = np.full_like(a, np.nan, dtype=np.float64)
    for t in range(win - 1, T):
        seg = a[t - win + 1:t + 1]
        out[t] = fn(seg)
    return out


def vol_z(Lg, ref):
    """vol20 相对自身 ref 期的 z 分数（因果）。返回 (T,N)。"""
    r = np.full_like(Lg, np.nan)
    r[1:] = Lg[1:] - Lg[:-1]
    v = _rolling(r, VOL_WIN, lambda s: np.nanstd(s, axis=0))
    mu = _rolling(v, ref, lambda s: np.nanmean(s, axis=0))
    sd = _rolling(v, ref, lambda s: np.nanstd(s, axis=0))
    with np.errstate(invalid="ignore", divide="ignore"):
        z = (v - mu) / np.where(sd > 1e-12, sd, np.nan)
    return z


def build(td, H, stride):
    d = td.d
    T, N = int(d.T), int(d.N)
    P = load_or_build_panel(td, PANEL_H.get(td.period, H), stride, 40, require_label=False)
    X = np.asarray(P["X"], dtype=np.float32)
    didx, jidx = np.asarray(P["didx"]), np.asarray(P["jidx"])
    S, _ = struct_features(d, didx, jidx, H)
    Lg = np.asarray(d.Lg, dtype=np.float64)

    # ---- S1：未来 H 期内最低点位置（1..H，负号=越低越早）----
    base = Lg[didx, jidx]
    path = np.full((didx.size, H), np.nan)
    for s in range(1, H + 1):
        idx = didx + s
        ok = idx <= T - 1
        v = Lg[np.clip(idx, 0, T - 1), jidx] - base
        v[~ok] = np.nan
        path[:, s - 1] = v
    full = np.isfinite(path).all(axis=1)
    low_pos = np.where(full, np.nanargmin(np.where(np.isfinite(path), path, np.inf), axis=1) + 1, np.nan)
    hi_pos = np.where(full, np.nanargmax(np.where(np.isfinite(path), path, -np.inf), axis=1) + 1, np.nan)

    # ---- S2：20 期动量符号还能维持多少期（1..H，截断）----
    mom = np.full_like(Lg, np.nan)
    mom[20:] = Lg[20:] - Lg[:-20]
    cur = mom[didx, jidx]
    sgn = np.sign(cur)
    dur = np.full(didx.size, np.nan)
    for s in range(1, H + 1):
        idx = didx + s
        ok = (idx <= T - 1) & np.isfinite(sgn)
        f = np.full(didx.size, np.nan)
        v = mom[np.clip(idx, 0, T - 1), jidx]
        f[ok] = np.sign(v[ok])
        flip = np.abs(f - sgn) > 1e-9
        upd = np.isnan(dur) & (sgn != 0) & ok
        dur[upd & flip] = s
    dur[np.isnan(dur) & (sgn != 0)] = H          # 到窗口末尾还没翻 → 截断为 H
    dur[sgn == 0] = np.nan

    # ---- S3：低波状态之后 H 期内是否转高波 ----
    z = vol_z(Lg, int(VOL_REF.get(td.period, 250)))
    z0 = z[didx, jidx]
    low = z0 < Z_LO
    ev = np.full(didx.size, np.nan)
    for s in range(1, H + 1):
        idx = didx + s
        ok = idx <= T - 1
        v = z[np.clip(idx, 0, T - 1), jidx]
        hit = ok & np.isfinite(v) & (v > Z_HI)
        ev[hit] = 1.0
        ev[ok & np.isfinite(v) & (ev != 1.0)] = 0.0
    ev[~low] = np.nan

    dates = np.asarray([str(x) for x in d.dates], dtype=object)
    ok_common = np.isfinite(S).all(axis=1)
    return dict(X=X, S=S, didx=didx, jidx=jidx, dates=dates[didx],
                low_pos=low_pos, hi_pos=hi_pos, dur=dur, ev=ev,
                ok_common=ok_common, n_rows=didx.size)


def _own_base(jidx_tr, y_tr, jidx_te, min_n=30, fn="median"):
    """该股自身历史的基线（中位数 / 基础发生率），样本不足退全市场中位。"""
    g = float(np.median(y_tr)) if fn == "median" else float(np.mean(y_tr))
    per = {}
    for j in np.unique(jidx_tr):
        v = y_tr[jidx_tr == j]
        if v.size >= min_n:
            per[int(j)] = float(np.median(v)) if fn == "median" else float(np.mean(v))
    return np.array([per.get(int(j), g) for j in jidx_te])


def _lgbm_reg(Xtr, ytr, Xte, seed=0):
    import lightgbm as lgb
    m = lgb.LGBMRegressor(objective="l1", n_estimators=300, learning_rate=0.05,
                          num_leaves=63, min_child_samples=400, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, n_jobs=6,
                          random_state=seed, deterministic=True, force_row_wise=True, verbose=-1)
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def _lgbm_cls(Xtr, ytr, Xte, seed=0):
    import lightgbm as lgb
    m = lgb.LGBMClassifier(objective="binary", n_estimators=300, learning_rate=0.05,
                           num_leaves=63, min_child_samples=400, subsample=0.8,
                           subsample_freq=1, colsample_bytree=0.8, n_jobs=6,
                           random_state=seed, deterministic=True, force_row_wise=True, verbose=-1)
    m.fit(Xtr, ytr)
    return m.predict_proba(Xte)[:, 1]


def run(period="w", H=26, stride=3, seed=0, verbose=True, pg=None):
    td = TrendData(period)
    tb = build(td, H, stride)
    XS = np.column_stack([tb["X"], tb["S"]])
    XS = np.nan_to_num(XS, nan=0.0, posinf=0.0, neginf=0.0)
    XS = np.clip(XS, -1e6, 1e6)
    res = dict(period=period, H=H, stride=stride, n_rows=int(tb["n_rows"]), folds=[])
    fl = _folds(td, H, folds=3, stride=stride, min_hist=max(80, 2 * H))
    if verbose:
        print("\n=== V5.0 %s H=%d：面板 %d 行 ===" % (period, H, tb["n_rows"]), flush=True)

    for fd in fl:
        tr = (tb["didx"] + H <= fd["cal_start"]) & tb["ok_common"]
        te = (tb["didx"] >= fd["start"]) & (tb["didx"] < fd["end"]) & tb["ok_common"]
        if tr.sum() < 20000 or te.sum() < 3000:
            print("  折%d 样本不足（%d/%d）" % (fd["idx"], tr.sum(), te.sum()), flush=True)
            continue
        te_rows = np.flatnonzero(te)
        out = dict(idx=int(fd["idx"]), n_tr=int(tr.sum()), n_te=int(te.sum()),
                   test=(str(td.d.dates[int(fd["start"])]), str(td.d.dates[int(fd["end"]) - 1])),
                   s1={}, s1hi={}, s2={}, s3={})

        # ---------- S1：低点位置（回归，MAE 期数）----------
        for key, lab in (("s1", tb["low_pos"]), ("s1hi", tb["hi_pos"])):
            y = lab
            m_tr = tr & np.isfinite(y)
            ok_te = np.isfinite(y[te_rows])
            rows_te = te_rows[ok_te]
            if m_tr.sum() < 10000 or rows_te.size < 2000:
                continue
            p = _lgbm_reg(XS[m_tr], y[m_tr], XS[rows_te], seed=seed)
            base = float(np.median(y[m_tr]))
            e_m = np.abs(p - y[rows_te])
            e_b = np.abs(base - y[rows_te])
            diff = e_m - e_b
            lo, hi, pv = _boot_diff(tb["dates"][rows_te], diff, seed=seed)
            own = _own_base(tb["jidx"][m_tr], y[m_tr], tb["jidx"][rows_te])
            e_o = np.abs(own - y[rows_te])
            diff2 = e_m - e_o
            lo2, hi2, pv2 = _boot_diff(tb["dates"][rows_te], diff2, seed=seed)
            out[key] = dict(mae_model=float(e_m.mean()), mae_base=float(e_b.mean()),
                            delta=float(diff.mean()), ci=[lo, hi], p=pv, base=base,
                            mae_own=float(e_o.mean()), delta_own=float(diff2.mean()),
                            ci_own=[lo2, hi2], p_own=pv2, n=int(rows_te.size))

        # ---------- S2：趋势持续（回归，MAE 期数）----------
        y = tb["dur"]
        m_tr = tr & np.isfinite(y)
        rows_te = te_rows[np.isfinite(y[te_rows])]
        if m_tr.sum() >= 10000 and rows_te.size >= 2000:
            p = _lgbm_reg(XS[m_tr], y[m_tr], XS[rows_te], seed=seed)
            base = float(np.median(y[m_tr]))
            e_m, e_b = np.abs(p - y[rows_te]), np.abs(base - y[rows_te])
            diff = e_m - e_b
            lo, hi, pv = _boot_diff(tb["dates"][rows_te], diff, seed=seed)
            own = _own_base(tb["jidx"][m_tr], y[m_tr], tb["jidx"][rows_te])
            e_o = np.abs(own - y[rows_te])
            diff2 = e_m - e_o
            lo2, hi2, pv2 = _boot_diff(tb["dates"][rows_te], diff2, seed=seed)
            out["s2"] = dict(mae_model=float(e_m.mean()), mae_base=float(e_b.mean()),
                             delta=float(diff.mean()), ci=[lo, hi], p=pv, base=base,
                             mae_own=float(e_o.mean()), delta_own=float(diff2.mean()),
                             ci_own=[lo2, hi2], p_own=pv2, n=int(rows_te.size))

        # ---------- S3：低波→高波（分类，Brier 越低越好）----------
        y = tb["ev"]
        m_tr = tr & np.isfinite(y)
        rows_te = te_rows[np.isfinite(y[te_rows])]
        if m_tr.sum() >= 10000 and rows_te.size >= 2000:
            yte = y[rows_te]
            p = _lgbm_cls(XS[m_tr], y[m_tr], XS[rows_te], seed=seed)
            base = float(y[m_tr].mean())
            e_m = (p - yte) ** 2
            e_b = (base - yte) ** 2
            diff = e_m - e_b
            lo, hi, pv = _boot_diff(tb["dates"][rows_te], diff, seed=seed)
            try:
                from sklearn.metrics import roc_auc_score
                auc = float(roc_auc_score(yte, p)) if len(np.unique(yte)) > 1 else float("nan")
            except Exception:  # noqa: BLE001
                auc = float("nan")
            own = _own_base(tb["jidx"][m_tr], y[m_tr], tb["jidx"][rows_te], min_n=30, fn="mean")
            e_o = (own - yte) ** 2
            diff2 = e_m - e_o
            lo2, hi2, pv2 = _boot_diff(tb["dates"][rows_te], diff2, seed=seed)
            out["s3"] = dict(brier_model=float(e_m.mean()), brier_base=float(e_b.mean()),
                             delta=float(diff.mean()), ci=[lo, hi], p=pv, base=base,
                             brier_own=float(e_o.mean()), delta_own=float(diff2.mean()),
                             ci_own=[lo2, hi2], p_own=pv2,
                             auc=auc, n=int(rows_te.size))

        res["folds"].append(out)
        if verbose:
            print("\n  ── V5.0 %s H=%d 折 %d：训练 %d / 测试 %d（%s~%s）"
                  % (period, H, out["idx"], out["n_tr"], out["n_te"], out["test"][0], out["test"][1]),
                  flush=True)
            for k, tag, unit in (("s1", "S1 低点位置", "期"), ("s1hi", "S1 高点位置", "期"),
                                 ("s2", "S2 趋势持续", "期")):
                v = out.get(k) or {}
                if not v:
                    continue
                print("     %-12s 模型 %.3f / 全市场中位 %.3f / 该股自身 %.3f %s"
                      "（vs中位 Δ %+0.3f p=%.3f；vs自身 Δ %+0.3f CI[%+.3f,%+.3f] p=%.3f，n=%d）"
                      % (tag, v["mae_model"], v["mae_base"], v.get("mae_own", float("nan")), unit,
                         v["delta"], v["p"], v.get("delta_own", float("nan")),
                         v.get("ci_own", [float("nan")] * 2)[0], v.get("ci_own", [float("nan")] * 2)[1],
                         v.get("p_own", float("nan")), v["n"]), flush=True)
            v = out.get("s3") or {}
            if v:
                print("     %-12s Brier 模型 %.4f / 基础率 %.4f / 该股自身 %.4f"
                      "（vs基础率 Δ %+.4f p=%.3f；vs自身 Δ %+.4f p=%.3f；AUC %.3f，n=%d）"
                      % ("S3 低波→高波", v["brier_model"], v["brier_base"], v.get("brier_own", float("nan")),
                         v["delta"], v["p"], v.get("delta_own", float("nan")),
                         v.get("p_own", float("nan")), v["auc"], v["n"]), flush=True)
        if pg is not None:
            pg.tick(extra="（%s H=%d 折%d）" % (period, H, out["idx"]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = CFG if a.all else [(a.period, a.H, 3)]
    pg = Progress(total=len(cfg) * 3, label="进度")
    t0 = time.time()
    out = []
    for p, h, st in cfg:
        r = run(p, h, st, pg=pg)
        if r and r["folds"]:
            out.append(r)
    fp = a.out or os.path.join(ROOT, "data", "trend", "structure_v50.json")
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pg.finish("V5.0 跑完")

    print("\n" + "=" * 104)
    print("  V5.0 判据：三折都比基线好 + 块 bootstrap CI 不含 0 + Holm（结构预测，不动紫线）")
    print("=" * 104)
    keys, pv = [], []
    for res in out:
        for k, tag in (("s1", "S1低点"), ("s1hi", "S1高点"), ("s2", "S2趋势持"), ("s3", "S3低→高")):
            fs = [f[k] for f in res["folds"] if f.get(k)]
            if not fs:
                continue
            keys.append((res["period"], res["H"], k, tag))
            pv.append(float(np.median([v["p"] for v in fs])))
    adj = _holm(np.array(pv)) if pv else np.array([])
    for i, (p, h, k, tag) in enumerate(keys):
        res = [r for r in out if r["period"] == p and r["H"] == h][0]
        fs = [f[k] for f in res["folds"] if f.get(k)]
        n = len(fs)
        better = sum(1 for v in fs if v["delta"] < 0)
        sig = sum(1 for v in fs if v["ci"][1] < 0)
        better2 = sum(1 for v in fs if v.get("delta_own", 1) < 0)
        sig2 = sum(1 for v in fs if (v.get("ci_own") or [0, 1])[1] < 0)
        passed = (n >= 2 and better == n and sig == n and better2 == n and sig2 == n
                  and adj[i] < 0.05)
        print("  %s H=%-3d %-8s vs全市场中位 更好 %d/%d 显著 %d/%d ｜ vs该股自身 更好 %d/%d 显著 %d/%d"
              " ｜ Holm p=%.4f → %s"
              % (p, h, tag, better, n, sig, n, better2, n, sig2, n, adj[i],
                 "✔通过" if passed else "不通过"))
    print("\n结果写入 %s（用时 %s）" % (fp, fmt_sec(time.time() - t0)))


if __name__ == "__main__":
    main()
