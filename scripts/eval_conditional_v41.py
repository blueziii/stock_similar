# -*- coding: utf-8 -*-
"""V4.1 P1：**跨股票条件预测**的第一关——"条件差异到底可不可重复"。

判据写在 `docs/v4-protocol.md`（第三节）。这里只做三件事：

1. **结构表征**：把全市场的 (股票, 时点) 行压成 8 类"历史结构"（KMeans，**只在训练段拟合**）：
   多周期收益、波动变化、回撤结构、量能变化、趋势年龄、距均线；
2. **市场环境**：按**训练段**分位切 3 档（市场 60 期累计收益）；
3. **条件差异检验**：格均值 μ(p, r, k)（k 期后累计**超额**收益）——
   · 训练段 vs 测试段的**格级排序相关** ρ；
   · 每个结构类型的"上行环境 − 下行环境"对比 Δ(p) 在两边是否同号；
   · 最显著那一格的 Δ 按日期块 bootstrap 的 95% CI。

外加一条模型对照（不是判据，先看方向）：
把**全市场**样本喂给 LightGBM 学 k 期超额收益，和"零漂移"、"该股自身历史中位"比 MAE。

用法：
    python scripts/eval_conditional_v41.py --period w --H 26
    python scripts/eval_conditional_v41.py --all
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
from eval_regime_path import block_bootstrap  # noqa: E402

CFG = [("w", 13, 3), ("w", 26, 3), ("d", 20, 10)]
KS = (5, 13)          # 观察期限（不足 H 时自动裁掉）
N_PAT = 8             # 结构类型数
MIN_CELL = 200        # 一格至少多少训练样本才参与比较
S_NAMES = ["gap_hi", "rv5", "rv_ratio", "ma20_gap", "eff", "range_w"]


def _finite(A, clip=8.0):
    """把 inf / 超大幅值压回有限值（LightGBM 与 KMeans 都不吃 inf）。"""
    A = np.nan_to_num(np.asarray(A, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(A, -clip, clip)


REG_LOOK = {"w": 13, "d": 20, "m": 3}


def build_rows(td, H, stride):
    """(股票, 时点) 行：面板 X + 结构 S + 市场环境 + 超额收益标签。全部因果。"""
    d = td.d
    T = int(d.T)
    P = load_or_build_panel(td, PANEL_H.get(td.period, H), stride, 40, require_label=False)
    X = np.asarray(P["X"], dtype=np.float32)
    didx = np.asarray(P["didx"])
    jidx = np.asarray(P["jidx"])
    n = didx.size
    S, _aux = struct_features(d, didx, jidx, H)

    # 市场环境（只用历史）：市场 60 期累计收益
    mkt = np.asarray(d.mkt_mean, dtype=np.float64) if hasattr(d, "mkt_mean") else None
    if mkt is None or mkt.size != T:
        mkt = np.nanmean(np.asarray(d.Lg, dtype=np.float64), axis=1)
    RL = int(REG_LOOK.get(td.period, 20))
    reg = np.full(T, np.nan)
    reg[RL:] = mkt[RL:] - mkt[:-RL]
    reg_v = reg[didx]

    # 标签：k 期累计**超额**收益（减同期市场），要求标签成熟
    labels = {}
    for k in KS:
        if k > H:
            continue
        idx = didx + k
        ok = idx <= T - 1
        st = np.asarray(d.Lg[np.clip(idx, 0, T - 1), jidx], dtype=np.float64) - \
            np.asarray(d.Lg[didx, jidx], dtype=np.float64)
        mk = mkt[np.clip(idx, 0, T - 1)] - mkt[didx]
        lab = np.where(ok, st - mk, np.nan)
        labels[k] = lab
    # 环境分档：**扩展分位**（每个时点只用自己的历史 60 期以上）——因果，且能让
    # 任何一段测试期都出现"上行/震荡/下行"三种档（固定训练段分位做不到：2023-2024 熊市
    # 的测试段里一个"上行"样本都没有，条件对比直接没法算）。
    regb = np.full(T, -1, dtype=np.int8)
    for t in range(RL + 60, T):
        if not np.isfinite(reg[t]):
            continue
        hist = reg[RL:t]
        hist = hist[np.isfinite(hist)]
        if hist.size < 60:
            continue
        q50 = float(np.quantile(hist, 0.5))
        regb[t] = 0 if reg[t] <= q50 else 1
    regb_v = regb[didx]
    ok_all = np.isfinite(reg_v) & (regb_v >= 0)
    for k in labels:
        ok_all &= np.isfinite(labels[k])
    ok_all &= np.isfinite(S).all(axis=1)
    dates = np.asarray([str(x) for x in d.dates], dtype=object)
    return dict(X=X, S=S, didx=didx, jidx=jidx, reg=reg_v, regb=regb_v, labels=labels,
                ok=ok_all, dates=dates[didx])


def _km(Xtr, k, seed=0):
    from sklearn.cluster import KMeans
    km = KMeans(n_clusters=k, random_state=seed, n_init=10)
    km.fit(Xtr)
    return km


def _lgbm(Xtr, ytr, seed=0):
    import lightgbm as lgb
    m = lgb.LGBMRegressor(objective="l1", n_estimators=300, learning_rate=0.05,
                          num_leaves=63, min_child_samples=500, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, n_jobs=6,
                          random_state=seed, deterministic=True, force_row_wise=True,
                          verbose=-1)
    m.fit(np.nan_to_num(Xtr, nan=0.0), ytr)
    return m


def _spearman(a, b):
    a = np.asarray(a, float)
    b = np.asarray(b, float)
    if a.size < 5:
        return None

    def rk(x):
        o = np.argsort(x, kind="stable")
        r = np.empty_like(o, dtype=float)
        r[o] = np.arange(x.size, dtype=float)
        return r
    ra, rb = rk(a), rk(b)
    ra -= ra.mean()
    rb -= rb.mean()
    den = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / den) if den > 1e-12 else None


def run_config(period="w", H=26, stride=3, folds_used=(0, 1, 2), seed=0, verbose=True, pg=None):
    td = TrendData(period)
    d = td.d
    T = int(d.T)
    tb = build_rows(td, H, stride)
    if verbose:
        print("\n=== %s H=%d：面板行 %d，可用（标签成熟+结构完整）%d ==="
              % (period, H, tb["X"].shape[0], int(tb["ok"].sum())), flush=True)
    fl = _folds(td, H, folds=3, stride=stride, min_hist=max(80, 2 * H))
    if not fl:
        print("  折切不出来", flush=True)
        return None
    out = dict(period=period, H=H, stride=stride, folds=[])

    for fo in folds_used:
        fo = int(fo)
        if fo >= len(fl):
            continue
        fd = fl[fo]
        cutoff = int(fd["start"]) - 1
        te_lo, te_hi = int(fd["start"]), int(min(fd["end"], T - H - 1))
        # ---- 泄漏纪律：训练行的标签必须在测试段之前成熟，且同股窗口不重叠 ----
        tr_m = tb["ok"] & (tb["didx"] + H <= cutoff)
        te_m = tb["ok"] & (tb["didx"] >= te_lo) & (tb["didx"] < te_hi)
        if tr_m.sum() < 20000 or te_m.sum() < 2000:
            print("  折 %d 样本不足（训练 %d / 测试 %d），跳过"
                  % (fo, int(tr_m.sum()), int(te_m.sum())), flush=True)
            continue

        # ---- 结构表征：只用训练段拟合（标准化 + KMeans）----
        S = tb["S"]
        mu_ = np.nanmean(S[tr_m], axis=0)
        sd_ = np.nanstd(S[tr_m], axis=0)
        sd_[sd_ < 1e-9] = 1.0
        Sz = _finite((np.nan_to_num(S, nan=0.0) - mu_) / sd_, clip=6.0)
        sub = np.flatnonzero(tr_m)
        rng = np.random.default_rng(seed)
        if sub.size > 60000:
            sub = rng.choice(sub, 60000, replace=False)
        km = _km(Sz[sub], N_PAT, seed=seed)
        pat = km.predict(Sz)

        # ---- 市场环境：因果扩展分位（在 build_rows 里算好）----
        regb = tb["regb"]

        res = dict(idx=fo, cutoff=cutoff, n_train=int(tr_m.sum()), n_test=int(te_m.sum()),
                   test=(str(td.d.dates[te_lo]), str(td.d.dates[te_hi - 1])),
                   cells={}, model={})
        for k, lab in tb["labels"].items():
            # ---- 格均值 μ(p, r, k) ----
            mu_tr, mu_te, n_tr, n_te = {}, {}, {}, {}
            for p in range(N_PAT):
                for r in range(2):
                    m_tr = tr_m & (pat == p) & (regb == r)
                    m_te = te_m & (pat == p) & (regb == r)
                    n_tr[(p, r)] = int(m_tr.sum())
                    n_te[(p, r)] = int(m_te.sum())
                    mu_tr[(p, r)] = float(np.nanmean(lab[m_tr])) if n_tr[(p, r)] >= MIN_CELL else None
                    mu_te[(p, r)] = float(np.nanmean(lab[m_te])) if n_te[(p, r)] >= 100 else None
            cells = [c for c in mu_tr if mu_tr[c] is not None and mu_te[c] is not None]
            rho = _spearman([mu_tr[c] for c in cells], [mu_te[c] for c in cells])
            # ---- 环境对比 Δ(p) = 上行 − 下行 ----
            agree, deltas, nsig = 0, {}, 0
            for p in range(N_PAT):
                a_tr, b_tr = mu_tr.get((p, 1)), mu_tr.get((p, 0))
                a_te, b_te = mu_te.get((p, 1)), mu_te.get((p, 0))
                if None in (a_tr, b_tr, a_te, b_te):
                    continue
                d_tr, d_te = a_tr - b_tr, a_te - b_te
                deltas[p] = dict(train=d_tr, test=d_te)
                if np.sign(d_tr) == np.sign(d_te) and abs(d_tr) > 1e-9:
                    agree += 1
            n_pat_valid = len(deltas)
            # ---- 最显著一格的 Δ 的块 bootstrap（测试段）----
            best = None
            for p, v in deltas.items():
                m_te = te_m & (pat == p) & ((regb == 1) | (regb == 0))
                if m_te.sum() < 200:
                    continue
                dts = tb["dates"][m_te]
                diff = np.where(regb[m_te] == 1, lab[m_te], -lab[m_te])   # 上行减下行的逐样本差
                bb = block_bootstrap(list(dts), diff, np.unique(dts),
                                     int(np.ceil(H / max(1, stride))) + 1, n_boot=600, seed=seed)
                if best is None or abs(v["test"]) > abs(best[1]["test"]):
                    best = (p, v, bb)
            res["cells"][int(k)] = dict(
                rho=rho, n_cells=len(cells), agree=agree, n_pat_valid=n_pat_valid,
                evaluable=bool(n_pat_valid >= 4 and best is not None),
                deltas={str(p): v for p, v in deltas.items()},
                best_pattern=(best[0] if best else None),
                best_delta=(best[1] if best else None),
                best_ci=(dict(lo=best[2]["lo"], hi=best[2]["hi"], p=best[2]["p"])
                         if best and best[2] else None),
                n_tr_cell_min=int(min(n_tr.values())), n_te_cell_min=int(min(n_te.values())))

            # ---- 模型对照：全市场池化 LightGBM vs 零漂移 / 该股自身中位 ----
            XS_tr = _finite(np.column_stack([tb["X"][tr_m], S[tr_m]]), clip=1e6)
            XS_te = _finite(np.column_stack([tb["X"][te_m], S[te_m]]), clip=1e6)
            y_tr, y_te = lab[tr_m], lab[te_m]
            m = _lgbm(XS_tr, y_tr, seed=seed)
            p_hat = np.asarray(m.predict(XS_te), dtype=float)
            # 该股自身历史中位（训练段，按股票；样本不足退全市场中位）
            own = {}
            j_tr, y_tr2 = tb["jidx"][tr_m], y_tr
            gmed = float(np.nanmedian(y_tr))
            for j in np.unique(j_tr):
                v = y_tr2[j_tr == j]
                if v.size >= 30:
                    own[int(j)] = float(np.nanmedian(v))
            base_own = np.array([own.get(int(j), gmed) for j in tb["jidx"][te_m]])
            mae = dict(model=float(np.mean(np.abs(p_hat - y_te)) * 100),
                       zero=float(np.mean(np.abs(y_te)) * 100),
                       own=float(np.mean(np.abs(base_own - y_te)) * 100))
            mae["vs_zero"] = mae["model"] - mae["zero"]
            mae["vs_own"] = mae["model"] - mae["own"]
            res["model"][int(k)] = mae

        out["folds"].append(res)
        if verbose:
            print("\n  ── %s H=%d 折 %d：训练 %d 行（截至 %s）/ 测试 %d 行（%s~%s）"
                  % (period, H, fo, res["n_train"], td.d.dates[cutoff], res["n_test"],
                     res["test"][0], res["test"][1]), flush=True)
            print("     %-6s %8s %8s %10s %14s %s" %
                  ("k", "格级ρ", "有效格", "环境同号", "最显著格Δ(test)", "该格块CI"))
            for k, c in res["cells"].items():
                ci = c["best_ci"] or {}
                print("     %-6d %8s %8d %7d/%-2d %+14.2f%%   [%s, %s]"
                      % (k, ("%.2f" % c["rho"]) if c["rho"] is not None else "—",
                         c["n_cells"], c["agree"], c["n_pat_valid"],
                         (c["best_delta"]["test"] * 100) if c["best_delta"] else float("nan"),
                         ("%+.2f%%" % (ci["lo"] * 100)) if ci else "—",
                         ("%+.2f%%" % (ci["hi"] * 100)) if ci else "—"), flush=True)
            for k, mm in res["model"].items():
                print("     模型对照 k=%d：池化 %.2f / 零漂移 %.2f / 该股自身中位 %.2f（pp）→ vs 零 %+0.2f、vs 自身 %+0.2f"
                      % (k, mm["model"], mm["zero"], mm["own"], mm["vs_zero"], mm["vs_own"]),
                      flush=True)
        if pg is not None:
            pg.tick(extra="（%s H=%d 折%d）" % (period, H, fo))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--folds", default="0,1,2")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = CFG if a.all else [(a.period, a.H, 3)]
    folds = tuple(int(x) for x in a.folds.split(",") if x.strip())
    pg = Progress(total=len(cfg) * len(folds), label="进度")
    t0 = time.time()
    out = []
    MARK = "①②③"
    for i, (p, h, st) in enumerate(cfg, 1):
        print("\n########## 档位 %s %s H=%d ##########" % (MARK[min(i, 3) - 1], p, h), flush=True)
        r = run_config(p, h, stride=st, folds_used=folds, pg=pg)
        if r:
            out.append(r)
    fp = a.out or os.path.join(ROOT, "data", "trend", "conditional_v41.json")
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pg.finish("全部档位跑完")

    # ---- 收口：按预注册判据逐条给结论 ----
    print("\n" + "=" * 92)
    print("  V4.1 条件差异判据（ρ≥0.5 / 同号≥6 个结构 / 至少一格 CI 不含 0，且≥2 折满足）")
    print("=" * 92)
    for res in out:
        for k in res["folds"][0]["cells"]:
            ok_rho = ok_agree = ok_ci = ev = 0
            for f in res["folds"]:
                c = f["cells"].get(k)
                if not c or not c.get("evaluable"):
                    continue
                ev += 1
                ok_rho += 1 if (c["rho"] is not None and c["rho"] >= 0.5) else 0
                ok_agree += 1 if c["agree"] >= 6 else 0
                ci = c["best_ci"] or {}
                ok_ci += 1 if (ci and (ci["lo"] > 0 or ci["hi"] < 0)) else 0
            n = len(res["folds"])
            passed = (ev >= 2 and ok_rho == ev and ok_agree == ev and ok_ci >= 1)
            print("  %s H=%-3d k=%-3s  可评估折 %d/%d：ρ达标 %d  同号达标 %d  CI显著 %d  → %s"
                  % (res["period"], res["H"], k, ev, n, ok_rho, ok_agree, ok_ci,
                     "✔通过" if passed else "不通过"))
    print("\n结果写入 %s（用时 %s）" % (fp, fmt_sec(time.time() - t0)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
