# -*- coding: utf-8 -*-
"""V4.1 P1-b：把"市场环境"从**方向**换成**波动**，并同时看幅度类标签。

为什么：P1 的结论是"格级排序可复现（ρ 中位 0.58），但方向环境不可复现（同号率≈随机）"，
而项目里唯一站住的是**幅度/波动**。所以这一版问的是同一句话的另一半：

> 相同历史结构，在**高波动环境**和**低波动环境**下，后续的**幅度**（|收益| / |最大回撤| / 区间振幅）
> 是否存在**可重复的差异**？

判据同 `docs/v4-protocol.md` 第三节，只是把"上行 vs 下行"换成"高波 vs 低波"，
标签加了三个幅度口径：

| 标签 | 定义 |
|---|---|
| `exc` | k 期累计**超额**收益（减同期市场）——水平口径，作为对照 |
| `abs` | k 期累计收益的**绝对值**（原价路径） |
| `mdd` | 未来 k 期路径的 **|最大回撤|**（原价路径） |
| `rng` | 未来 k 期路径的**振幅**（最高 − 最低，对数） |

用法：
    python scripts/eval_cond_vol_v41.py --reg vol
    python scripts/eval_cond_vol_v41.py --reg vol --all
    python scripts/eval_cond_vol_v41.py --reg dir            # 复现 P1（对照）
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
KS = (5, 13)
N_PAT = 8
MIN_CELL = 200
REG_LOOK = {"w": 13, "d": 20, "m": 3}
S_NAMES = ["gap_hi", "rv5", "rv_ratio", "ma20_gap", "eff", "range_w"]
TARGETS = ("exc", "abs", "mdd", "rng")


def _finite(A, clip=8.0):
    A = np.nan_to_num(np.asarray(A, dtype=np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    return np.clip(A, -clip, clip)


def build_rows(td, H, stride, reg_mode="vol"):
    d = td.d
    T = int(d.T)
    P = load_or_build_panel(td, PANEL_H.get(td.period, H), stride, 40, require_label=False)
    X = np.asarray(P["X"], dtype=np.float32)
    didx = np.asarray(P["didx"])
    jidx = np.asarray(P["jidx"])
    n = didx.size
    S, _aux = struct_features(d, didx, jidx, H)

    Lg = np.asarray(d.Lg, dtype=np.float64)
    mkt = np.nanmean(Lg, axis=1)                       # 等权市场对数指数（因果）
    RL = int(REG_LOOK.get(td.period, 20))

    if reg_mode == "dir":
        reg = np.full(T, np.nan)
        reg[RL:] = mkt[RL:] - mkt[:-RL]
    else:                                              # 波动环境：近 RL 期市场收益的实现波动
        mret = np.full(T, np.nan)
        mret[1:] = mkt[1:] - mkt[:-1]
        reg = np.full(T, np.nan)
        for t in range(RL + 1, T):
            w = mret[t - RL + 1:t + 1]
            w = w[np.isfinite(w)]
            if w.size >= max(5, RL // 2):
                reg[t] = float(np.std(w))
    reg_v = reg[didx]

    # 环境分档：因果扩展分位（每个时点只用自己的历史）→ 低/高 两档
    regb = np.full(T, -1, dtype=np.int8)
    for t in range(RL + 60, T):
        if not np.isfinite(reg[t]):
            continue
        hist = reg[RL:t]
        hist = hist[np.isfinite(hist)]
        if hist.size < 60:
            continue
        regb[t] = 0 if reg[t] <= float(np.quantile(hist, 0.5)) else 1
    regb_v = regb[didx]

    # ---- 标签：水平（超额）+ 三个幅度口径（原价路径）----
    labels = {}
    for k in KS:
        if k > H:
            continue
        idx = didx + k
        ok = idx <= T - 1
        base = Lg[didx, jidx]
        st = Lg[np.clip(idx, 0, T - 1), jidx] - base
        mk = mkt[np.clip(idx, 0, T - 1)] - mkt[didx]
        exc = np.where(ok, st - mk, np.nan)
        # 路径极值：逐期推进，累计 running max / min / drawdown
        hi = np.zeros(n)
        lo = np.zeros(n)
        dd = np.zeros(n)
        rmax = np.zeros(n)
        for s in range(1, k + 1):
            v = Lg[np.clip(didx + s, 0, T - 1), jidx] - base
            hi = np.maximum(hi, v)
            lo = np.minimum(lo, v)
            rmax = np.maximum(rmax, v)
            dd = np.minimum(dd, v - rmax)
        bad = ~ok
        for arr in (hi, lo, dd):
            arr[bad] = np.nan
        labels[k] = dict(exc=exc, abs=np.abs(st) * np.where(ok, 1, np.nan),
                         mdd=np.abs(dd), rng=hi - lo)
    dates = np.asarray([str(x) for x in d.dates], dtype=object)
    ok_all = np.isfinite(reg_v) & (regb_v >= 0)
    for k in labels:
        for t in labels[k].values():
            ok_all &= np.isfinite(t)
    ok_all &= np.isfinite(S).all(axis=1)
    return dict(X=X, S=S, didx=didx, jidx=jidx, reg=reg_v, regb=regb_v, labels=labels,
                ok=ok_all, dates=dates[didx], reg_mode=reg_mode)


def _km(Xtr, k, seed=0):
    from sklearn.cluster import KMeans
    return KMeans(n_clusters=k, random_state=seed, n_init=10).fit(Xtr)


def _lgbm(Xtr, ytr, seed=0):
    import lightgbm as lgb
    m = lgb.LGBMRegressor(objective="l1", n_estimators=300, learning_rate=0.05,
                          num_leaves=63, min_child_samples=500, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, n_jobs=6,
                          random_state=seed, deterministic=True, force_row_wise=True,
                          verbose=-1)
    m.fit(Xtr, ytr)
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


def run_config(period="w", H=26, stride=3, reg_mode="vol", folds_used=(0, 1, 2),
               seed=0, verbose=True, pg=None):
    td = TrendData(period)
    T = int(td.d.T)
    tb = build_rows(td, H, stride, reg_mode=reg_mode)
    if verbose:
        print("\n=== %s H=%d 环境=%s：面板行 %d，可用 %d ==="
              % (period, H, reg_mode, tb["X"].shape[0], int(tb["ok"].sum())), flush=True)
    fl = _folds(td, H, folds=3, stride=stride, min_hist=max(80, 2 * H))
    out = dict(period=period, H=H, stride=stride, reg_mode=reg_mode, folds=[])
    for fo in folds_used:
        fo = int(fo)
        if fo >= len(fl):
            continue
        fd = fl[fo]
        cutoff = int(fd["start"]) - 1
        te_lo = int(fd["start"])
        te_hi = int(min(fd["end"], T - H - 1))
        tr_m = tb["ok"] & (tb["didx"] + H <= cutoff)
        te_m = tb["ok"] & (tb["didx"] >= te_lo) & (tb["didx"] < te_hi)
        if tr_m.sum() < 20000 or te_m.sum() < 2000:
            print("  折 %d 样本不足（%d / %d），跳过" % (fo, tr_m.sum(), te_m.sum()), flush=True)
            continue

        S = tb["S"]
        mu_, sd_ = np.nanmean(S[tr_m], axis=0), np.nanstd(S[tr_m], axis=0)
        sd_[sd_ < 1e-9] = 1.0
        Sz = _finite((np.nan_to_num(S, nan=0.0) - mu_) / sd_, clip=6.0)
        sub = np.flatnonzero(tr_m)
        rng = np.random.default_rng(seed)
        if sub.size > 60000:
            sub = rng.choice(sub, 60000, replace=False)
        pat = _km(Sz[sub], N_PAT, seed=seed).predict(Sz)
        regb = tb["regb"]

        res = dict(idx=fo, cutoff=cutoff, n_train=int(tr_m.sum()), n_test=int(te_m.sum()),
                   test=(str(td.d.dates[te_lo]), str(td.d.dates[te_hi - 1])), targets={},
                   model={})
        for k, labs in tb["labels"].items():
            for tgt in TARGETS:
                lab = labs[tgt]
                mu_tr, mu_te = {}, {}
                for p in range(N_PAT):
                    for r in range(2):
                        m_tr = tr_m & (pat == p) & (regb == r)
                        m_te = te_m & (pat == p) & (regb == r)
                        mu_tr[(p, r)] = (float(np.nanmean(lab[m_tr]))
                                         if m_tr.sum() >= MIN_CELL else None)
                        mu_te[(p, r)] = (float(np.nanmean(lab[m_te]))
                                         if m_te.sum() >= 100 else None)
                cells = [c for c in mu_tr if mu_tr[c] is not None and mu_te[c] is not None]
                rho = _spearman([mu_tr[c] for c in cells], [mu_te[c] for c in cells])
                agree, deltas = 0, {}
                for p in range(N_PAT):
                    a_tr, b_tr = mu_tr.get((p, 1)), mu_tr.get((p, 0))
                    a_te, b_te = mu_te.get((p, 1)), mu_te.get((p, 0))
                    if None in (a_tr, b_tr, a_te, b_te):
                        continue
                    deltas[p] = dict(train=a_tr - b_tr, test=a_te - b_te)
                    if np.sign(a_tr - b_tr) == np.sign(a_te - b_te) and abs(a_tr - b_tr) > 1e-12:
                        agree += 1
                best = None
                for p in deltas:
                    m_te = te_m & (pat == p) & ((regb == 1) | (regb == 0))
                    if m_te.sum() < 200:
                        continue
                    dts = tb["dates"][m_te]
                    diff = np.where(regb[m_te] == 1, lab[m_te], -lab[m_te])
                    bb = block_bootstrap(list(dts), diff, np.unique(dts),
                                         int(np.ceil(H / max(1, stride))) + 1,
                                         n_boot=600, seed=seed)
                    if best is None or abs(deltas[p]["test"]) > abs(best[1]["test"]):
                        best = (p, deltas[p], bb)
                res["targets"]["%s_%d" % (tgt, k)] = dict(
                    rho=rho, n_cells=len(cells), agree=agree, n_pat=len(deltas),
                    evaluable=bool(len(deltas) >= 4 and best is not None),
                    best_pattern=(best[0] if best else None),
                    best_delta=(best[1] if best else None),
                    best_ci=(dict(lo=best[2]["lo"], hi=best[2]["hi"], p=best[2]["p"])
                             if best and best[2] else None),
                    deltas={str(p): v for p, v in deltas.items()})

            # 水平口径才做模型对照（幅度侧下一步用格均值，不训模型）
            lab = labs["exc"]
            XS_tr = _finite(np.column_stack([tb["X"][tr_m], S[tr_m]]), clip=1e6)
            XS_te = _finite(np.column_stack([tb["X"][te_m], S[te_m]]), clip=1e6)
            y_tr, y_te = lab[tr_m], lab[te_m]
            p_hat = np.asarray(_lgbm(XS_tr, y_tr, seed=seed).predict(XS_te), dtype=float)
            res["model"][int(k)] = dict(model=float(np.mean(np.abs(p_hat - y_te)) * 100),
                                        zero=float(np.mean(np.abs(y_te)) * 100))

        out["folds"].append(res)
        if verbose:
            print("\n  ── %s H=%d [%s] 折 %d：训练 %d（截至 %s）/ 测试 %d（%s~%s）"
                  % (period, H, reg_mode, fo, res["n_train"], td.d.dates[cutoff],
                     res["n_test"], res["test"][0], res["test"][1]), flush=True)
            print("     %-8s %8s %6s %10s %14s %s" %
                  ("标签_k", "格级ρ", "有效格", "环境同号", "最显著格Δ(test)", "该格块CI"))
            for key, c in res["targets"].items():
                ci = c["best_ci"] or {}
                d = c["best_delta"]["test"] if c["best_delta"] else float("nan")
                print("     %-8s %8s %6d %7d/%-2d %+13.2f%%   [%s, %s]"
                      % (key, ("%.2f" % c["rho"]) if c["rho"] is not None else "—",
                         c["n_cells"], c["agree"], c["n_pat"], d * 100,
                         ("%+.2f%%" % (ci["lo"] * 100)) if ci else "—",
                         ("%+.2f%%" % (ci["hi"] * 100)) if ci else "—"), flush=True)
            for k, mm in res["model"].items():
                print("     水平模型对照 k=%d：池化 %.2f / 零漂移 %.2f（pp）→ %+0.2f"
                      % (k, mm["model"], mm["zero"], mm["model"] - mm["zero"]), flush=True)
        if pg is not None:
            pg.tick(extra="（%s H=%d 折%d）" % (period, H, fo))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reg", default="vol", choices=["vol", "dir"])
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
    for i, (p, h, st) in enumerate(cfg, 1):
        print("\n########## 档位 %d：%s H=%d（环境=%s） ##########" % (i, p, h, a.reg), flush=True)
        r = run_config(p, h, stride=st, reg_mode=a.reg, folds_used=folds, pg=pg)
        if r:
            out.append(r)
    fp = a.out or os.path.join(ROOT, "data", "trend", "cond_%s_v41b.json" % a.reg)
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pg.finish("全部档位跑完")

    print("\n" + "=" * 100)
    print("  V4.1-P1b 判据（ρ≥0.5 / 同号≥6 结构 / 至少一格 CI 不含 0；要求在 ≥2 个可评估折上同时成立）")
    print("=" * 100)
    for res in out:
        keys = [k for k in res["folds"][0]["targets"] if k.endswith("_13")] or \
               list(res["folds"][0]["targets"])
        for key in keys:
            ev = ok_rho = ok_agree = ok_ci = 0
            for f in res["folds"]:
                c = f["targets"].get(key)
                if not c or not c.get("evaluable"):
                    continue
                ev += 1
                ok_rho += 1 if (c["rho"] is not None and c["rho"] >= 0.5) else 0
                ok_agree += 1 if c["agree"] >= 6 else 0
                ci = c["best_ci"] or {}
                ok_ci += 1 if (ci and (ci["lo"] > 0 or ci["hi"] < 0)) else 0
            n = len(res["folds"])
            passed = (ev >= 2 and ok_rho == ev and ok_agree == ev and ok_ci >= 1)
            print("  %s H=%-3d 环境=%-3s %-8s 可评估 %d/%d：ρ达标 %d  同号达标 %d  CI显著 %d  → %s"
                  % (res["period"], res["H"], res["reg_mode"], key, ev, n,
                     ok_rho, ok_agree, ok_ci, "✔通过" if passed else "不通过"))
    print("\n结果写入 %s（用时 %s）" % (fp, fmt_sec(time.time() - t0)))


if __name__ == "__main__":
    main()
