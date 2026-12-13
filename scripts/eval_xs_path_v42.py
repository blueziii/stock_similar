# -*- coding: utf-8 -*-
"""V4.2 P0：横截面相对强弱（L_q2 分数）→ **逐期超额收益路径**，与零漂移严格对抗。

和已有实验（`prediction_v2/experiments/score_to_return.py`，2026-12-10）的区别：
那一版只验了**一个期限的终点**（H 期超额收益的 MAE），本脚本验的是**整条路径**，并按用户
新加的判据加了三样东西：

1. **逐期路径 MAE**：锚点 k ∈ {1,2,3,5,8,13,20}（≤H），每一期都比；不只终点；
2. **行业 + 市值中性化对照**：市值 = 收盘价 × 总股本（`data/fundamentals.json` 的 `shares`，
   按 `nd` 公告日做 PIT），行业 = 申万一级（`data/industry.json`）。中性化版本与原始版本并排跑；
3. **块 bootstrap + Holm**：按交易日期重采样，4 个配置（2 档位 × 2 版本）做 Holm 校正。

信号口径（完全复用已验证的那一套，不引入新东西）：
    模型分数 s = LightGBM 分类器对 `L_q2`（最强 30% vs 最弱 30%）的概率
    → 当日截面百分位 → 10 档
    → 标定段（测试段之前的独立段）统计每档每锚点的实际**超额**收益均值 μ_k[g]
    → 收缩 μ̃ = n·μ/(n+500)
    → 测试段预测超额路径 = μ̃_k[g]（锚点之间线性插值）

判据（预注册）：
  · 三折的**逐期路径 MAE 都优于零漂移**（不是平均更好）；
  · 配对块 bootstrap 95% CI 上界 < 0（改善方向）；
  · 终点 MAE 不恶化（≤ +0.05pp）；
  · 不同期限不出现严重反转（各锚点 ΔMAE 同号率 ≥ 5/7）；
  · Holm 校正后仍显著。

用法：
    python scripts/eval_xs_path_v42.py --all
    python scripts/eval_xs_path_v42.py --period w --H 26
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
from trend.path_predict import load_or_build_panel  # noqa: E402
from trend.dir_research import build_labels, rank_transform  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from trend.validate import fit_predict  # noqa: E402

CFG = [("w", 26, 3), ("d", 20, 10)]
VARIANTS = ("raw", "ind", "neut")
ANCHORS = [1, 2, 3, 5, 8, 13, 20, 26]
NDEC = 10
K_SHRINK = 500.0


# ---------------------------------------------------------------- 数据准备
def _mkt_index(Lg):
    """等权市场对数指数（因果）：每个时点所有股票的均值。"""
    return np.nanmean(Lg, axis=1)


def _excess_labels(Lg, mkt, didx, jidx, ks):
    """未来 k 期累计**超额**收益（对数口径，减同期市场）。"""
    T = Lg.shape[0]
    out = {}
    base = Lg[didx, jidx]
    for k in ks:
        idx = didx + k
        ok = idx <= T - 1
        st = Lg[np.clip(idx, 0, T - 1), jidx] - base
        mk = mkt[np.clip(idx, 0, T - 1)] - mkt[didx]
        v = np.where(ok, st - mk, np.nan)
        out[k] = v
    return out


def _load_size(td, didx, jidx):
    """市值代理：收盘价 × 总股本（PIT：用 nd ≤ 当期日期的最近一份报告）。"""
    import json
    d = td.d
    fp = os.path.join(ROOT, "data", "fundamentals.json")
    if not os.path.exists(fp):
        return None
    fund = json.load(open(fp, encoding="utf-8"))
    T = int(d.T)
    dates = np.asarray([str(x) for x in d.dates])
    shares = np.full((T, d.N), np.nan)
    for j, code in enumerate(d.codes):
        recs = fund.get(str(code))
        if not recs:
            continue
        recs = sorted([r for r in recs if r.get("shares") and r.get("nd")], key=lambda r: r["nd"])
        if not recs:
            continue
        nds = np.array([r["nd"] for r in recs])
        sh = np.array([float(r["shares"]) for r in recs])
        pos = np.searchsorted(nds, dates, side="right") - 1
        ok = pos >= 0
        col = np.full(T, np.nan)
        col[ok] = sh[pos[ok]]
        shares[:, j] = col
    px = np.asarray(d.ohlc[:, :, 3], dtype=np.float64).T     # (T, N) 收盘价
    cap = px * shares
    return np.log(np.where(cap > 0, cap, np.nan))


def _load_industry(td):
    import json
    fp = os.path.join(ROOT, "data", "industry.json")
    if not os.path.exists(fp):
        return None
    j = json.load(open(fp, encoding="utf-8"))
    mp = j.get("map") or {}
    sw = {k: v.get("sw1") for k, v in mp.items()
          if isinstance(v, dict) and v.get("sw1")}
    names = sorted({v for v in sw.values() if v})
    idx = {n: i for i, n in enumerate(names)}
    out = np.full(len(td.d.codes), -1, dtype=np.int16)
    for k, code in enumerate(td.d.codes):
        s = sw.get(str(code))
        if s in idx:
            out[k] = idx[s]
    return out


# ---------------------------------------------------------------- 截面工具
def _pct_rank(x):
    out = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return out
    v = x[ok]
    order = np.argsort(np.argsort(v, kind="stable"), kind="stable")
    out[ok] = order / (len(v) - 1)
    return out


def _ranks_by_date(vals, didx):
    """当日截面百分位。"""
    out = np.full(len(vals), np.nan)
    order = np.argsort(didx, kind="stable")
    sd = didx[order]
    cuts = np.flatnonzero(np.diff(sd)) + 1
    for grp in np.split(order, cuts):
        out[grp] = _pct_rank(vals[grp])
    return out


def _deciles(pr):
    dec = np.floor(pr * NDEC)
    return np.clip(np.where(np.isfinite(pr), dec, -1), -1, NDEC - 1).astype(np.int8)


def _neutral_signal(pr, didx, ind, sz, mode="ind_sz"):
    """行业 + 市值中性化：先去行业均值，再在当日截面回归掉市值分位，取残差并重排。

    `mode`：`ind` 只做行业、`sz` 只做市值、`ind_sz` 两者都做（默认）。
    分开做是为了回答"增量到底来自行业暴露还是市值暴露"（V4.2-P3）。

    **2026-12-13 修正**：旧实现算出了 `order = argsort(key)` 却没用它——
    `kv = key[ok]` 仍是原始顺序，于是 `np.diff(kv)` 的分组边界落在**任意行位置**上，
    "去行业均值"实际变成了按行区间去均值；`mode="sz"` 更是直接返回原始秩（市值完全没中性化）。
    这个 bug 让 V4.2-P0 里 `ind`/`neut` 两列数字失真（已重跑并更正，见 docs/experiments.md）。
    """
    out = pr.copy()
    # 1) 去行业均值（当日 × 行业）
    if mode in ("ind", "ind_sz"):
        key = didx.astype(np.int64) * 10000 + (np.asarray(ind, dtype=np.int64) + 1)
        ok = np.isfinite(out)
        idx = np.flatnonzero(ok)
        order = idx[np.argsort(key[idx], kind="stable")]      # ← 必须真的按 key 重排
        kv = key[order]
        cuts = np.flatnonzero(np.diff(kv)) + 1
        for grp in np.split(np.arange(order.size), cuts):
            rows = order[grp]
            seg = out[rows]
            out[rows] = seg - np.nanmean(seg)
    # 2) 当日截面回归掉市值分位
    if mode in ("sz", "ind_sz"):
        sz_pr = _ranks_by_date(sz, didx)
        ok2 = np.isfinite(out) & np.isfinite(sz_pr)
        if ok2.sum() > 100:
            x = sz_pr[ok2] - 0.5
            y = out[ok2]
            b = float(np.dot(x, y) / max(1e-12, np.dot(x, x)))
            out[ok2] = y - b * x
    return _ranks_by_date(out, didx)


def _fit_map(dec_cal, lab_cal, k_shrink=K_SHRINK):
    """标定段：每档的均值，向 0 收缩。"""
    mu = np.zeros(NDEC)
    for g in range(NDEC):
        m = (dec_cal == g) & np.isfinite(lab_cal)
        n = int(m.sum())
        mu[g] = (n * float(np.mean(lab_cal[m])) / (n + k_shrink)) if n else 0.0
    return mu


def _apply_map(dec_te, mu):
    out = np.zeros(len(dec_te))
    for g in range(NDEC):
        m = dec_te == g
        if m.any():
            out[m] = mu[g]
    return out


def _boot_diff(didx, diff, n_boot=600, block=3, seed=7):
    """按交易日期分块 bootstrap：对 mean(diff) 给 95% CI 与双侧 p。"""
    ud = np.unique(didx)
    nb = int(np.ceil(len(ud) / block))
    rng = np.random.default_rng(seed)
    idx_of = {d: np.flatnonzero(didx == d) for d in ud}
    means = np.empty(n_boot)
    for b in range(n_boot):
        pick = rng.integers(0, len(ud), size=nb)
        sel = np.concatenate([np.flatnonzero(didx == ud[p]) for p in pick]) if False else None
        sel = np.concatenate([idx_of[ud[p]] for p in pick])
        means[b] = float(np.mean(diff[sel]))
    lo, hi = float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))
    p = 2.0 * min(float((means >= 0).mean()), float((means <= 0).mean()))
    return lo, hi, float(min(1.0, p))


def _holm(pvals):
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    prev = 0.0
    for rank, i in enumerate(order):
        v = min(1.0, (m - rank) * pvals[i])
        prev = max(prev, v)
        adj[i] = prev
    return adj


# ---------------------------------------------------------------- 单档实验
def run_config(period, H, stride, variants=VARIANTS, seed=0, verbose=True, pg=None):
    td = TrendData(period)
    d = td.d
    T = int(d.T)
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    X, didx, jidx = P["X"], np.asarray(P["didx"]), np.asarray(P["jidx"])
    Xr = rank_transform(X, didx)
    y_cls = build_labels(td, didx, jidx, H)["L_q2"]
    Lg = np.asarray(d.Lg, dtype=np.float64)
    mkt = _mkt_index(Lg)
    anchors = [k for k in ANCHORS if k <= H]
    labs = _excess_labels(Lg, mkt, didx, jidx, anchors)
    size = _load_size(td, didx, jidx)
    ind = _load_industry(td)
    ind_row = ind[jidx] if ind is not None else np.zeros(len(jidx), dtype=np.int16)
    sz_row = size[didx, jidx] if size is not None else np.full(len(jidx), np.nan)

    valid = (y_cls >= 0) & np.isfinite(labs[anchors[-1]])
    if verbose:
        print("\n=== %s H=%d：面板 %d 行（可用 %d），锚点 %s，行业覆盖 %.0f%%、市值覆盖 %.0f%% ==="
              % (period, H, len(didx), int(valid.sum()), anchors,
                 100 * float((ind_row >= 0).mean()), 100 * float(np.isfinite(sz_row).mean())),
              flush=True)

    res = dict(period=period, H=H, stride=stride, anchors=anchors, folds=[], variants=list(variants))
    for fd in _folds(td, H, folds=3, stride=stride, min_hist=max(80, 2 * H)):
        tr = (didx + H <= fd["cal_start"]) & valid
        cal = (didx >= fd["cal_start"]) & (didx < fd["start"]) & valid
        te = (didx >= fd["start"]) & (didx < fd["end"]) & valid
        if tr.sum() < 12000 or cal.sum() < 3000 or te.sum() < 2000:
            print("  折%d 样本不足（%d/%d/%d）" % (fd["idx"], tr.sum(), cal.sum(), te.sum()), flush=True)
            continue
        _, p_cal = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[cal], seed=seed)
        _, p_te = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[te], seed=seed)
        def _col(p):
            a = np.asarray(p, dtype=float)
            return a[:, 1] if a.ndim == 2 and a.shape[1] > 1 else np.ravel(a)
        pr_cal = _ranks_by_date(_col(p_cal), didx[cal])
        pr_te = _ranks_by_date(_col(p_te), didx[te])

        f = dict(idx=int(fd["idx"]), n_tr=int(tr.sum()), n_cal=int(cal.sum()), n_te=int(te.sum()),
                 test=(str(d.dates[int(fd["start"])]), str(d.dates[int(fd["end"]) - 1])), var={})
        for var in variants:
            if var in ("neut", "ind") and size is None:
                continue
            if var == "raw":
                d_cal, d_te = _deciles(pr_cal), _deciles(pr_te)
            else:
                _mode = "ind" if var == "ind" else "ind_sz"
                n_cal_pr = _neutral_signal(pr_cal, didx[cal], ind_row[cal], sz_row[cal], _mode)
                n_te_pr = _neutral_signal(pr_te, didx[te], ind_row[te], sz_row[te], _mode)
                d_cal, d_te = _deciles(n_cal_pr), _deciles(n_te_pr)

            per_k, pred_path, act_path = {}, [], []
            for k in anchors:
                mu = _fit_map(d_cal, labs[k][cal])
                pk = _apply_map(d_te, mu)
                ak = labs[k][te]
                ok = np.isfinite(ak)
                per_k[k] = dict(mae_model=float(np.mean(np.abs(pk[ok] - ak[ok])) * 100),
                                mae_zero=float(np.mean(np.abs(ak[ok])) * 100),
                                pred=pk, act=ak, ok=ok)
                pred_path.append(pk)
                act_path.append(np.where(ok, ak, np.nan))
            P2 = np.column_stack(pred_path)
            A2 = np.column_stack(act_path)
            # 逐期路径 MAE（对锚点平均）
            mae_path_model = float(np.nanmean(np.abs(P2 - A2)) * 100)
            mae_path_zero = float(np.nanmean(np.abs(A2)) * 100)
            # 逐行路径相关（方差为 0 的行跳过）
            okr = np.isfinite(A2).all(axis=1)
            if okr.sum() > 100:
                Pm, Am = P2[okr], A2[okr]
                Pm = Pm - Pm.mean(axis=1, keepdims=True)
                Am = Am - Am.mean(axis=1, keepdims=True)
                num = (Pm * Am).sum(axis=1)
                den = np.sqrt((Pm ** 2).sum(axis=1) * (Am ** 2).sum(axis=1))
                rr = np.where(den > 1e-12, num / np.maximum(den, 1e-12), np.nan)
                path_corr = float(np.nanmean(rr))
            else:
                path_corr = float("nan")
            # 方向命中（终点）
            lastp = P2[:, -1]
            lasta = A2[:, -1]
            okl = np.isfinite(lasta) & (np.abs(lasta) > 1e-9)
            hit = float(np.mean(np.sign(lastp[okl]) == np.sign(lasta[okl]))) if okl.sum() else float("nan")
            # 配对块 bootstrap（逐期路径 MAE 的逐行差）
            rowdiff = np.nanmean(np.abs(P2 - A2), axis=1) - np.nanmean(np.abs(A2), axis=1)
            dd = didx[te]
            okl2 = np.isfinite(rowdiff)
            lo, hi, pv = _boot_diff(dd[okl2], rowdiff[okl2], seed=seed)
            deltas = {k: per_k[k]["mae_model"] - per_k[k]["mae_zero"] for k in anchors}
            f["var"][var] = dict(
                mae_path_model=mae_path_model, mae_path_zero=mae_path_zero,
                delta_path=mae_path_model - mae_path_zero,
                ci=[lo * 100, hi * 100], p=pv,
                per_k={str(k): dict(mae_model=per_k[k]["mae_model"],
                                    mae_zero=per_k[k]["mae_zero"],
                                    delta=deltas[k]) for k in anchors},
                sign_agree=int(sum(1 for k in anchors if deltas[k] < 0)),
                n_anchor=len(anchors),
                end_delta=deltas[anchors[-1]],
                path_corr=path_corr, hit=hit,
                ls_spread=float((np.mean(P2[okr, -1][_top(okr)]) - np.mean(P2[okr, -1][_bot(okr)])) * 100)
                if okr.sum() > 100 else float("nan"))
        res["folds"].append(f)
        if verbose:
            print("\n  ── %s H=%d 折 %d：训练 %d / 标定 %d / 测试 %d（%s~%s）"
                  % (period, H, f["idx"], f["n_tr"], f["n_cal"], f["n_te"],
                     f["test"][0], f["test"][1]), flush=True)
            for var, v in f["var"].items():
                print("     [%s] 逐期路径 MAE %.2f vs 零 %.2f（Δ %+0.2f）CI[%+.2f,%+.2f] p=%.3f"
                      "  终点Δ %+0.2f  同号 %d/%d  路径r %.3f  方向 %.0f%%"
                      % (var, v["mae_path_model"], v["mae_path_zero"], v["delta_path"],
                         v["ci"][0], v["ci"][1], v["p"], v["end_delta"],
                         v["sign_agree"], v["n_anchor"], v["path_corr"], v["hit"] * 100),
                      flush=True)
        if pg is not None:
            pg.tick(extra="（%s H=%d 折%d）" % (period, H, f["idx"]))
    return res


def _top(okr):
    n = okr.sum()
    return np.arange(n) < max(1, n // 10)


def _bot(okr):
    n = okr.sum()
    return np.arange(n) >= n - max(1, n // 10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--gears", default="", help="如 w13,w26,w52,d20,d60（覆盖 --all）")
    ap.add_argument("--folds", default="0,1,2")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    if a.gears:
        cfg = []
        for tok in a.gears.split(","):
            tok = tok.strip()
            if not tok:
                continue
            p, h = tok[0], int(tok[1:])
            cfg.append((p, h, 3 if p != "d" else 10))
    else:
        cfg = CFG if a.all else [(a.period, a.H, 3)]
    pg = Progress(total=len(cfg) * 3, label="进度")
    t0 = time.time()
    out = []
    for p, h, st in cfg:
        res = run_config(p, h, st, pg=pg)
        if res and res["folds"]:
            out.append(res)
    fp = a.out or os.path.join(ROOT, "data", "trend", "xs_path_v42.json")
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pg.finish("全部配置跑完")

    # ---- 收口：Holm 校正 + 逐折判据 ----
    print("\n" + "=" * 104)
    print("  V4.2 P0 判据：三折逐期路径 MAE 全优于零漂移 + CI 上界<0 + 终点不恶化 + 各锚点同号≥5/7 + Holm")
    print("=" * 104)
    keys, pvals = [], []
    for res in out:
        for var in res["variants"]:
            if not any(var in f["var"] for f in res["folds"]):
                continue
            keys.append((res["period"], res["H"], var))
            ps = [f["var"][var]["p"] for f in res["folds"] if var in f["var"]]
            pvals.append(float(np.median(ps)) if ps else 1.0)
    adj = _holm(np.array(pvals)) if pvals else np.array([])
    for i, (p, h, var) in enumerate(keys):
        res = [r for r in out if r["period"] == p and r["H"] == h][0]
        fs = [f["var"][var] for f in res["folds"] if var in f["var"]]
        n = len(fs)
        ok_pm = sum(1 for v in fs if v["delta_path"] < 0)
        ok_ci = sum(1 for v in fs if v["ci"][1] < 0)
        ok_ed = sum(1 for v in fs if v["end_delta"] <= 0.05)
        ok_sg = sum(1 for v in fs if v["sign_agree"] >= max(5, v["n_anchor"] - 2))
        passed = (n >= 2 and ok_pm == n and ok_ci == n and ok_ed == n and ok_sg == n and adj[i] < 0.05)
        print("  %s H=%-3d %-5s 逐期更优 %d/%d  CI上界<0 %d/%d  终点不恶化 %d/%d  同号达标 %d/%d"
              "  Holm p=%.4f  → %s"
              % (p, h, var, ok_pm, n, ok_ci, n, ok_ed, n, ok_sg, n, adj[i],
                 "✔通过" if passed else "不通过"))
    print("\n结果写入 %s（用时 %s）" % (fp, fmt_sec(time.time() - t0)))


if __name__ == "__main__":
    main()
