# -*- coding: utf-8 -*-
"""P1 优先任务：**中性化归因，三折全做**（含折 1 / 折 3 的独立复现）。

V4.2-P3 只做了折 2。用户要求把同一套归因**在折 1 和折 3 上独立再做一遍**，
并补上"行业逐个剔除"。一次跑完，全部按时间顺序切分 + H 期 purge + 日期块 bootstrap + Holm。

每个折输出：
  1. 六种口径的 ΔMAE（raw / 仅行业 / 仅市值 / 行业+市值 / 二级行业+市值 / 行业×市值5×5）；
  2. **行业逐个剔除**：把每个行业单独去掉后 ΔMAE 还剩多少（判断是不是靠某一两个行业）；
  3. 折内三等分时间段；
  4. 个股集中度（贡献最大 1% 股票占比 + 去掉后是否仍成立）；
  5. 极端样本（截尾 P99/P95）。

用法：
    python scripts/audit_neut_allfolds.py                 # w H=26
    python scripts/audit_neut_allfolds.py --period d --H 20
"""
import argparse
import json
import os
import sys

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
from trend.validate import fit_predict  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from eval_xs_path_v42 import (_ranks_by_date, _deciles, _fit_map, _apply_map,  # noqa: E402
                              _boot_diff, _holm, _load_size, _load_industry,
                              _mkt_index, _excess_labels, _neutral_signal)

NDEC = 10
VARIANTS = (("raw", None), ("ind", "ind"), ("sz", "sz"),
            ("ind_sz", "ind_sz"), ("2d", "2d"))


def _pct(x):
    o = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return o
    v = x[ok]
    o[ok] = np.argsort(np.argsort(v, kind="stable"), kind="stable") / (len(v) - 1)
    return o


def _dec_2d(pr, didx, ind, sz):
    """行业 × 市值五分组内双重排序（每格内部再排 10 档）。"""
    sz_pr = _ranks_by_date(sz, didx)
    q = np.full(len(sz_pr), -1, dtype=np.int8)
    ok = np.isfinite(sz_pr)
    for dt in np.unique(didx):
        m = (didx == dt) & ok
        if m.sum() < 20:
            continue
        idx = np.flatnonzero(m)
        v = sz_pr[idx]
        o = np.argsort(np.argsort(v, kind="stable"), kind="stable")
        q[idx] = np.clip(o * 5 // max(1, v.size), 0, 4).astype(np.int8)
    key = didx.astype(np.int64) * 100000 + (ind + 1).astype(np.int64) * 10 + (q + 1)
    out = np.full(len(pr), np.nan)
    idx = np.flatnonzero(np.isfinite(pr) & (q >= 0))
    order = idx[np.argsort(key[idx], kind="stable")]
    kv = key[order]
    cuts = np.flatnonzero(np.diff(kv)) + 1
    for grp in np.split(np.arange(order.size), cuts):
        rows = order[grp]
        out[rows] = _pct(pr[rows])
    return _deciles(out)


def run(period="w", H=26, stride=3, seed=0, verbose=True, pg=None):
    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    X, didx, jidx = P["X"], np.asarray(P["didx"]), np.asarray(P["jidx"])
    Xr = rank_transform(X, didx)
    y_cls = build_labels(td, didx, jidx, H)["L_q2"]
    Lg = np.asarray(d.Lg, dtype=np.float64)
    mkt = _mkt_index(Lg)
    lab = _excess_labels(Lg, mkt, didx, jidx, [H])[H]
    size = _load_size(td, didx, jidx)
    ind = _load_industry(td)
    ind_row = ind[jidx] if ind is not None else np.zeros(len(jidx), dtype=np.int16)
    sz_row = size[didx, jidx] if size is not None else np.full(len(jidx), np.nan)
    # 二级行业
    ind2_row = ind_row
    fpi = os.path.join(ROOT, "data", "industry.json")
    if os.path.exists(fpi):
        mp = json.load(open(fpi, encoding="utf-8")).get("map") or {}
        names2 = sorted({v.get("sw2") for v in mp.values() if isinstance(v, dict) and v.get("sw2")})
        i2 = {s: i for i, s in enumerate(names2)}
        tmp = np.array([i2.get((mp.get(str(c)) or {}).get("sw2"), -1) for c in d.codes])
        ind2_row = tmp[jidx]
    valid = (y_cls >= 0) & np.isfinite(lab)

    out = dict(period=period, H=H, stride=stride, folds=[])
    for fd in _folds(td, H, folds=3, stride=stride, min_hist=max(80, 2 * H)):
        tr = (didx + H <= fd["cal_start"]) & valid
        cal = (didx >= fd["cal_start"]) & (didx < fd["start"]) & valid
        te = (didx >= fd["start"]) & (didx < fd["end"]) & valid
        if tr.sum() < 12000 or cal.sum() < 3000 or te.sum() < 2000:
            continue
        _, p_cal = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[cal], seed=seed)
        _, p_te = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[te], seed=seed)
        col = lambda p: (np.asarray(p, float)[:, 1] if np.asarray(p).ndim == 2
                         and np.asarray(p).shape[1] > 1 else np.ravel(np.asarray(p, float)))
        pr_cal = _ranks_by_date(col(p_cal), didx[cal])
        pr_te = _ranks_by_date(col(p_te), didx[te])
        te_rows = np.flatnonzero(te)
        okl = np.isfinite(lab[te_rows])
        te_lab = lab[te_rows]
        te_d = didx[te_rows]
        te_ind = ind_row[te_rows]
        te_j = jidx[te_rows]

        res = dict(idx=int(fd["idx"]), n_cal=int(cal.sum()), n_te=int(te.sum()),
                   test=(str(d.dates[int(fd["start"])]), str(d.dates[int(fd["end"]) - 1])),
                   variants={}, loo={}, periods=[], conc={}, wins={})

        def evaluate(d_cal, d_te, mask=None):
            mu = _fit_map(d_cal, lab[cal])
            pred = _apply_map(d_te, mu)
            diff = np.abs(pred - te_lab) - np.abs(te_lab)
            m = okl if mask is None else (okl & mask)
            lo, hi, p = _boot_diff(te_d[m], diff[m], seed=seed)
            return dict(delta=float(np.mean(diff[m]) * 100), lo=lo * 100, hi=hi * 100, p=p,
                        n=int(m.sum()), diff=diff)

        decs = {}
        decs["raw"] = (_deciles(pr_cal), _deciles(pr_te))
        for tag, mode in (("ind", "ind"), ("sz", "sz"), ("ind_sz", "ind_sz")):
            nc = _neutral_signal(pr_cal, didx[cal], ind_row[cal], sz_row[cal], mode)
            nt = _neutral_signal(pr_te, didx[te], ind_row[te], sz_row[te], mode)
            decs[tag] = (_deciles(nc), _deciles(nt))
        nc2 = _neutral_signal(pr_cal, didx[cal], ind2_row[cal], sz_row[cal], "ind_sz")
        nt2 = _neutral_signal(pr_te, didx[te], ind2_row[te], sz_row[te], "ind_sz")
        decs["2d"] = (_dec_2d(pr_cal, didx[cal], ind_row[cal], sz_row[cal]),
                      _dec_2d(pr_te, didx[te], ind_row[te], sz_row[te]))
        decs["ind2_sz"] = (_deciles(nc2), _deciles(nt2))

        for tag, _m in VARIANTS + (("ind2_sz", None),):
            v = evaluate(*decs[tag])
            res["variants"][tag] = {k: v[k] for k in ("delta", "lo", "hi", "p", "n")}

        # ---- 行业逐个剔除（用"仅行业"口径，它是折 2 里最强的一档）----
        base = decs["ind"]
        v_ind = evaluate(*base)
        d0 = v_ind["diff"]
        inds = [gi for gi in np.unique(te_ind[okl])
                if int(np.sum(okl & (te_ind == gi))) >= 1000]
        loo = {}
        for gi in inds:
            keep = okl & (te_ind != gi)
            if keep.sum() < 5000:
                continue
            lo, hi, p = _boot_diff(te_d[keep], d0[keep], seed=seed)
            loo[int(gi)] = dict(delta=float(np.mean(d0[keep]) * 100), lo=lo * 100, hi=hi * 100,
                                p=p, n=int(keep.sum()),
                                n_ind=int(np.sum(okl & (te_ind == gi))))
        res["loo"] = loo
        # 有多少个行业"单独剔除后效应消失"（Δ 不再显著为负）
        res["loo_breaks"] = int(sum(1 for v in loo.values() if not (v["hi"] < 0)))

        # ---- 折内三等分时间段 ----
        ud = np.unique(te_d[okl])
        for pi, part in enumerate(np.array_split(ud, 3), 1):
            m = okl & np.isin(te_d, part)
            if m.sum() < 500:
                continue
            lo, hi, p = _boot_diff(te_d[m], d0[m], seed=seed)
            res["periods"].append(dict(part=pi, span=(str(part[0]), str(part[-1])),
                                       delta=float(np.mean(d0[m]) * 100), lo=lo * 100,
                                       hi=hi * 100, p=p, n=int(m.sum())))

        # ---- 个股集中度 ----
        per = {}
        for j in np.unique(te_j[okl]):
            m = okl & (te_j == j)
            if m.sum() >= 5:
                per[int(j)] = float(np.sum(d0[m]))
        if per:
            vals = np.array(sorted(per.values()))
            tot = float(vals.sum())
            k1 = max(1, int(0.01 * vals.size))
            res["conc"] = dict(n_stocks=int(vals.size),
                               top1_share=float(100 * vals[:k1].sum() / tot) if tot else None,
                               bottom1_share=float(100 * vals[-k1:].sum() / tot) if tot else None,
                               total=float(tot))
            # 去掉贡献最大的 1% 股票
            worst = [j for j, _ in sorted(per.items(), key=lambda x: x[1])[:k1]]
            keep = okl & ~np.isin(te_j, worst)
            if keep.sum() > 5000:
                lo, hi, p = _boot_diff(te_d[keep], d0[keep], seed=seed)
                res["conc"]["delta_drop_worst1pct"] = float(np.mean(d0[keep]) * 100)
                res["conc"]["p_drop_worst1pct"] = p

        # ---- 极端样本 ----
        for q in (0.99, 0.95):
            thr = np.nanquantile(np.abs(te_lab[okl]), q)
            keep = okl & (np.abs(te_lab) <= thr)
            if keep.sum() > 5000:
                lo, hi, p = _boot_diff(te_d[keep], d0[keep], seed=seed)
                res["wins"]["p%d" % int(q * 100)] = dict(
                    delta=float(np.mean(d0[keep]) * 100), lo=lo * 100, hi=hi * 100, p=p,
                    n=int(keep.sum()))

        out["folds"].append(res)
        if verbose:
            print("\n  ── 折 %d（%s~%s）测试 %d 行" % (res["idx"], res["test"][0], res["test"][1],
                                                  res["n_te"]), flush=True)
            print("     %-8s %8s %18s %8s" % ("口径", "ΔMAE", "95%CI", "p"))
            for tag in ("raw", "ind", "sz", "ind_sz", "ind2_sz", "2d"):
                v = res["variants"][tag]
                print("     %-8s %+8.2f [%+.2f,%+.2f] %8.3f"
                      % (tag, v["delta"], v["lo"], v["hi"], v["p"]), flush=True)
            print("     仅行业口径：逐行业剔除 %d 个，其中「剔除后效应不再显著」 %d 个"
                  % (len(loo), res["loo_breaks"]), flush=True)
            print("     折内三段：" + "  ".join("%+.2f(p=%.2f)" % (x["delta"], x["p"])
                                              for x in res["periods"]), flush=True)
            c = res["conc"]
            if c:
                print("     个股：%d 只，最帮 1%% 占 %.1f%%、最拖 1%% 占 %.1f%%；去掉最拖 1%% 后 Δ %+.2f%%（p=%.3f）"
                      % (c["n_stocks"], c.get("bottom1_share") or 0, c.get("top1_share") or 0,
                         c.get("delta_drop_worst1pct", float("nan")),
                         c.get("p_drop_worst1pct", float("nan"))), flush=True)
            print("     截尾：" + "  ".join("P%s %+.2f" % (k[1:], v["delta"])
                                            for k, v in res["wins"].items()), flush=True)
        if pg is not None:
            pg.tick(extra="（%s H=%d 折%d）" % (period, H, res["idx"]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    pg = Progress(total=3, label="进度")
    t0 = time0 = __import__("time").time()
    out = run(a.period, a.H, 3 if a.period != "d" else 10, pg=pg)
    fp = a.out or os.path.join(ROOT, "data", "trend", "audit_neut_allfolds.json")
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pg.finish("三折归因跑完")

    print("\n" + "=" * 96)
    print("  三折对照：哪些口径在**每一折**都显著改善（Holm 校正前）")
    print("=" * 96)
    tags = ("raw", "ind", "sz", "ind_sz", "ind2_sz", "2d")
    pv = {t: float(np.median([f["variants"][t]["p"] for f in out["folds"]])) for t in tags}
    adj = _holm(np.array([pv[t] for t in tags]))
    print("  %-8s %s" % ("口径", "各折 Δ（pp）".ljust(30) + "全折改善  全折显著  Holm p"))
    for i, t in enumerate(tags):
        ds = [f["variants"][t]["delta"] for f in out["folds"]]
        sig = [f["variants"][t]["hi"] < 0 for f in out["folds"]]
        n = len(out["folds"])
        print("  %-8s %s  %d/%d      %d/%d     %.4f  %s"
              % (t, "  ".join("%+.2f" % x for x in ds).ljust(30),
                 sum(1 for x in ds if x < 0), n, sum(sig), n, adj[i],
                 "✔" if (sum(1 for x in ds if x < 0) == n and sum(sig) == n and adj[i] < 0.05)
                 else ""))
    print("\n结果写入 %s（用时 %s）" % (fp, fmt_sec(__import__("time").time() - t0)))


if __name__ == "__main__":
    main()
