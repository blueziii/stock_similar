# -*- coding: utf-8 -*-
"""V4.2 P3：**中性化后仍显著的唯一一折（周线折 2）到底是信号还是折内偶然？**

背景：V4.2-P0 里原始分数三折全过，但行业+市值中性化后只剩周线折 2 通过（Δ=−0.30pp, p=0.000）。
用户要求把这一例外拆开看，不能直接当成个股 alpha：

  1. 改善是否集中在少数**行业**？
  2. 是否由**小市值**股票贡献？
  3. 是否集中在**某一段行情**？
  4. 是否由**少数股票 / 极端收益**贡献？
  5. 换**行业/市值中性化方式**后是否仍然存在？

做法：固定 `w H=26` 的第 2 折（测试段 2024-02-08 ~ 2025-04-03），复现 raw / 中性化两种口径的 ΔMAE，
然后逐项拆解，并跑 6 种中性化变体（raw / 仅行业 / 仅市值 / 行业+市值 / 二级行业+市值 / 行业-市值 5×5 双排序）。

用法：
    python scripts/probe_neut_v42.py
"""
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
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from eval_xs_path_v42 import (_ranks_by_date, _deciles, _fit_map, _apply_map,  # noqa: E402
                              _boot_diff, _load_size, _mkt_index, _excess_labels)

PERIOD, H, STRIDE, FOLD_IDX = "w", 26, 3, 2
NDEC = 10


def _neut_pr(pr, didx, ind, sz, mode):
    """把当日截面百分位按指定方式中性化，再重排成百分位。"""
    out = pr.copy()
    ok = np.isfinite(pr)
    if mode in ("ind", "ind_sz", "ind2_sz"):
        key = didx.astype(np.int64) * 10000 + (ind + 1)
        idx = np.flatnonzero(ok)
        order = idx[np.argsort(key[idx], kind="stable")]
        kv = key[order]
        cuts = np.flatnonzero(np.diff(kv)) + 1
        for grp in np.split(np.arange(order.size), cuts):
            rows = order[grp]
            seg = out[rows]
            out[rows] = seg - (np.nanmean(seg) if seg.size >= 3 else np.nanmean(seg))
    if mode in ("sz", "ind_sz", "ind2_sz"):
        sz_pr = _ranks_by_date(sz, didx)
        ok2 = ok & np.isfinite(sz_pr)
        if ok2.sum() > 100:
            x = sz_pr[ok2] - 0.5
            y = out[ok2]
            b = float(np.dot(x, y) / max(1e-12, np.dot(x, x)))
            out[ok2] = y - b * x
    return _ranks_by_date(out, didx)


def _dec_2d(pr, didx, ind, sz):
    """行业 × 市值五分组内的双重排序（每个格子内部再排 10 档）。"""
    sz_pr = _ranks_by_date(sz, didx)
    q = np.full(len(sz_pr), -1, dtype=np.int8)
    ok = np.isfinite(sz_pr)
    for dt in np.unique(didx):
        m = (didx == dt) & ok
        if m.sum() < 20:
            continue
        v = sz_pr[m]
        qq = np.clip((np.argsort(np.argsort(v, kind="stable")) * 5 // max(1, v.size)), 0, 4)
        q[np.flatnonzero(m)[np.argsort(np.argsort(v, kind="stable"))]] = qq.astype(np.int8)
    key = didx.astype(np.int64) * 100000 + (ind + 1).astype(np.int64) * 10 + (q + 1)
    out = np.full(len(pr), np.nan)
    v = pr
    oki = np.isfinite(v) & (q >= 0)
    idx = np.flatnonzero(oki)
    order = idx[np.argsort(key[idx], kind="stable")]
    kv = key[order]
    cuts = np.flatnonzero(np.diff(kv)) + 1
    for grp in np.split(np.arange(order.size), cuts):
        rows = order[grp]
        out[rows] = _ranks_by_date(np.full(1, 0.0), np.zeros(1)) if False else None
        seg = v[rows]
        pr_local = _pct(seg)
        out[rows] = pr_local
    return _deciles(out)


def _pct(x):
    o = np.full(len(x), np.nan)
    ok = np.isfinite(x)
    if ok.sum() < 2:
        return o
    v = x[ok]
    o[ok] = np.argsort(np.argsort(v, kind="stable"), kind="stable") / (len(v) - 1)
    return o


def main():
    td = TrendData(PERIOD)
    d = td.d
    T = int(d.T)
    P = load_or_build_panel(td, H, STRIDE, 80, verbose=False, require_label=False)
    X, didx, jidx = P["X"], np.asarray(P["didx"]), np.asarray(P["jidx"])
    Xr = rank_transform(X, didx)
    y_cls = build_labels(td, didx, jidx, H)["L_q2"]
    Lg = np.asarray(d.Lg, dtype=np.float64)
    mkt = _mkt_index(Lg)
    anchors = [k for k in (1, 2, 3, 5, 8, 13, 20, 26) if k <= H]
    labs = _excess_labels(Lg, mkt, didx, jidx, anchors)
    size = _load_size(td, didx, jidx)
    ind = np.zeros(len(jidx), dtype=np.int16)
    ind2 = np.zeros(len(jidx), dtype=np.int16)
    fpi = os.path.join(ROOT, "data", "industry.json")
    if os.path.exists(fpi):
        j = json.load(open(fpi, encoding="utf-8")).get("map") or {}
        sw1 = sorted({v.get("sw1") for v in j.values() if isinstance(v, dict) and v.get("sw1")})
        sw2 = sorted({v.get("sw2") for v in j.values() if isinstance(v, dict) and v.get("sw2")})
        i1 = {s: i for i, s in enumerate(sw1)}
        i2 = {s: i for i, s in enumerate(sw2)}
        for n, c in enumerate(d.codes):
            v = j.get(str(c)) or {}
            ind[n] = i1.get(v.get("sw1"), -1)
            ind2[n] = i2.get(v.get("sw2"), -1)
    ind_row, ind2_row = ind[jidx], ind2[jidx]
    sz_row = size[didx, jidx]
    valid = (y_cls >= 0) & np.isfinite(labs[anchors[-1]])

    fl = [f for f in _folds(td, H, folds=3, stride=STRIDE, min_hist=max(80, 2 * H))
          if int(f["idx"]) == FOLD_IDX]
    if not fl:
        print("找不到折 %d" % FOLD_IDX)
        return 1
    fd = fl[0]
    tr = (didx + H <= fd["cal_start"]) & valid
    cal = (didx >= fd["cal_start"]) & (didx < fd["start"]) & valid
    te = (didx >= fd["start"]) & (didx < fd["end"]) & valid
    print("折 %d：训练 %d / 标定 %d / 测试 %d（%s ~ %s）"
          % (FOLD_IDX, tr.sum(), cal.sum(), te.sum(),
             d.dates[int(fd["start"])], d.dates[int(fd["end"]) - 1]), flush=True)

    _, p_cal = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[cal], seed=0)
    _, p_te = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[te], seed=0)
    pc = np.asarray(p_cal, float)
    pt = np.asarray(p_te, float)
    pc = pc[:, 1] if pc.ndim == 2 and pc.shape[1] > 1 else pc.ravel()
    pt = pt[:, 1] if pt.ndim == 2 and pt.shape[1] > 1 else pt.ravel()
    pr_cal = _ranks_by_date(pc, didx[cal])
    pr_te = _ranks_by_date(pt, didx[te])

    te_didx = didx[te]
    te_lab = labs[H][te]
    te_j = jidx[te]
    te_ind = ind_row[te]
    te_ind2 = ind2_row[te]
    te_sz = sz_row[te]
    okl = np.isfinite(te_lab)

    def evaluate(dec_cal, dec_te):
        mu = _fit_map(dec_cal, labs[H][cal])
        pred = _apply_map(dec_te, mu)
        err_m = np.abs(pred - te_lab)
        err_z = np.abs(te_lab)
        d0 = err_m - err_z
        lo, hi, p = _boot_diff(te_didx[okl], d0[okl], seed=0)
        return dict(delta=float(np.mean(d0[okl]) * 100), lo=lo * 100, hi=hi * 100, p=p,
                    pred=pred, d0=d0)

    variants = {}
    variants["raw"] = evaluate(_deciles(pr_cal), _deciles(pr_te))
    for mode, tag in (("ind", "仅行业"), ("sz", "仅市值"), ("ind_sz", "行业+市值")):
        n_cal = _neut_pr(pr_cal, didx[cal], ind_row[cal], sz_row[cal], mode)
        n_te = _neut_pr(pr_te, didx[te], ind_row[te], sz_row[te], mode)
        variants[mode] = evaluate(_deciles(n_cal), _deciles(n_te))
    n_cal2 = _neut_pr(pr_cal, didx[cal], ind2_row[cal], sz_row[cal], "ind2_sz")
    n_te2 = _neut_pr(pr_te, didx[te], ind2_row[te], sz_row[te], "ind2_sz")
    variants["ind2_sz"] = evaluate(_deciles(n_cal2), _deciles(n_te2))
    variants["2d"] = evaluate(_dec_2d(pr_cal, didx[cal], ind_row[cal], sz_row[cal]),
                              _dec_2d(pr_te, didx[te], ind_row[te], sz_row[te]))

    print("\n【1】六种口径的 ΔMAE（负=比零漂移更准，单位 pp）")
    print("     %-10s %8s %10s %8s" % ("口径", "ΔMAE", "95%CI", "p"))
    for k, tag in (("raw", "raw"), ("ind", "仅行业"), ("sz", "仅市值"),
                   ("ind_sz", "行业+市值"), ("ind2_sz", "二级行业+市值"), ("2d", "行业×市值5x5")):
        v = variants[k]
        print("     %-10s %+8.2f  [%+.2f,%+.2f] %8.3f"
              % (tag, v["delta"], v["lo"], v["hi"], v["p"]), flush=True)

    # 以"行业+市值"为主口径做拆解
    base = variants["ind_sz"]
    d0, pred = base["d0"], base["pred"]

    print("\n【2】按行业拆解（ΔMAE 负=更好；只列样本≥2000 的行业）")
    rows = []
    for gi in np.unique(te_ind):
        m = (te_ind == gi) & okl
        if m.sum() < 2000:
            continue
        rows.append((int(gi), int(m.sum()), float(np.mean(d0[m]) * 100)))
    rows.sort(key=lambda x: x[2])
    for gi, n, dd in rows:
        print("     行业#%-3d n=%7d  ΔMAE %+7.2f" % (gi, n, dd), flush=True)
    # 去掉贡献最大的那个行业再看
    if rows:
        m_worst = (te_ind == rows[0][0]) & okl
        keep = (~m_worst) & okl
        if keep.sum() > 5000:
            lo2, hi2, p2 = _boot_diff(te_didx[keep], d0[keep], seed=0)
            print("     去掉最差行业 #%d 后：ΔMAE %+0.2f  CI[%+.2f,%+.2f] p=%.3f"
                  % (rows[0][0], float(np.mean(d0[keep]) * 100), lo2 * 100, hi2 * 100, p2),
                  flush=True)
        m_best = (te_ind == rows[-1][0]) & okl
        keep2 = (~m_best) & okl
        if keep2.sum() > 5000:
            lo3, hi3, p3 = _boot_diff(te_didx[keep2], d0[keep2], seed=0)
            print("     去掉最好行业 #%d 后：ΔMAE %+0.2f  CI[%+.2f,%+.2f] p=%.3f"
                  % (rows[-1][0], float(np.mean(d0[keep2]) * 100), lo3 * 100, hi3 * 100, p3),
                  flush=True)

    print("\n【3】按市值五分位拆解")
    szr = _ranks_by_date(te_sz, te_didx)
    for q in range(5):
        m = okl & (szr >= q / 5) & (szr < (q + 1) / 5 if q < 4 else szr <= 1.0)
        if m.sum() < 1000:
            continue
        print("     市值第 %d 档 n=%7d  ΔMAE %+7.2f" % (q + 1, int(m.sum()),
                                                      float(np.mean(d0[m]) * 100)), flush=True)

    print("\n【4】按时间拆解（测试段按日期三等分）")
    ud = np.unique(te_didx)
    for i, part in enumerate(np.array_split(ud, 3), 1):
        m = okl & np.isin(te_didx, part)
        if m.sum() < 500:
            continue
        print("     第 %d 段 %s~%s n=%6d  ΔMAE %+7.2f"
              % (i, part[0], part[-1], int(m.sum()), float(np.mean(d0[m]) * 100)), flush=True)

    print("\n【5】极端值敏感性")
    for q in (0.99, 0.95):
        thr = np.nanquantile(np.abs(te_lab[okl]), q)
        keep = okl & (np.abs(te_lab) <= thr)
        if keep.sum() > 5000:
            lo4, hi4, p4 = _boot_diff(te_didx[keep], d0[keep], seed=0)
            print("     截尾 |超额|≤P%d（保留 %.1f%% 行）：ΔMAE %+0.2f  CI[%+.2f,%+.2f] p=%.3f"
                  % (int(q * 100), 100 * keep.sum() / max(1, okl.sum()),
                     float(np.mean(d0[keep]) * 100), lo4 * 100, hi4 * 100, p4), flush=True)
    # 去掉贡献最集中的 1% 行（按 |d0| 排序）
    kk = int(0.01 * okl.sum())
    if kk > 100:
        idx_ok = np.flatnonzero(okl)
        top = idx_ok[np.argsort(-np.abs(d0[idx_ok]))[:kk]]
        keep = okl.copy()
        keep[top] = False
        lo5, hi5, p5 = _boot_diff(te_didx[keep], d0[keep], seed=0)
        print("     去掉 |误差差| 最大的 1%%（%d 行）：ΔMAE %+0.2f  CI[%+.2f,%+.2f] p=%.3f"
              % (kk, float(np.mean(d0[keep]) * 100), lo5 * 100, hi5 * 100, p5), flush=True)

    print("\n【6】股票层面集中度：Δ 是否由少数股票贡献")
    contrib = {}
    for j in np.unique(te_j[okl]):
        m = okl & (te_j == j)
        if m.sum() >= 5:
            contrib[int(j)] = float(np.sum(d0[m]))
    if contrib:
        vals = np.array(sorted(contrib.values()))
        tot = vals.sum()
        print("     有贡献的股票 %d 只；误差差总和 %.1f（pp·行）" % (vals.size, tot), flush=True)
        print("     贡献最正（拖后腿）的 5 只占比 %.0f%%；最负（帮最多）的 5 只占比 %.0f%%"
              % (100 * vals[-5:].sum() / tot if tot else 0,
                 100 * vals[:5].sum() / tot if tot else 0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
