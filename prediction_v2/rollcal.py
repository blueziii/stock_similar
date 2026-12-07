# -*- coding: utf-8 -*-
"""V2.5 P2：滚动区间校准（walk-forward），替代「在拟合段找一个固定系数」。

问题：V2.4 的固定系数 f 在拟合段能打到 80%，到验收段就漂（88.9% / 74.6% / 71.4%），
原因是实际波动水平在不同时段变化（regime shift）。既然分布时变，就不该用一个常数。

做法（每个预测时点 t 只用到 t **之前**已经发生的真实误差）：
    f_t = 过去 m 个时点里 |实际 − 中心| / 半宽 的 80% 分位
    区间 = 中心 ± f_t · 半宽
然后与「原始区间」「固定系数区间」在测试段比 Winkler 区间分数。

三段纪律（用户要求）：
    训练段（前 50%）：只用来拟合固定系数 f 与滚动参数 m
    验证段（中 25%）：选择版本（原始 / 固定 / 滚动）
    测试段（后 25%）：锁定，只出一次最终数字，不参与任何选择

用法：
    python -m prediction_v2.rollcal
"""
import os
import sys
import glob
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from prediction_v2.schema import read_jsonl  # noqa: E402

PRED_DIR = os.path.join(ROOT, "data", "predictions")
OUT = os.path.join(ROOT, "data", "rollcal_v2.json")
TARGET_COV = 0.80
ALPHA = 0.2
MS = (2, 3, 4, 6)          # 滚动窗口可选的时点个数（在训练段选）


def _f(x):
    try:
        v = float(x)
        return v if np.isfinite(v) else np.nan
    except (TypeError, ValueError):
        return np.nan


def load(path):
    recs = [r for r in read_jsonl(path) if r.actual_return is not None]
    if len(recs) < 150:
        return None
    dates = np.array([r.as_of for r in recs])
    cen = np.array([_f(r.predicted_return) for r in recs])
    lo = np.array([_f(r.quantiles.get("p10")) for r in recs])
    hi = np.array([_f(r.quantiles.get("p90")) for r in recs])
    act = np.array([_f(r.actual_return) for r in recs])
    return dict(path=os.path.basename(path), n=len(recs), dates=dates,
                cen=cen, lo=lo, hi=hi, act=act)


def winkler(lo, hi, a, alpha=ALPHA):
    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(a)
    if not ok.any():
        return np.nan
    lo, hi, a = lo[ok], hi[ok], a[ok]
    return float(np.mean((hi - lo) + (2 / alpha) * np.maximum(lo - a, 0)
                         + (2 / alpha) * np.maximum(a - hi, 0)))


def cov(lo, hi, a):
    ok = np.isfinite(lo) & np.isfinite(hi) & np.isfinite(a)
    return float(np.mean((a[ok] >= lo[ok]) & (a[ok] <= hi[ok])) * 100) if ok.any() else np.nan


def split3(dates, frac=(0.5, 0.25, 0.25)):
    ds = sorted(set(dates.tolist()))
    n = len(ds)
    k1 = max(3, int(round(n * frac[0])))
    k2 = max(k1 + 2, int(round(n * (frac[0] + frac[1]))))
    tr, va, te = set(ds[:k1]), set(ds[k1:k2]), set(ds[k2:])
    m = lambda S: np.isin(dates, list(S))
    return m(tr), m(va), m(te), sorted(tr), sorted(va), sorted(te)


def fit_fixed(cen, lo, hi, act, grid=np.arange(0.4, 3.01, 0.05)):
    """固定系数：在给定样本上把覆盖率打到 80%。"""
    best, bd = 1.0, 9.9
    for f in grid:
        c = cov(cen + f * (lo - cen), cen + f * (hi - cen), act)
        if np.isfinite(c) and abs(c - TARGET_COV * 100) < bd:
            best, bd = float(f), abs(c - TARGET_COV * 100)
    return best


def rolling_f(dates, cen, lo, hi, act, upto_date, m):
    """只用早于 upto_date 的时点估 f：取最近 m 个时点的 |误差|/半宽 的 80% 分位。"""
    ds = sorted(set(dates.tolist()))
    past = [d for d in ds if d < upto_date]
    if not past:
        return np.nan
    use = set(past[-m:])
    sel = np.isin(dates, list(use))
    ok = sel & np.isfinite(cen) & np.isfinite(lo) & np.isfinite(hi) & np.isfinite(act)
    if ok.sum() < 20:
        return np.nan
    half = (hi[ok] - lo[ok]) / 2.0
    good = half > 1e-6
    if good.sum() < 20:
        return np.nan
    ratio = np.abs(act[ok][good] - cen[ok][good]) / half[good]
    f = float(np.percentile(np.clip(ratio, 0.05, 20.0), TARGET_COV * 100))
    return float(np.clip(f, 0.3, 4.0))


def apply_rolling(d, m):
    """对每个时点用该时点之前的误差估 f（时点内共享同一个 f）。"""
    fmap = {}
    for dt in sorted(set(d["dates"].tolist())):
        f = rolling_f(d["dates"], d["cen"], d["lo"], d["hi"], d["act"], dt, m)
        fmap[dt] = f
    fvec = np.array([fmap[x] for x in d["dates"]], dtype=float)
    lo = d["cen"] + fvec * (d["lo"] - d["cen"])
    hi = d["cen"] + fvec * (d["hi"] - d["cen"])
    return lo, hi, fvec


def run_file(path, verbose=True):
    d = load(path)
    if d is None:
        return None
    tr, va, te, dt_tr, dt_va, dt_te = split3(d["dates"])
    f_fix = fit_fixed(d["cen"][tr], d["lo"][tr], d["hi"][tr], d["act"][tr])

    # 在训练段里选滚动窗口 m（只用训练段，不碰验证/测试）
    best_m, best_is = MS[0], np.inf
    for m in MS:
        lo_r, hi_r, _ = apply_rolling(d, m)
        s = winkler(lo_r[tr], hi_r[tr], d["act"][tr])
        if np.isfinite(s) and s < best_is:
            best_m, best_is = m, s

    lo_f = d["cen"] + f_fix * (d["lo"] - d["cen"])
    hi_f = d["cen"] + f_fix * (d["hi"] - d["cen"])
    lo_r, hi_r, fvec = apply_rolling(d, best_m)

    if verbose:
        print(f"\n=== {d['path']}  n={d['n']}  训练 {tr.sum()} / 验证 {va.sum()} / 测试 {te.sum()}"
              f"（{len(dt_tr)}/{len(dt_va)}/{len(dt_te)} 个时点）===")
        print(f"固定系数 f={f_fix:.2f}（训练段拟合）　滚动窗口 m={best_m}（训练段选择）")
        print(f"{'段':<6}{'版本':<8}{'Winkler':>9}{'覆盖':>8}{'宽度':>8}{'平均 f':>8}")
    res = dict(n=d["n"], f_fixed=f_fix, m=best_m,
               segments={"val": dt_va, "test": dt_te}, rows={})
    for seg_name, seg in (("训练", tr), ("验证", va), ("测试", te)):
        for ver, (l_, h_) in (("原始", (d["lo"], d["hi"])),
                              ("固定", (lo_f, hi_f)),
                              ("滚动", (lo_r, hi_r))):
            w = winkler(l_[seg], h_[seg], d["act"][seg])
            c = cov(l_[seg], h_[seg], d["act"][seg])
            wd = float(np.nanmean(h_[seg] - l_[seg]))
            favg = float(np.nanmean(fvec[seg])) if ver == "滚动" else (f_fix if ver == "固定" else 1.0)
            res["rows"]["%s|%s" % (seg_name, ver)] = dict(winkler=w, cov=c, width=wd, f=favg)
            if verbose:
                print(f"{seg_name:<6}{ver:<8}{w:>9.1f}{c:>7.1f}%{wd:>8.1f}{favg:>8.2f}")
    # 验证段选择版本（只按验证段的 Winkler）
    cand = {v: res["rows"]["验证|%s" % v]["winkler"] for v in ("原始", "固定", "滚动")}
    pick = min((k for k in cand if np.isfinite(cand[k])), key=lambda k: cand[k], default="原始")
    res["picked_on_val"] = pick
    res["test_winkler"] = res["rows"].get("测试|%s" % pick, {}).get("winkler")
    if verbose:
        print(f"验证段挑选：{pick}　→　测试段 Winkler {res['test_winkler']:.1f}"
              f"（覆盖 {res['rows']['测试|%s' % pick]['cov']:.1f}%）")
    return res


def main():
    files = sorted(glob.glob(os.path.join(PRED_DIR, "pred_*.jsonl")))
    if not files:
        print("没有快照，先跑 python -m prediction_v2.validate")
        return
    out = {}
    for fp in files:
        r = run_file(fp)
        if r:
            out[os.path.basename(fp)] = r
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=1)
    print(f"\n滚动校准结果已写入 {OUT}")


if __name__ == "__main__":
    main()
