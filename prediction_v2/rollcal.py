# -*- coding: utf-8 -*-
"""V2.5.1：滚动区间校准（walk-forward），带 Purge 与「标签成熟」检查。

上一版有两个未来信息口子，这里补上：

1. **标签成熟**：`t` 时点想用某条历史预测的误差，光有 `as_of < t` 不够——
   那条预测的 W 期真实结果必须**已经发生**（`as_of 位置 + W <= t 的位置`）。
   原来的实现只看 `d < upto_date`，等于在 1 月 8 日用了 1 月 1 日那次 26 周预测的"真实结果"。
2. **Purge**：训练/验证/测试按 as_of 切分还不够，跨段边界的样本标签会伸进下一段，
   所以要求「训练段的标签在验证段开始前全部成熟」「验证段的标签在测试段开始前全部成熟」。

产品决定没变：**正式页面不用滚动校准**（实验里它没有稳定优势），
这套东西只用于让实验记录可信。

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
MS = (2, 3, 4, 6)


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
    W = int(recs[0].horizon)
    dates = np.array([r.as_of for r in recs])
    idx = np.array([int(r.as_of_index) for r in recs])   # 周期序列下标（标签成熟按它算）
    return dict(path=os.path.basename(path), n=len(recs), dates=dates, idx=idx, W=W,
                cen=np.array([_f(r.predicted_return) for r in recs]),
                lo=np.array([_f(r.quantiles.get("p10")) for r in recs]),
                hi=np.array([_f(r.quantiles.get("p90")) for r in recs]),
                act=np.array([_f(r.actual_return) for r in recs]))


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


def matured_mask(d, upto_idx):
    """标签已经成熟的记录：as_of_index + W <= upto_idx。

    这一步是关键——只看「预测日期更早」是不够的：1 月 1 日做的 26 周预测，
    到 1 月 8 日时它的真实结果还没产生，不能拿来算误差。
    """
    return (d["idx"] + d["W"]) <= upto_idx


def split3_purged(d, frac=(0.5, 0.25, 0.25)):
    """按 as_of 下标三段切分，并 Purge 掉标签伸进下一段的样本。"""
    idx = d["idx"]
    W = d["W"]
    s = np.sort(idx)
    cut1 = int(s[max(1, int(round(len(s) * frac[0]))) - 1])
    cut2 = int(s[max(2, int(round(len(s) * (frac[0] + frac[1])))) - 1])
    tr = (idx + W <= cut1)                          # 训练：标签在验证段开始前成熟
    va = (idx >= cut1) & (idx + W <= cut2)          # 验证：标签在测试段开始前成熟
    te = idx >= cut2                                # 测试：只评分，不参与任何选择
    return tr, va, te, cut1, cut2


def fit_fixed(cen, lo, hi, act, grid=np.arange(0.4, 3.01, 0.05)):
    best, bd = 1.0, 9.9
    for f in grid:
        c = cov(cen + f * (lo - cen), cen + f * (hi - cen), act)
        if np.isfinite(c) and abs(c - TARGET_COV * 100) < bd:
            best, bd = float(f), abs(c - TARGET_COV * 100)
    return best


def rolling_f(d, i_cur, m):
    """只用「标签严格早于 i_cur 已成熟」的最近 m 个时点估 f。"""
    ok = matured_mask(d, int(i_cur))
    ok &= d["idx"] < i_cur
    ok &= np.isfinite(d["cen"]) & np.isfinite(d["lo"]) & np.isfinite(d["hi"]) & np.isfinite(d["act"])
    if ok.sum() < 20:
        return np.nan
    recent = sorted({int(d["idx"][i]) for i in np.where(ok)[0]})[-m:]
    sel = ok & np.isin(d["idx"], recent)
    if sel.sum() < 20:
        return np.nan
    half = (d["hi"][sel] - d["lo"][sel]) / 2.0
    good = half > 1e-6
    if good.sum() < 20:
        return np.nan
    ratio = np.abs(d["act"][sel][good] - d["cen"][sel][good]) / half[good]
    f = float(np.percentile(np.clip(ratio, 0.05, 20.0), TARGET_COV * 100))
    return float(np.clip(f, 0.3, 4.0))


def apply_rolling(d, m):
    fvec = np.full(len(d["dates"]), np.nan)
    for dt in sorted(set(d["idx"].tolist())):
        sel = d["idx"] == dt
        fvec[sel] = rolling_f(d, dt, m)
    lo = d["cen"] + fvec * (d["lo"] - d["cen"])
    hi = d["cen"] + fvec * (d["hi"] - d["cen"])
    return lo, hi, fvec


def run_file(path, verbose=True):
    d = load(path)
    if d is None:
        return None
    tr, va, te, cut1, cut2 = split3_purged(d)
    if min(tr.sum(), va.sum(), te.sum()) < 50:
        if verbose:
            print(f"{d['path']}：Purge 后某段样本不足（{tr.sum()}/{va.sum()}/{te.sum()}），跳过")
        return None
    f_fix = fit_fixed(d["cen"][tr], d["lo"][tr], d["hi"][tr], d["act"][tr])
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
              f"（Purge：切段位置按标签成熟日）===")
        print(f"固定系数 f={f_fix:.2f}　滚动窗口 m={best_m}")
        print(f"{'段':<6}{'版本':<8}{'Winkler':>9}{'覆盖':>8}{'宽度':>8}{'平均 f':>8}")
    res = dict(n=d["n"], W=d["W"], f_fixed=f_fix, m=best_m,
               purge=dict(cut1=cut1, cut2=cut2,
                          train_dates=int(len(set(d["idx"][tr].tolist()))),
                          val_dates=int(len(set(d["idx"][va].tolist()))),
                          test_dates=int(len(set(d["idx"][te].tolist())))),
               n_train=int(tr.sum()), n_val=int(va.sum()), n_test=int(te.sum()), rows={})
    for name, seg in (("训练", tr), ("验证", va), ("测试", te)):
        for ver, (l_, h_) in (("原始", (d["lo"], d["hi"])), ("固定", (lo_f, hi_f)),
                              ("滚动", (lo_r, hi_r))):
            w = winkler(l_[seg], h_[seg], d["act"][seg])
            c = cov(l_[seg], h_[seg], d["act"][seg])
            wd = float(np.nanmean(h_[seg] - l_[seg]))
            favg = (float(np.nanmean(fvec[seg])) if ver == "滚动"
                    else (f_fix if ver == "固定" else 1.0))
            res["rows"]["%s|%s" % (name, ver)] = dict(winkler=w, cov=c, width=wd, f=favg)
            if verbose:
                print(f"{name:<6}{ver:<8}{w:>9.1f}{c:>7.1f}%{wd:>8.1f}{favg:>8.2f}")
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
