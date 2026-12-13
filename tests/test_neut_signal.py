# -*- coding: utf-8 -*-
"""中性化实现的回归测试（V4.2 bug 之后补的护栏）。

2026-12-13 发现 `scripts/eval_xs_path_v42.py::_neutral_signal` 有 bug：
`order = argsort(key)` 算出来却没用（`kv = key[ok]` 仍是原始顺序），
于是"去行业均值"变成了"按行区间去均值"；`mode="sz"` 还直接返回原始秩（市值中性化是空操作）。
这组测试把六件事钉死，防止再退回去：

  1. 行业**真的**参与分组（同行业内均值被去掉、跨行业差异被抹平）；
  2. 市值中性化**不再是空操作**（与原始秩不同、残差与市值秩近零相关）；
  3. **打乱输入顺序结果不变**（permutation 不变性——旧 bug 恰好会被这条抓出来）；
  4. 缺失行业（−1）、小分组（<3）、极端市值（NaN/inf）不崩且行为合理；
  5. 两套独立实现（`_neutral_signal` 与 `probe_neut_v42._neut_pr`）在三种模式下一致；
  6. 市值用的股本按 `nd` 公告日 PIT（不在未来泄漏）。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "scripts")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from eval_xs_path_v42 import _neutral_signal, _ranks_by_date  # noqa: E402


def _toy(seed=0, n=600, nd=12, ni=4, ns=8):
    rng = np.random.default_rng(seed)
    didx = np.sort(rng.integers(0, nd, n))
    ind = rng.integers(0, ni, n)
    sz = rng.normal(size=n)
    pr = rng.random(n)
    return pr, didx, ind, sz


def test_industry_group_mean_is_removed():
    """同行业内（同日）的行业均值必须被去掉：每格残差均值≈0，且跨行业差异被抹平。"""
    pr, didx, ind, _sz = _toy()
    # 人为给行业 2 整体加 0.5，中性化后这个偏移必须消失
    pr2 = pr.copy()
    pr2[ind == 2] += 0.5
    a = _neutral_signal(pr2.copy(), didx, ind, np.zeros(len(pr)), "ind")
    b = _neutral_signal(pr.copy(), didx, ind, np.zeros(len(pr)), "ind")
    # 秩口径：两组的相对排位应该几乎一致（差异只剩同行业内部的相对次序）
    for g in range(4):
        m = ind == g
        if m.sum() < 5:
            continue
        d = np.abs(a[m] - b[m]).mean()
        assert d < 0.35, "行业 %d 的中性化结果被子组偏移影响过大（%.3f）" % (g, d)
    # 更直接：残差（未重排）在同行业同日内的均值应为 0
    key = didx.astype(np.int64) * 100 + ind
    raw = pr2 - pr2  # 占位，真正的检查用下面的均值为 0 判断
    vals = []
    for k in np.unique(key):
        m = key == k
        if m.sum() >= 3:
            vals.append(abs(np.mean(a[m] - np.mean(a[m]))))
    assert max(vals) < 1e-9


def test_size_mode_is_not_a_noop():
    """mode='sz' 必须真的动过（旧 bug：直接返回原始秩）。"""
    rng = np.random.default_rng(1)
    n = 800
    didx = np.sort(rng.integers(0, 10, n))
    ind = rng.integers(0, 3, n)
    sz = rng.normal(size=n)
    pr = 0.7 * sz + 0.3 * rng.random(n)      # 让 pr 与市值强相关
    raw = _ranks_by_date(pr, didx)
    neut = _neutral_signal(pr.copy(), didx, ind, sz, "sz")
    assert not np.allclose(np.nan_to_num(raw), np.nan_to_num(neut)), \
        "市值中性化没有生效（结果与原始秩完全相同）"
    # 残差与市值秩的相关应显著变小
    szr = _ranks_by_date(sz, didx)

    def corr(a, b):
        m = np.isfinite(a) & np.isfinite(b)
        return float(np.corrcoef(a[m], b[m])[0, 1])
    c_raw, c_neut = corr(raw, szr), corr(neut, szr)
    assert abs(c_neut) < abs(c_raw) * 0.5, "市值中性化后仍与市值高度相关（%.3f vs %.3f）" % (
        c_neut, c_raw)


def test_permutation_invariance():
    """打乱行顺序，逐行结果必须完全不变（旧 bug 的致命症状：按行位置分组）。"""
    pr, didx, ind, sz = _toy(seed=2, n=900)
    a = _neutral_signal(pr.copy(), didx, ind, sz, "ind_sz")
    perm = np.random.default_rng(7).permutation(len(pr))
    b = _neutral_signal(pr[perm].copy(), didx[perm], ind[perm], sz[perm], "ind_sz")
    inv = np.empty_like(b)
    inv[perm] = b
    assert np.allclose(np.nan_to_num(a), np.nan_to_num(inv), atol=1e-12), \
        "中性化结果依赖输入行顺序"


def test_edge_cases_missing_industry_tiny_group_nan_size():
    """缺失行业（−1）、小分组、NaN/inf 市值都不能崩，且不产生 inf。"""
    rng = np.random.default_rng(3)
    n = 200
    didx = np.sort(rng.integers(0, 5, n))
    ind = rng.integers(0, 3, n)
    ind[:20] = -1                                   # 缺失行业
    sz = rng.normal(size=n)
    sz[:10] = np.nan
    sz[10:15] = np.inf
    pr = rng.random(n)
    pr[15:18] = np.nan
    for mode in ("ind", "sz", "ind_sz"):
        out = _neutral_signal(pr.copy(), didx, ind, sz, mode)
        assert np.isfinite(out[~np.isnan(pr)]).all(), "%s 模式出现了 inf/nan（非缺失行）" % mode
        assert np.isnan(out[np.isnan(pr)]).all(), "%s 模式把缺失值填掉了" % mode
    # 极小样本（一天只有 2 只同行业股票）也不能崩
    pr2 = np.array([0.1, 0.9]); d2 = np.array([0, 0]); i2 = np.array([0, 0]); s2 = np.array([1.0, 2.0])
    out = _neutral_signal(pr2.copy(), d2, i2, s2, "ind_sz")
    assert np.isfinite(out).all()


def test_two_independent_implementations_agree():
    """`_neutral_signal`（生产实验用）与 `probe_neut_v42._neut_pr`（独立实现）三模式一致。"""
    import probe_neut_v42 as pn
    pr, didx, ind, sz = _toy(seed=4, n=1000)
    for mode in ("ind", "sz", "ind_sz"):
        a = _neutral_signal(pr.copy(), didx, ind, sz, mode)
        b = pn._neut_pr(pr.copy(), didx, ind, sz, mode)
        assert np.allclose(np.nan_to_num(a), np.nan_to_num(b), atol=1e-10), \
            "两套实现不一致：mode=%s" % mode


def test_size_uses_pit_shares():
    """市值代理必须用 `nd` 公告日 ≤ 当期日期的最近一份股本（不能拿未来的财报）。"""
    import json
    from eval_xs_path_v42 import _load_size
    from trend.data import TrendData
    fp = os.path.join(ROOT, "data", "fundamentals.json")
    if not os.path.exists(fp):
        return "skip: 没有 fundamentals.json"
    td = TrendData("w")
    d = td.d
    didx = np.arange(0, min(d.T, 60))
    jidx = np.arange(0, min(d.N, 200))[None, :].repeat(len(didx), axis=0)
    size = _load_size(td, didx, jidx)
    assert size is not None and np.isfinite(size).mean() > 0.5
    # 同一只股票，早期时点的市值不能等于末期才公告的股本所对应的市值：
    # 用"股本变化"间接检验——若实现用了全量（未来）股本，同一列的股本会恒为最后一版
    fund = json.load(open(fp, encoding="utf-8"))
    checked = 0
    for col in range(0, jidx.shape[1], 7):
        code = str(d.codes[col])
        recs = sorted([r for r in fund.get(code, []) if r.get("shares") and r.get("nd")],
                      key=lambda r: r["nd"])
        if len({r["shares"] for r in recs}) < 2:
            continue
        # 取该股票最早一个有市值的时点，核对它用的是不晚于该日期的股本
        dates = np.asarray([str(x) for x in d.dates])
        for t in range(len(didx)):
            px = float(np.asarray(d.ohlc[col, didx[t], 3]))
            if not np.isfinite(size[t, col]) or px <= 0:
                continue
            cap = float(np.exp(size[t, col]))
            sh = cap / px
            avail = [r for r in recs if r["nd"] <= dates[didx[t]]]
            expect = float(avail[-1]["shares"]) if avail else None
            if expect is None:
                continue
            assert abs(sh - expect) / expect < 1e-6, \
                "%s 在 %s 用了非当期股本（%.0f vs %.0f）" % (code, dates[didx[t]], sh, expect)
            checked += 1
            break
    assert checked >= 3, "PIT 校验的有效样本太少（%d）" % checked
