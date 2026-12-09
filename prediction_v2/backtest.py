# -*- coding: utf-8 -*-
"""V2.3 组合层回测：把预测快照变成「能交易」的组合，并扣交易成本。

为什么还要做这一步：单条预测的截面 IC ≈ 0 已经说明没有信号，但"没有 alpha"这句话
在组合层面要说得更具体——分档收益是否单调、多空价差多少、扣掉成本还剩多少、
在不同市场环境下是否一样差。这是量化验收的标准最后一公里。

口径：
- 每个 as_of 时点内，把股票按某个信号排序分 5 档（等权），看各档之后 W 期的实际收益；
- 多空 = 最高档 − 最低档；
- 成本默认双边 0.20%（佣金 2×0.025% + 卖出印花税 0.05% + 滑点 2×0.05%）；
- 分「市场动量 > 0 / < 0」两组分别报，看是否只在某类环境里"看起来有效"。

用法：
    python -m prediction_v2.backtest             # 用全部快照文件
    python -m prediction_v2.backtest 0.2         # 指定双边成本（%）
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
BACKTEST_PATH = os.path.join(ROOT, "data", "backtest_v2.json")
NQ = 5


def _rank(x):
    x = np.asarray(x, dtype=float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x))
    r[o] = np.arange(1, len(x) + 1)
    return r


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return np.nan
    ra, rb = _rank(a[ok]), _rank(b[ok])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(ra, rb)[0, 1])


SIGNALS = {
    # 名字: 由快照算信号值的函数（越大越看多）；None = 随机排序基线
    "decomp(k=1)": lambda r: r.predicted_return,
    "legacy_analog": lambda r: float(np.median(r.analog_returns)) if r.analog_returns else np.nan,
    "market_only": lambda r: r.pred_market,
    "stock_only": lambda r: r.pred_stock,
    "rand": None,
}


def one_date(recs, sig, nq=NQ, salt=0, reps=1):
    act = np.array([r.actual_return for r in recs], dtype=float)
    if sig is None:
        # 随机排序基线：按时点做多次置换取平均（不要用 hash(代码)，那会带上板块/上市顺序的结构）
        draws = []
        for k in range(reps):
            vals = np.random.default_rng(1000 + salt * 97 + k).random(len(recs)) * 100
            d = _one_pass(vals, act, nq)
            if d is not None:                       # _one_pass 样本不足时返回 None
                draws.append(d)
        if not draws:                               # 该时点样本不足 → 这个时点没有基线，别当成 0
            return None
        return {kk: (np.nanmean([d[kk] for d in draws]) if kk != "means"
                     else list(np.nanmean([d["means"] for d in draws], axis=0)))
                for kk in draws[0]}
    vals = np.array([sig(r) for r in recs], dtype=float)
    return _one_pass(vals, act, nq)


def _one_pass(vals, act, nq=NQ):
    ok = np.isfinite(vals) & np.isfinite(act)
    if ok.sum() < nq * 8:
        return None
    v, a = vals[ok], act[ok]
    q = np.quantile(v, np.linspace(0, 1, nq + 1)[1:-1])
    grp = np.digitize(v, q)
    means = [float(np.mean(a[grp == k])) if (grp == k).sum() else np.nan for k in range(nq)]
    return dict(n=int(ok.sum()), ic=spearman(v, a), means=means,
                spread=means[-1] - means[0] if nq > 1 else np.nan,
                market=float(np.mean(a)))


def run_file(path, cost=0.20):
    recs = read_jsonl(path)
    recs = [r for r in recs if r.actual_return is not None]
    if len(recs) < 200:
        print(f"{os.path.basename(path)}：有效记录 {len(recs)} 条，跳过")
        return None
    dates = sorted({r.as_of for r in recs})
    by_date = {dt: [r for r in recs if r.as_of == dt] for dt in dates}
    print(f"\n=== {os.path.basename(path)}  ({len(recs)} 条 / {len(dates)} 个时点) ===")
    print(f"{'信号':<14}{'时点':>5}{'平均IC':>8}{'IC t':>7}{'Q1':>8}{'Q5':>8}"
          f"{'多空':>8}{'扣成本':>8}{'市场':>8}{'多空t':>7}")
    out = {}
    for name, sig in SIGNALS.items():
        rows = [x for x in (one_date(by_date[dt], sig, salt=k, reps=20)
                            for k, dt in enumerate(dates)) if x]
        if len(rows) < 3:
            continue
        ic = np.array([x["ic"] for x in rows])
        sp = np.array([x["spread"] for x in rows])
        mk = np.array([x["market"] for x in rows])
        q1 = np.nanmean([x["means"][0] for x in rows])
        q5 = np.nanmean([x["means"][-1] for x in rows])
        sd = sp.std(ddof=1)
        t = float(sp.mean() / (sd / np.sqrt(len(sp)))) if sd > 1e-12 else np.nan
        net = sp.mean() - cost
        print(f"{name:<14}{len(rows):>5}{np.nanmean(ic):>8.3f}"
              f"{np.nanmean(ic)/(np.nanstd(ic,ddof=1)/np.sqrt(len(ic))):>7.2f}"
              f"{q1:>8.1f}{q5:>8.1f}{sp.mean():>8.1f}{net:>8.1f}{mk.mean():>8.1f}{t:>7.2f}")
        out[name] = dict(n_dates=len(rows), ic=float(np.nanmean(ic)),
                         ic_t=float(np.nanmean(ic) / (np.nanstd(ic, ddof=1) / np.sqrt(len(ic)))),
                         q1=q1, q5=q5, spread=float(sp.mean()), net=float(net),
                         market=float(mk.mean()), spread_t=t,
                         dates=[x for x in dates])

    # ---- 市场环境分组（用快照里的市场动量）----
    mom = {}
    for dt in dates:
        st = next((r.market_state for r in by_date[dt] if r.market_state), {})
        mom[dt] = st.get("mom")
    for name in ("decomp(k=1)", "legacy_analog"):
        sig = SIGNALS[name]
        for lab, keep in (("动量>0", True), ("动量<0", False)):
            sel = [dt for dt in dates if mom.get(dt) is not None and (mom[dt] > 0) == keep]
            rows = [x for x in (one_date(by_date[dt], sig) for dt in sel) if x]
            if len(rows) < 2:
                continue
            sp = np.array([x["spread"] for x in rows])
            print(f"  {name} 在 市场{lab} 的 {len(rows)} 个时点：多空均值 {sp.mean():+.1f}pt")
            out[name + "|" + lab] = dict(n_dates=len(rows), spread=float(sp.mean()))
    return out


def main(cost=0.20):
    files = sorted(glob.glob(os.path.join(PRED_DIR, "pred_*.jsonl")))
    if not files:
        print("没有快照文件，先跑 python -m prediction_v2.validate")
        return
    res = {}
    for fp in files:
        r = run_file(fp, cost)
        if r:
            res[os.path.basename(fp)] = r
    os.makedirs(os.path.dirname(BACKTEST_PATH), exist_ok=True)
    with open(BACKTEST_PATH, "w", encoding="utf-8") as f:
        json.dump(dict(cost=cost, results=res), f, ensure_ascii=False, indent=1)
    print(f"\n回测结果已写入 {BACKTEST_PATH}")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(float(a[0]) if a else 0.20)
