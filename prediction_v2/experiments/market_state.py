# -*- coding: utf-8 -*-
"""市场腿：**市场状态分类 + 状态条件下的收益分布**（用户复核 P0-2）。

为什么不用回归：`trend/path_market.py` 已经用 ridge 直接回归指数未来涨幅，三个周期全部
`rejected`。这里换一个更保守的问题：

    把"当前可观测的市场状态"分成若干格（动量 × 离散度 × 波动），
    在**训练段**统计每格历史上未来 H 期的收益中位数，
    测试段落到哪格就取哪格的条件中位数。

这样做的三个好处：
  1. 不假设"收益是特征的线性函数"，只假设"同状态下未来收益分布相似"；
  2. 天然带**收缩**性质：某格样本少、分布宽，条件中位数就会接近全样本中位数；
  3. 判定标准与个股那套一致：**每一折的 MAE 都要优于零漂移**，且时间块 bootstrap CI 下界 < 0。

状态定义（只用训练段的分位点，测试段套用，完全因果）：
    · 动量档：`mkt_mom20` 的 1/3 分位 → 低/中/高（下跌/震荡/上涨趋势）
    · 波动档：市场 60 期已实现波动的 1/2 分位 → 低/高
    → 共 **3 × 2 = 6 个状态**

验收：
    · 逐折 MAE 对比零漂移（时间块 bootstrap，块长 ≥ H/stride 覆盖重叠）
    · 方向命中 vs 多数类基线
    · 按状态分组的实现收益（看是否真的有区分度）

结论若通过 → 允许 `market_leg_state()` 返回非零漂移；不通过 → 继续按 0 处理（不许硬加）。

用法：
    python -m prediction_v2.experiments.market_state --period w --H 26 --folds 3
"""
import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData  # noqa: E402
from prediction_v2.experiments.path_regression_benchmark import _paired_boot  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend", "market_state")
STRIDE = {"d": 10, "w": 3, "m": 1}


def market_table(td, H, stride=None):
    """构造**日期级**市场表：特征 + 未来 H 期市场收益。

    特征口径与面板一致：`mkt_mom20` = 市场 20 期累计对数收益；`mkt_above` = 站上均线比例；
    `mkt_disp` = 截面离散度；`mkt_up` = 上涨家数占比；`mkt_amt` = 成交额状态。
    这里直接复用 `trend/data.py` 的实现，避免两套口径。
    """
    d = td.d
    stride = stride or STRIDE.get(td.period, 3)
    T = d.T
    rows = []
    i = 60
    while i + H < T:
        try:
            f = td.market_feats(i)          # dict：mkt_* 特征
        except Exception:
            f = None
        if not f:
            i += stride
            continue
        mkt = getattr(td.p2, "mkt_lg", None)
        if mkt is None or not np.isfinite(mkt[i]) or not np.isfinite(mkt[i + H]):
            i += stride
            continue
        r = np.diff(mkt[max(0, i - 60):i + 1])
        vol = float(np.nanstd(r)) if len(r) > 10 else np.nan
        rows.append(dict(i=int(i), date=str(d.dates[i]),
                         fwd=float(mkt[i + H] - mkt[i]),
                         mom20=float(f.get("mkt_mom20", np.nan)),
                         mom60=float(f.get("mkt_mom60", np.nan)),
                         disp=float(f.get("mkt_disp", np.nan)),
                         up=float(f.get("mkt_up", np.nan)),
                         above=float(f.get("mkt_above", np.nan)),
                         vol=vol))
        i += stride
    return rows


def _state_of(rows_idx, rows, edges):
    """把给定日期分到 6 个状态（动量 1/3 分位 × 波动 1/2 分位）。"""
    out = []
    for k in rows_idx:
        r = rows[k]
        m, v = r["mom20"], r["vol"]
        if not np.isfinite(m) or not np.isfinite(v):
            out.append(-1)
            continue
        mb = 0 if m <= edges["mom"][0] else (2 if m > edges["mom"][1] else 1)
        vb = 0 if v <= edges["vol"][0] else 1
        out.append(mb * 2 + vb)
    return np.array(out, dtype=np.int8)


def run(period="w", H=26, folds=3, stride=None, min_train=40, save=True):
    t0 = time.time()
    td = TrendData(period)
    stride = stride or STRIDE.get(period, 3)
    rows = market_table(td, H, stride)
    n = len(rows)
    print(f"[市场腿] {period} H={H}　日期级样本 {n} 个（stride={stride}）", flush=True)
    if n < (folds + 1) * 20:
        print(f"  样本太少（{n}），无法切 {folds} 折")
        return None
    cuts = np.array_split(np.arange(n), folds + 1)
    out_rows = []
    for b in range(1, folds + 1):
        te_idx = cuts[b]
        te_start = rows[te_idx[0]]["i"]
        tr_idx = np.array([k for k in range(n) if rows[k]["i"] + H <= te_start])
        if len(tr_idx) < min_train or len(te_idx) < 10:
            print(f"  折{b} 样本不足（训练 {len(tr_idx)} / 测试 {len(te_idx)}）", flush=True)
            continue
        # 分位点只用训练段
        mom_tr = np.array([rows[k]["mom20"] for k in tr_idx])
        vol_tr = np.array([rows[k]["vol"] for k in tr_idx])
        edges = dict(mom=np.quantile(mom_tr[np.isfinite(mom_tr)], [1 / 3, 2 / 3]),
                     vol=np.quantile(vol_tr[np.isfinite(vol_tr)], [0.5]))
        st_tr = _state_of(tr_idx, rows, edges)
        st_te = _state_of(te_idx, rows, edges)
        fwd_tr = np.array([rows[k]["fwd"] for k in tr_idx])
        fwd_te = np.array([rows[k]["fwd"] for k in te_idx])
        # 每状态的条件中位数（训练段）；样本 <8 的格退回全训练段中位数
        glob = float(np.median(fwd_tr))
        cond = {}
        for g in range(6):
            m = st_tr == g
            cond[g] = float(np.median(fwd_tr[m])) if m.sum() >= 8 else glob
        pred = np.array([cond.get(int(s), glob) if s >= 0 else glob for s in st_te])
        err_m = np.abs(pred - fwd_te) * 100
        err_z = np.abs(fwd_te) * 100
        didx_te = np.array([rows[k]["i"] for k in te_idx])
        blk = max(3, int(np.ceil(H / stride)) + 1)
        mn, lo, hi = _paired_boot(didx_te, err_m - err_z, block_dates=blk)
        # 方向
        up_major = max(float(np.mean(fwd_te > 0)), float(np.mean(fwd_te < 0)))
        dirhit = float(np.mean((pred > 0) == (fwd_te > 0)))
        by_state = {}
        for g in range(6):
            m = st_te == g
            if m.sum() >= 5:
                by_state[g] = dict(n=int(m.sum()),
                                   real=round(float(np.mean(fwd_te[m])) * 100, 2),
                                   pred=round(cond[g] * 100, 2))
        out_rows.append(dict(fold=b, n_train=int(len(tr_idx)), n_test=int(len(te_idx)),
                             edges=dict(mom=[float(x) for x in edges["mom"]],
                                        vol=[float(x) for x in edges["vol"]]),
                             mae_model=round(float(np.mean(err_m)), 2),
                             mae_zero=round(float(np.mean(err_z)), 2),
                             diff=round(mn, 2), lo=round(lo, 2), hi=round(hi, 2),
                             dir_hit=round(dirhit * 100, 1),
                             dir_base=round(up_major * 100, 1),
                             cond={g: round(v * 100, 2) for g, v in cond.items()},
                             by_state=by_state))
        sig = "显著更好" if hi < 0 else ("显著更差" if lo > 0 else "不显著")
        print(f"  折{b}  市场 MAE 模型 {out_rows[-1]['mae_model']:.2f}pp vs 零漂移 "
              f"{out_rows[-1]['mae_zero']:.2f}pp　差 {mn:+.2f}pp [{lo:+.2f},{hi:+.2f}] → {sig}"
              f"　方向 {dirhit*100:.1f}% vs 多数类 {up_major*100:.1f}%", flush=True)
        print("       条件中位（%）：" + "  ".join(
            f"{g}:{cond[g]*100:+.1f}" for g in range(6)), flush=True)

    if not out_rows:
        print("没有可用结果")
        return None
    better = sum(1 for r in out_rows if r["hi"] < 0)
    print(f"\n{'='*16} 汇总（{period} H={H}） {'='*16}")
    print(f"  模型 MAE {np.mean([r['mae_model'] for r in out_rows]):.2f}pp "
          f"vs 零漂移 {np.mean([r['mae_zero'] for r in out_rows]):.2f}pp　"
          f"显著优于零漂移 {better}/{len(out_rows)} 折")
    print(f"  方向命中 {np.mean([r['dir_hit'] for r in out_rows]):.1f}% "
          f"vs 多数类 {np.mean([r['dir_base'] for r in out_rows]):.1f}%")
    passed = bool(better == len(out_rows))
    print(f"  判定（每一折 MAE 都要优于零漂移且 CI 下界<0）："
          f"{'**通过 → 允许市场腿非零**' if passed else '**未通过 → 市场腿继续按 0**'}")
    # 生产查表用：各状态的条件中位（跨折平均）+ 最后一折的分位边界
    cond_by_state, edges_last = {}, None
    for g in range(6):
        vals = [r["cond"][g] for r in out_rows if g in r.get("cond", {})]
        if vals:
            cond_by_state[g] = round(float(np.mean(vals)), 3)
    if out_rows and out_rows[-1].get("edges"):
        edges_last = out_rows[-1]["edges"]
    res = dict(period=period, H=H, folds=folds, stride=stride, n_dates=n,
               rows=out_rows, passed=passed,
               cond_by_state=cond_by_state, edges=edges_last,
               produced_at=time.strftime("%Y-%m-%d %H:%M"))
    if save:
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, f"market_state_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"\n已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--stride", type=int, default=None)
    a = ap.parse_args()
    run(a.period, a.H, a.folds, a.stride)
