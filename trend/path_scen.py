# -*- coding: utf-8 -*-
"""V2.7 P4：情景路径（残差的连续时间块重抽样）——**已废弃，2026-12**。

没有任何生产代码消费 `path_scen_*.json`：`path_predict.scenarios()` 已改成永远返回
`(None, None)`，情景线统一由 `trend/path_sim.py` 产出（那套按 as_of 隔离残差）。
留在这里只因 docs/experiments.md 引用过它的产物；要复活请留意 V3.6 修掉的两处：
  · `dense_nodes(H)` 从节点 2 开始，原来无条件 `row[0] = 0.0` 清掉的是**节点 2** 的残差；
  · `deviations` 原来写 `out[:, 1:]`，与 `nodes`/`quantiles` 差一格。

注意定位：**这是条件情景，不是概率区间**。做法是拿样本外残差（实际 − 预测），
按连续时点块重抽样，把残差叠到中位路径上，得到"如果这次偏差像历史上某一段"的样子。

  情景路径_k = 中位路径_k + 残差块_k
  块长 L=2 个相邻时点，抽样分块保留波动聚集

输出 data/trend/path_scen_{period}_H{H}.json：
  deviations: M 条残差路径（单位 log，长度 = len(nodes)，与 quantiles 一一对应）
  meta: 用的哪一折、样本量、块长
"""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from trend.data import TrendData  # noqa: E402
from trend.path_model import dense_nodes, make_regressor  # noqa: E402
from trend.path_neutral import xsec_mean  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")


def run(period="w", H=26, stride=3, n_scen=300, block=2, seed=0, n_jobs=6, save=True):
    t0 = time.time()
    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, H, stride, min(80, max(40, H)))
    X, didx, jidx, dates = P["X"], P["didx"], P["jidx"], P["dates"]
    nodes = [k for k in dense_nodes(H) if 1 <= k <= H]
    ud = sorted(set(dates.tolist()))
    n = len(ud)
    # 用最后一折的测试段作为残差来源（真正的样本外）
    te_dates = ud[int(round(n * 0.75)):]
    te_m = np.isin(dates, te_dates)
    te_i = int(didx[te_m].min())
    tr = didx + H <= te_i
    print(f"[scen] {period} H={H}：残差来自 {te_dates[0]} ~ {te_dates[-1]}（{int(te_m.sum())} 行）")

    devs = np.zeros((int(te_m.sum()), len(nodes)))
    for ci_, k in enumerate(nodes):
        y = np.full(len(didx), np.nan)
        ok = didx + k < d.T
        y[ok] = d.Lg[didx[ok] + k, jidx[ok]] - d.Lg[didx[ok], jidx[ok]]
        y = y - xsec_mean(y, didx)
        s = tr & np.isfinite(y)
        if s.sum() < 20000:
            continue
        mdl = make_regressor(seed=seed, n_jobs=n_jobs)
        mdl.fit(X[s], y[s])
        devs[:, ci_] = y[te_m] - mdl.predict(X[te_m])
    # 连续时间块重抽样（在时点维度上取块，块内保留同一天的整条残差路径）
    uniq = np.array(sorted(set(didx[te_m].tolist())))
    rows_of = {u: np.where(didx[te_m] == u)[0] for u in uniq}
    rng = np.random.default_rng(seed)
    out = []
    nb = len(uniq)
    while len(out) < n_scen and nb:
        st = int(rng.integers(0, nb))
        blk = [uniq[(st + k) % nb] for k in range(max(1, block))]
        for u in blk:
            idxs = rows_of[u]
            if idxs.size:
                j = int(rng.integers(0, idxs.size))
                row = devs[idxs[j]].copy()
                if nodes and int(nodes[0]) == 0:
                    row[0] = 0.0        # 只有真的存在"节点 0（价格锚点）"时才清零；
                                        # dense_nodes(26) 给的是 [2,4,…,26]，原来无条件清 row[0]
                                        # 等于把**节点 2** 的残差清掉，还把可用的 2 期信息丢了
                out.append(row.tolist())
            if len(out) >= n_scen:
                break
    out = np.array(out, dtype=np.float32)
    # 记录分位，供页面画"情景带"（不是概率区间）
    q = {p: np.percentile(out, p, axis=0).tolist() for p in (10, 50, 90)}
    res = dict(period=period, H=H, nodes=nodes, n_scen=len(out), block=block,
               span=[te_dates[0], te_dates[-1]], quantiles=q,
               # 列必须与 `nodes`/`quantiles` 一一对应：原来写 `out[:, 1:]`，
               # 13 个节点只给 12 列，按同一索引还原"中位路径+残差"时整体错位两期。
               deviations=out.tolist())
    print(f"  生成 {len(out)} 条情景路径；残差 10/50/90 分位（末节点）"
          f" {q[10][-1]*100:+.1f}% / {q[50][-1]*100:+.1f}% / {q[90][-1]*100:+.1f}%")
    if save:
        fp = os.path.join(OUT, f"path_scen_{period}_H{H}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, default=float)
        print(f"已写入 {fp}（{os.path.getsize(fp)/1e6:.1f} MB）")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--n-scen", type=int, default=300)
    a = ap.parse_args()
    run(a.period, a.H, n_scen=a.n_scen)
