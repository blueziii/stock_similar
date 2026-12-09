# -*- coding: utf-8 -*-
"""计算市场状态矩阵：每个时点的"大环境"，用于让匹配优先选环境相似的片段。

指标（都是全市场横截面统计，与个股 K 线无关）：
  0 mom   : 过去 20 期等权平均收益（市场趋势）
  1 disp  : 当期横截面收益标准差（分化程度）
  2 up    : 当期上涨股票占比（赚钱效应）
  3 amt   : 全市场量比均值（资金活跃度）
  4 above : 价格在 60 期均线之上的股票占比（市场健康度）
"""
import os
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def build(period):
    z = np.load(os.path.join(DATA, f"cache_{period}.npz"), allow_pickle=False)
    Lg = z["Lg"].astype(np.float64)          # (T,N)
    T, N = Lg.shape
    r = np.zeros_like(Lg)
    r[1:] = Lg[1:] - Lg[:-1]

    # 有效掩码
    ok = np.isfinite(Lg)

    def nanmean(a, axis=None):
        with np.errstate(invalid="ignore"):
            return np.nanmean(a, axis=axis)

    # 0 动量：过去 20 期等权平均（按全体有效股票汇总）
    rw = np.where(ok[1:], r[1:], np.nan)
    rw_sum = np.nansum(rw, axis=1)
    cnt = np.sum(np.isfinite(rw), axis=1)
    mom = np.full(T, np.nan)
    for t in range(T):
        k = min(t, 20)
        if k < 5:
            continue
        s = rw_sum[t - k:t].sum()
        n = cnt[t - k:t].sum()
        if n > 0:
            mom[t] = float(s / n)

    # 1 分化 2 上涨占比
    disp = np.full(T, np.nan)
    up = np.full(T, np.nan)
    for t in range(1, T):
        v = rw[t - 1]
        v = v[np.isfinite(v)]
        if len(v) > 50:
            disp[t] = v.std()
            up[t] = (v > 0).mean()

    # 3 量比均值（用 feat 的 vol 通道）
    fp = os.path.join(DATA, f"feat_{period}.npy")
    amt = np.full(T, np.nan)
    if os.path.exists(fp):
        F = np.load(fp)                       # (N,T,4)
        vr = F[:, :, 0].astype(np.float64).T  # (T,N)
        for t in range(T):
            v = vr[t]
            v = v[np.isfinite(v)]
            if len(v) > 50:
                amt[t] = v.mean()

    # 4 均线上方占比
    above = np.full(T, np.nan)
    # 均线窗口**按周期换算**：日线 60 天 ≈ 3 个月、周线 26 周 ≈ 半年、月线 12 个月 ≈ 1 年。
    # 原来写死 60：月线就是 60 个月（5 年），T=96 时前 60 个月全是 NaN，
    # 而 engine 的 mkt_dist 只要有一维 NaN 就把整条 mkt 通道（heavy 里权重 0.30）置 NaN。
    win = {"d": 60, "w": 26, "m": 12}.get(period, 60)
    for t in range(win, T):
        seg = Lg[t - win:t + 1]
        ma = np.nanmean(seg, axis=0)
        cur = Lg[t]
        m = np.isfinite(cur) & np.isfinite(ma)
        if m.sum() > 50:
            above[t] = (cur[m] > ma[m]).mean()

    S = np.stack([mom, disp, up, amt, above], axis=1).astype(np.float32)
    np.save(os.path.join(DATA, f"market_{period}.npy"), S)
    valid = np.isfinite(S).all(axis=1).sum()
    print(f"[{period}] state {S.shape} 完整行 {valid}/{T}")
    for i, nm in enumerate(["动量", "分化", "上涨占比", "量比", "均线上方"]):
        v = S[:, i][np.isfinite(S[:, i])]
        print(f"   {nm}: 均值 {v.mean():.4f}  标准差 {v.std():.4f}  "
              f"范围 {v.min():.4f}~{v.max():.4f}")


if __name__ == "__main__":
    for p in ("w", "d", "m"):
        build(p)
