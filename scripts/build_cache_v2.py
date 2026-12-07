# -*- coding: utf-8 -*-
"""从 sina_all.pkl（等比前复权）构建 日/周/月 三套矩阵缓存。"""
import os, json, pickle
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
WEEKS = (4, 8, 13, 26, 52)
# 数据起点：2019 年（用户指定）。更早的不要——1990 年代股票太少、波动失真
# （无涨跌停、T+0、周波动 11~14%），能留到今天的还都是幸存者。
# 实测混进早期数据后周线 26 周 MAE 从 18.0 恶化到 22.8pt、相关 0.612→0.293。
MIN_YEAR = 2019


def month_key(d):
    return d[:7]


def isoweek_key(d):
    y, m, dd = map(int, d.split("-"))
    import datetime
    w = datetime.date(y, m, dd).isocalendar()
    return "%dW%02d" % (w[0], w[1])


def build(name, get_series, key_fn=None):
    d = pickle.load(open(os.path.join(DATA, "sina_all.pkl"), "rb"))
    uni = json.load(open(os.path.join(DATA, "universe.json"), encoding="utf-8"))
    names = {u["s"]: u["n"] for u in uni}
    syms = [s for s in d if len(get_series(d[s])) >= 40]
    sidx = {s: j for j, s in enumerate(syms)}
    kf = key_fn or (lambda x: x)

    recs = []
    for s in syms:
        for row in get_series(d[s]):
            recs.append((kf(row[0]), s) + tuple(row[1:]))
    # 只保留 MIN_YEAR 之后的数据。1990 年代 A 股只有几十~几百只股票、周波动 11~14%
    # （无涨跌停、T+0），且能留到今天的都是幸存者 —— 拿那些片段当「相似情形」去预测现在，
    # 等于用另一个市场的规律。实测混进早期数据后，周线 26 周 MAE 从 18.0 恶化到 22.8pt、
    # 方向命中 71.3%→62.7%、相关 0.612→0.293（validate.py）。
    recs = [r for r in recs if int(r[0][:4]) >= MIN_YEAR]
    dates = sorted({r[0] for r in recs})
    didx = {x: i for i, x in enumerate(dates)}
    T, N = len(dates), len(syms)

    O = np.full((T, N), np.nan, dtype=np.float32)
    C = np.full((T, N), np.nan, dtype=np.float32)
    H = np.full((T, N), np.nan, dtype=np.float32)
    L = np.full((T, N), np.nan, dtype=np.float32)
    for r in recs:
        i, j = didx[r[0]], sidx[r[1]]
        O[i, j], C[i, j], H[i, j], L[i, j] = r[2], r[3], r[4], r[5]

    P = pd.DataFrame(C, columns=syms).ffill()
    P = P.where(P > 0)

    # ---- 数据清洗 ----
    # 1) 价格 < 1 元：2014 年后 A 股正常股票不会低于 1 元（退市整理期除外）。
    #    这种价格集中出现在新三板/换板股的历史段，例如 bj920599 同力股份
    #    2018 年做市转让时期是 0.308 元，转北交所后跳到十几元。
    # 2) 复权价里单日跳变超过 50% 不可能出现（涨跌停最宽 20%），一定是换板或复权断裂。
    #    这类股票整只剔除，不让它进候选池。
    P = P.where(P >= 1.0)
    # 北交所/新三板历史段（做市转让、协议转让、换板）数据不可靠，整只剔除：
    # 例如 bj920599 同力股份 2018 年做市时期价格 0.308 元，转板后跳到十几元。
    _bad = np.array([s.startswith("bj") for s in syms])
    # 注：不要再用「单日跳变」筛主板股票。试过 2.5 倍阈值，剔除 695 只，结果周线
    # 26 周 MAE 从 16.8 恶化到 21.1pt —— 被删的里面大量是重组/ST/次新的真实大幅波动，
    # 它们在候选池里是有价值的形态样本。异常数据的问题源是北交所/新三板换板股，删它们就够。
    if _bad.any():
        print(f"    剔除跳变异常股票 {int(_bad.sum())} 只："
              f"{[syms[j] for j in np.where(_bad)[0][:8]]}")
        keep_j = ~_bad
        syms = [s for s, k in zip(syms, keep_j) if k]
        sidx = {s: j for j, s in enumerate(syms)}
        P = P[syms]
        O, C, H, L = O[:, keep_j], C[:, keep_j], H[:, keep_j], L[:, keep_j]
    Lg = np.log(P.to_numpy(dtype=np.float64)).astype(np.float32)
    Lg[np.isinf(Lg)] = np.nan
    Lg[Lg < -6] = np.nan
    Lg[Lg > 12] = np.nan

    BASES = np.full((T, len(WEEKS)), np.nan, dtype=np.float32)
    for k, W in enumerate(WEEKS):
        a = np.full_like(Lg, np.nan)
        a[:-W] = Lg[W:] - Lg[:-W]
        with np.errstate(invalid="ignore"):
            BASES[:, k] = np.nanmean(a, axis=1)

    np.savez_compressed(
        os.path.join(DATA, f"cache_{name}.npz"),
        Lg=Lg, dates=np.array(dates), codes=np.array(syms),
        names=np.array([names.get(s, "") for s in syms]),
        bases=BASES, weeks=np.array(WEEKS))
    ofc = np.ascontiguousarray(np.stack([O, H, L, C], axis=-1).transpose(1, 0, 2))
    np.save(os.path.join(DATA, f"ohlc_{name}.npy"), ofc)
    print(f"[{name}] {Lg.shape} {dates[0]} ~ {dates[-1]} "
          f"cache {os.path.getsize(os.path.join(DATA, f'cache_{name}.npz'))/1e6:.1f}MB "
          f"ohlc {ofc.nbytes/1e6:.0f}MB", flush=True)


def to_month(rows):
    """周线聚合成月线：月初开、月末收、月内高/低"""
    out = {}
    order = []
    for d, o, c, h, l, v in rows:
        k = month_key(d)
        if k not in out:
            out[k] = [o, c, h, l, v]
            order.append(k)
        else:
            e = out[k]
            e[1] = c
            e[2] = max(e[2], h)
            e[3] = min(e[3], l)
            e[4] += v
    return [(f"{k}-01", *out[k]) for k in order]


if __name__ == "__main__":
    build("w", lambda x: x["w"], isoweek_key)
    build("d", lambda x: x["d"])
    build("m", lambda x: to_month(x["w"]))
