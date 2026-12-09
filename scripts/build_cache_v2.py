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
    # 每个"桶"（周标签）里真实存在过的最后一个交易日：
    # 周线标签是 ISO 周号（2026W50），直接用它会显示成"该周周五"——当周还没走完时
    # 那就是一个**未来日期**（2026-12-11 > 今天）。这里记下真实最后一根，页面照它显示。
    last_raw = {}
    for s in syms:
        for row in get_series(d[s]):
            k = kf(row[0])
            recs.append((k, s) + tuple(row[1:]))
            prev = last_raw.get(k)
            if prev is None or row[0] > prev:
                last_raw[k] = row[0]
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

    # 停牌补齐：**有上限**。原来 `ffill()` 无期限，停牌/退市后价格被永久延长成恒等值，
    # 假 0 收益会进候选池、进市场广度（disp/up）、进 BASES（实测日线 17,207 个格子
    # "Lg 有值但当日没有 K 线"）。这里让短停牌仍能跨过去，长停牌就留 NaN。
    lim = {"d": 5, "w": 2, "m": 1}.get(name, 5)

    def _prep(a):
        df = pd.DataFrame(a, columns=syms).ffill(limit=lim)
        df = df.where(df > 0)
        df = df.where(df >= 1.0)         # <1 元：退市整理/换板段，整段当缺失
        return df

    P = _prep(C)
    # OHLC 与 Lg 必须用**同一套有效格**，否则会出现"图上有价格、模型里没数据"
    # （原来 <1 元只作用在给 Lg 用的 P 上，ohlc 仍是原始数组，实测 579 格图模型不一致）。
    _okpx = np.isfinite(P.to_numpy())
    Po, Ph, Pl = _prep(O), _prep(H), _prep(L)
    O = np.where(_okpx, Po.to_numpy(), np.nan)
    H = np.where(_okpx, Ph.to_numpy(), np.nan)
    L = np.where(_okpx, Pl.to_numpy(), np.nan)
    C = np.where(_okpx, P.to_numpy(), np.nan)

    # ---- 数据清洗 ----
    # 1) 价格 < 1 元：2014 年后 A 股正常股票不会低于 1 元（退市整理期除外）。
    #    这种价格集中出现在新三板/换板股的历史段，例如 bj920599 同力股份
    #    2018 年做市转让时期是 0.308 元，转北交所后跳到十几元。→ 已在上面 _prep 里处理
    # 2) 复权价里单日跳变超过 50% 不可能出现（涨跌停最宽 20%），一定是换板或复权断裂。
    # 3) 北交所/新三板历史段（做市转让、协议转让、换板）数据不可靠，整只剔除：
    #    例如 bj920599 同力股份 2018 年做市时期价格 0.308 元，转板后跳到十几元。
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

    # 先写 .tmp 再 os.replace：中途失败/被 Ctrl-C 时，正在服务的进程不会读到半个文件，
    # 也不会出现"cache 是新的、ohlc 还是旧的"（两者的 N 不一致 → DataSet 越界 → 随机 500）。
    fp_npz = os.path.join(DATA, f"cache_{name}.npz")
    tmp_npz = os.path.join(DATA, f"cache_{name}.tmp.npz")
    np.savez_compressed(
        tmp_npz,
        Lg=Lg, dates=np.array(dates), codes=np.array(syms),
        names=np.array([names.get(s, "") for s in syms]),
        bases=BASES, weeks=np.array(WEEKS),
        # 每个标签真实对应的最后一个交易日（周线用它，避免把"该周周五"当日期）
        date_last=np.array([last_raw.get(k, k) for k in dates]))
    ofc = np.ascontiguousarray(np.stack([O, H, L, C], axis=-1).transpose(1, 0, 2))
    fp_npy = os.path.join(DATA, f"ohlc_{name}.npy")
    tmp_npy = os.path.join(DATA, f"ohlc_{name}.tmp.npy")
    np.save(tmp_npy, ofc)
    os.replace(tmp_npz, fp_npz)
    os.replace(tmp_npy, fp_npy)
    print(f"[{name}] {Lg.shape} {dates[0]} ~ {dates[-1]} "
          f"cache {os.path.getsize(fp_npz)/1e6:.1f}MB "
          f"ohlc {ofc.nbytes/1e6:.0f}MB", flush=True)


def to_month(rows):
    """把**日线**聚合成月线：月内第一个交易日的开、最后一个交易日的收、月内高低、成交量之和。

    以前是从**周线**聚合，而键取的是"该周最后一个交易日"的月份：一根从 11-30 开始、
    到 12-04 结束的周会被整根算进 12 月，于是 12 月的开盘价其实是 11 月底的价、
    月内最高最低也混了上个月的行情（几乎每个月都会踩）。
    """
    out = {}
    order = []
    last_d = {}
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
        last_d[k] = d                     # 记录该月最后一个真实交易日
    # 标签用**该月最后一个交易日**（不是月初）：月线面板里取事件特征时用的是这个日期，
    # 用月初会漏掉当月全部公告（`date_last` 也因此失去意义）。
    return [(last_d[k], *out[k]) for k in order]


if __name__ == "__main__":
    build("w", lambda x: x["w"], isoweek_key)
    build("d", lambda x: x["d"])
    # 月线从**日线**聚合（从周线聚合会把跨月那一周整体算进一个月 → 月开盘/高低错位），
    # 并且要显式传 `month_key`：`to_month` 返回的日期是"该月最后一个交易日"，
    # 不同股票停牌导致同一个月出现多个末日 → 不按月份归并的话，一个月的行会被拆成好几行
    # （实测 T 从 96 涨到 611，feat 有效率掉到 0%）。
    build("m", lambda x: to_month(x["d"]), month_key)
