# -*- coding: utf-8 -*-
"""为日/周/月三个周期预计算辅助通道：量比、振幅、KDJ(K)、MACD(DIF/收盘)。
存成 (T, N, 4) 的 float16 阵列，供相似度匹配使用。"""
import os, pickle
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
CH = ["vol", "amp", "kdj", "macd"]


def ema(s, n):
    return s.ewm(span=n, adjust=False).mean()


def build(period):
    z = np.load(os.path.join(DATA, f"cache_{period}.npz"), allow_pickle=False)
    codes = [str(x) for x in z["codes"]]
    dates = [str(x) for x in z["dates"]]
    T, N = z["Lg"].shape
    O = np.load(os.path.join(DATA, f"ohlc_{period}.npy"), mmap_mode="r")
    C = np.asarray(O[:, :, 3], dtype=np.float64).T      # (T,N)
    H = np.asarray(O[:, :, 1], dtype=np.float64).T
    L = np.asarray(O[:, :, 2], dtype=np.float64).T

    # ---- 成交量矩阵 ----
    src = pickle.load(open(os.path.join(DATA, "sina_all.pkl"), "rb"))
    didx = {d: i for i, d in enumerate(dates)}
    V = np.full((T, N), np.nan, dtype=np.float64)
    if period == "m":
        # 月线的键必须与 build_cache_v2 完全一致：那里是 `month_key(d)` = "YYYY-MM"（"2026-12"），
        # 而这里原来拼的是 `month_key + "-01"`。V60 把月线标签改成"该月最后一个交易日"之后，
        # 两处彻底对不上 → 成交量矩阵**全 NaN** → 量比通道有效率 0%（而且不报错）。
        def month_key(d):
            return d[:7]
        for j, s in enumerate(codes):
            r = src.get(s)
            if not r:
                continue
            acc = {}
            for row in r["d"]:                  # 月成交量从**日线**累加（与月线 OHLC 同源）
                k = month_key(row[0])
                acc[k] = acc.get(k, 0.0) + (row[5] if len(row) > 5 else 0.0)
            for k, v in acc.items():
                i = didx.get(k)
                if i is not None:
                    V[i, j] = v
    else:
        key = period
        if period == "w":
            import datetime
            def kfn(d):
                y, m, dd = map(int, d.split("-"))
                w = datetime.date(y, m, dd).isocalendar()
                return "%dW%02d" % (w[0], w[1])
        else:
            kfn = lambda d: d
        for j, s in enumerate(codes):
            r = src.get(s)
            if not r:
                continue
            for row in r[key]:
                i = didx.get(kfn(row[0]))
                if i is not None:
                    V[i, j] = row[5] if len(row) > 5 else np.nan

    # ---- 量比 ----
    vols = pd.DataFrame(V, columns=codes)
    vr = np.array((vols / vols.rolling(20, min_periods=5).mean()).to_numpy(), dtype=np.float64)
    vr[~np.isfinite(vr)] = np.nan

    # ---- 振幅 ----
    amp = (H - L) / C
    amp[~np.isfinite(amp)] = np.nan

    # ---- KDJ ----
    dfc = pd.DataFrame(C, columns=codes)
    dfh = pd.DataFrame(H, columns=codes)
    dfl = pd.DataFrame(L, columns=codes)
    llv = dfl.rolling(9, min_periods=3).min()
    hhv = dfh.rolling(9, min_periods=3).max()
    rng = (hhv - llv).replace(0, np.nan)
    rsv = (dfc - llv) / rng * 100
    k = rsv.ewm(alpha=1 / 3, adjust=False).mean().to_numpy()

    # ---- MACD（DIF/收盘，消除价位） ----
    dif = (ema(dfc, 12) - ema(dfc, 26)) / dfc
    macd = dif.to_numpy()

    F = np.stack([vr, amp, k, macd], axis=-1).astype(np.float16)   # (T,N,4)
    F = np.ascontiguousarray(F.transpose(1, 0, 2))                  # (N,T,4)
    out = os.path.join(DATA, f"feat_{period}.npy")
    np.save(out, F)
    print(f"[{period}] feat {F.shape} {os.path.getsize(out)/1e6:.0f}MB "
          f"有效比例 " + " ".join(f"{ch}={np.isfinite(F[:,:,i]).mean()*100:.0f}%"
                                  for i, ch in enumerate(CH)), flush=True)


if __name__ == "__main__":
    for p in ("w", "d", "m"):
        build(p)
