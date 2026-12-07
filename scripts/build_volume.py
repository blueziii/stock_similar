# -*- coding: utf-8 -*-
"""从 sina_all.pkl 抽成交量，聚合成周线矩阵 → data/vlm_w.npy（对齐 cache_w 的 dates/codes）。

用途：算成交额（复权价 × 量）当规模/流动性代理，给多因子做中性化。
不用 valuation.json 的原因：那只是当前时点的快照，拿去做 2006—2024 的历史回测是前视。

用法：python scripts/build_volume.py
"""
import os, pickle, json, datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")


def isoweek_key(d):
    y, m, dd = map(int, d.split("-"))
    w = datetime.date(y, m, dd).isocalendar()
    return "%dW%02d" % (w[0], w[1])


def main():
    z = np.load(os.path.join(DATA, "cache_w.npz"), allow_pickle=False)
    dates = [str(x) for x in z["dates"]]
    codes = [str(x) for x in z["codes"]]
    T, N = len(dates), len(codes)
    sidx = {c: i for i, c in enumerate(codes)}
    didx = {d: i for i, d in enumerate(dates)}
    print(f"目标矩阵 {T} × {N}（{dates[0]} ~ {dates[-1]}）", flush=True)

    raw = pickle.load(open(os.path.join(DATA, "sina_all.pkl"), "rb"))
    k0 = list(raw)[0]
    print(f"原始数据 {len(raw)} 只，结构 {type(raw[k0])}，"
          f"周线行示例 {raw[k0]['w'][0] if raw[k0].get('w') else None}", flush=True)

    V = np.full((T, N), np.nan, dtype=np.float32)
    hit = 0
    for s, obj in raw.items():
        j = sidx.get(s)
        if j is None:
            continue
        acc = {}
        for r in (obj.get("w") or []):
            if len(r) < 6:
                continue
            i = didx.get(isoweek_key(r[0]))
            if i is None:
                continue
            v = r[5]
            if v is None:
                continue
            acc[i] = acc.get(i, 0.0) + float(v)
        if not acc:
            continue
        for i, v in acc.items():
            V[i, j] = v
        hit += 1

    out = os.path.join(DATA, "vlm_w.npy")
    np.save(out, V)
    fin = np.isfinite(V)
    print(f"写入 {out}：覆盖 {hit} 只股票，非空 {fin.mean()*100:.1f}%，"
          f"中位量 {np.nanmedian(V):.0f}", flush=True)


if __name__ == "__main__":
    main()
