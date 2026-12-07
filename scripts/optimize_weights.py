# -*- coding: utf-8 -*-
"""权重优化：六通道权重的随机搜索。

关键优化：不同权重只改变「加权后的排序」，不影响候选池（价格门槛固定）。
所以每个模板只算一次各通道相关度，然后对所有候选权重做轻量重排。

用法：python scripts/optimize_weights.py [模板数] [权重组数]
"""
import os, sys, time
import json
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS, CHANNELS, DEFAULT_W

THR, TOPN = 0.85, 300
E = Engine("w")
FIELDS = ["price", "vol", "amp", "kdj", "macd", "mkt"]


def sample_weights(n, seed=7):
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        p = rng.uniform(0.40, 0.78)
        rest = rng.dirichlet([2.0, 1.2, 1.0, 1.0, 1.2]) * (1 - p)
        w = {"price": p, "vol": rest[0], "amp": rest[1],
             "kdj": rest[2], "macd": rest[3], "mkt": rest[4]}
        out.append(w)
    # 加上当前默认与几个极端对照
    out.append(dict(PRESETS["heavy"]))
    out.append({"price": 1.0, "vol": 0, "amp": 0, "kdj": 0, "macd": 0, "mkt": 0})
    out.append({"price": 0.45, "vol": 0.18, "amp": 0.09, "kdj": 0.09, "macd": 0.09, "mkt": 0.10})
    return out


def parts_for(d, j0, i0, i1, L, hz):
    """返回候选片段的各通道相似度矩阵（不截断，让外层按不同权重重排）"""
    t = d.Lg[i0:i1 + 1, j0].astype(np.float64)
    if not np.isfinite(t).all():
        return None
    sdv = t.std()
    if sdv <= 0:
        return None
    z = ((t - t.mean()) / sdv).astype(np.float32)
    sd, valid = d.sd(L)
    keep = sd.shape[0] - hz
    if keep <= 10:
        return None
    Win = sliding_window_view(d.x, L, axis=0)
    ci, si, cp = [], [], []
    for b0 in range(0, d.N, 96):
        b1 = min(b0 + 96, d.N)
        Wb = np.ascontiguousarray(Win[:keep, b0:b1, :].transpose(1, 0, 2))
        dots = Wb.reshape(b1 - b0, keep, L) @ z
        with np.errstate(invalid="ignore", divide="ignore"):
            c = dots / (L * sd[:keep, b0:b1].T)
        c[~valid[:keep, b0:b1].T] = -2.0
        a, b = np.where(c >= THR)
        if len(a):
            ci.append(a + b0); si.append(b + L - 1); cp.append(c[a, b])
    if not ci:
        return None
    ci = np.concatenate(ci); si = np.concatenate(si); cp = np.concatenate(cp)
    m = ci != j0
    ci, si, cp = ci[m], si[m], cp[m]
    if len(ci) < 500:
        return None
    if len(ci) > 20000:
        kk = np.argpartition(-cp, 20000)[:20000]
        ci, si, cp = ci[kk], si[kk], cp[kk]
    parts = {"price": cp}
    for chi, ch in enumerate(CHANNELS):
        zt = d.tmpl_z(j0, i0, i1, chi)
        if zt is not None:
            parts[ch] = d.ch_corr(chi, ci, si, L, zt)
    parts["mkt"] = d.mkt_sim(i1, si)
    ok = np.isfinite(si + hz)
    good = si + hz < d.T
    return parts, si, ci, good


def main(N=150, NW=200):
    d = E.get("w")
    L = 52
    hz = max(10, int(min(L, d.T - L - 50)))
    weights = sample_weights(NW)
    res = [{"w": w, "hit": [], "mae": [], "cov": []} for w in weights]

    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(999)
    rng.shuffle(codes)
    done, t0 = 0, time.time()
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < L + hz + 30:
            continue
        lo, hi = int(ok[0]) + L, int(ok[-1]) - hz
        if hi <= lo:
            continue
        i1 = int(rng.integers(lo, hi))
        act = float(np.expm1(d.Lg[i1 + hz, j0] - d.Lg[i1, j0])) * 100
        got = parts_for(d, j0, i1 - L + 1, i1, L, hz)
        if got is None:
            continue
        parts, si, ci, good = got
        fwd_all = np.full(len(si), np.nan)
        e, j = si[good], ci[good]
        fwd_all[good] = np.expm1(d.Lg[e + hz, j] - d.Lg[e, j])

        for r in res:
            w = r["w"]
            num = np.zeros(len(ci)); den = np.zeros(len(ci))
            for ch in FIELDS:
                wc = float(w.get(ch, 0.0))
                if wc <= 0 or ch not in parts:
                    continue
                arr = parts[ch]
                okc = np.isfinite(arr)
                num[okc] += wc * arr[okc].astype(np.float64)
                den[okc] += wc
            score = np.where(den > 0, num / np.maximum(den, 1e-12), -2.0)
            idx = np.argpartition(-score, TOPN)[:TOPN]
            fv = fwd_all[idx]
            fv = fv[np.isfinite(fv)] * 100
            if len(fv) < 100:
                continue
            med = float(np.median(fv))
            r["hit"].append((med > 0) == (act > 0))
            r["mae"].append(abs(med - act))
            r["cov"].append(float(np.percentile(fv, 10)) <= act <= float(np.percentile(fv, 90)))
        done += 1
        if done % 25 == 0:
            print(f"{done}/{N}  {time.time()-t0:.0f}s", flush=True)

    rows = []
    for r in res:
        if len(r["hit"]) < 50:
            continue
        rows.append({"w": r["w"], "hit": float(np.mean(r["hit"])) * 100,
                     "mae": float(np.mean(r["mae"])), "cov": float(np.mean(r["cov"])) * 100,
                     "n": len(r["hit"])})
    rows.sort(key=lambda x: -x["hit"])
    print(f"\n模板 {done} 个，权重组合 {len(rows)} 组（按方向命中排序）\n")
    print("%-4s %7s %7s %7s  权重（价格/量能/振幅/KDJ/MACD/环境）" % ("#", "方向命中", "区间覆盖", "误差"))
    for i, r in enumerate(rows[:12]):
        w = r["w"]
        print("%-4d %6.1f%% %6.1f%% %6.1fpt  %.2f / %.2f / %.2f / %.2f / %.2f / %.2f" % (
            i + 1, r["hit"], r["cov"], r["mae"],
            w["price"], w["vol"], w["amp"], w["kdj"], w["macd"], w["mkt"]))
    # 当前默认排第几
    for i, r in enumerate(rows):
        if abs(r["w"]["price"] - 0.60) < 1e-6:
            print("\n当前 heavy 权重排第 %d：命中 %.1f%% 覆盖 %.1f%% 误差 %.1fpt" %
                  (i + 1, r["hit"], r["cov"], r["mae"]))
    print("\n命中率分布：中位 %.1f%%  最好 %.1f%%  最差 %.1f%%" % (
        np.median([r["hit"] for r in rows]), rows[0]["hit"], rows[-1]["hit"]))
    json.dump(rows[:30], open(os.path.join(HERE, "..", "data", "weight_opt.json"), "w"),
              ensure_ascii=False, indent=1)


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 150, int(a[1]) if len(a) > 1 else 200)
