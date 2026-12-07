# -*- coding: utf-8 -*-
"""实验台 2：状态通道（当时处境像不像）+ 重叠去重（同一波行情只算一次）。

状态通道四个量（结束时点 e）：
  pos60  价格相对 60 期均线的位置（log 差）
  dd120  相对过去 120 期最高点的回撤（log 差）
  mom20  过去 20 期涨幅
  vol20  过去 20 期收益波动

用法：
    python scripts/state_lab.py [模板数] [种子]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
sys.path.insert(0, HERE)
from engine import Engine, PRESETS
import lab
from lab import parts_for, composite, wmedian, spearman  # noqa

STATE_SPAN = {"pos": 60, "dd": 120, "mom": 20, "vol": 20}


def roll_max(x, k):
    """nan-safe 滚动最大值，x: (T,N)，NaN 视为 -inf。返回 (T,N)。"""
    T = x.shape[0]
    nb = T // k
    if nb == 0:
        return np.full_like(x, -np.inf)
    xr = x[:nb * k].reshape(nb, k, -1).copy()
    xr[~np.isfinite(xr)] = -np.inf
    pref = np.maximum.accumulate(xr, axis=1)
    suff = np.maximum.accumulate(xr[:, ::-1], axis=1)[:, ::-1]
    out = np.full_like(x, -np.inf)
    idx = np.arange(nb * k)
    b, o = idx // k, idx % k
    out[:nb * k] = pref[b, o]
    cross = (o <= k - 2) & (b > 0)
    if cross.any():
        tc = idx[cross]
        bb, oo = tc // k, tc % k
        out[tc] = np.maximum(out[tc], suff[bb - 1, oo + 1])
    return out


def state_mats(d):
    """(T, N, 4) 状态量矩阵，已按每个时点做截面 z-score。"""
    Lg = d.Lg.astype(np.float64)
    T, N = Lg.shape
    s = STATE_SPAN
    C1 = np.vstack([np.zeros((1, N)), np.cumsum(np.nan_to_num(Lg, nan=0.0), axis=0)])
    CM = np.vstack([np.zeros((1, N)), np.cumsum(np.isfinite(Lg).astype(np.float64), axis=0)])
    out = np.full((T, N, 4), np.nan)
    k = s["pos"]
    ma = (C1[k:] - C1[:-k]) / np.maximum(CM[k:] - CM[:-k], 1e-9)   # 对齐 t = k-1 ..
    out[k - 1:, :, 0] = np.where(np.isfinite(Lg[k - 1:]), Lg[k - 1:] - ma, np.nan)
    k = s["dd"]
    mx = roll_max(Lg, k)
    out[:, :, 1] = np.where(np.isfinite(Lg) & np.isfinite(mx), Lg - mx, np.nan)
    k = s["mom"]
    out[k:, :, 2] = Lg[k:] - Lg[:-k]
    k = s["vol"]
    r = np.full_like(Lg, np.nan)
    r[1:] = Lg[1:] - Lg[:-1]
    R1 = np.vstack([np.zeros((1, N)), np.cumsum(np.nan_to_num(r, nan=0.0), axis=0)])
    R2 = np.vstack([np.zeros((1, N)), np.cumsum(np.nan_to_num(r, nan=0.0) ** 2, axis=0)])
    RN = np.vstack([np.zeros((1, N)), np.cumsum(np.isfinite(r).astype(np.float64), axis=0)])
    mu = (R1[k:] - R1[:-k]) / np.maximum(RN[k:] - RN[:-k], 1e-9)
    var = np.maximum((R2[k:] - R2[:-k]) / np.maximum(RN[k:] - RN[:-k], 1e-9) - mu * mu, 0)
    out[k - 1:, :, 3] = np.where((RN[k:] - RN[:-k]) > k * 0.8, np.sqrt(var), np.nan)
    with np.errstate(invalid="ignore"):
        mu = np.nanmean(out, axis=1, keepdims=True)
        sdv = np.nanstd(out, axis=1, keepdims=True) + 1e-9
    return (out - mu) / sdv


def state_sim(S, i1, ci, si):
    a = S[i1][np.asarray(ci)]
    b = S[np.asarray(si), np.asarray(ci)]
    d2 = np.nansum((a - b) ** 2, axis=1)
    sim = np.exp(-np.sqrt(d2) / 2.0)
    sim[~np.isfinite(a).all(axis=1) | ~np.isfinite(b).all(axis=1)] = np.nan
    return sim


def dedup(order, ci, si, L, ov=0.5, cap=3000):
    """按顺序贪心挑，同一只股票与已选片段重叠超过 ov*L 的跳过"""
    sel, seen = [], {}
    for k in order[:cap]:
        c, st = int(ci[k]), int(si[k]) - L + 1
        hit = False
        for s0 in seen.get(c, ()):
            if min(st + L, s0 + L) - max(st, s0) > ov * L:
                hit = True
                break
        if hit:
            continue
        sel.append(k)
        seen.setdefault(c, []).append(st)
    return np.array(sel, dtype=int)


def run(N=120, seed=1234):
    E = Engine("w")
    d = E.get("w")
    w = PRESETS["heavy"]
    L = 52
    W_LIST = (13, 26, 52)
    lab.W_LIST = W_LIST          # parts_for 用它做「之后还有完整周期」的截断
    print("计算状态矩阵…", flush=True)
    t0 = time.time()
    S = state_mats(d)
    print("状态矩阵 %s 用时 %.0fs" % (S.shape, time.time() - t0), flush=True)

    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    store = {}
    dupcnt = []
    done, t0 = 0, time.time()
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < L + max(W_LIST) + 30:
            continue
        lo, hi = int(ok[0]) + L, int(ok[-1]) - max(W_LIST)
        if hi <= lo:
            continue
        i1 = int(rng.integers(lo, hi))
        got = parts_for(d, j0, i1 - L + 1, i1, L, w)
        if got is None:
            continue
        parts, si, ci = got
        score = composite(parts, w, len(ci))
        ss = np.nan_to_num(state_sim(S, i1, ci, si), nan=0.0)

        order = np.argsort(-score)
        mix25 = 0.75 * score + 0.25 * ss
        mix45 = 0.55 * score + 0.45 * ss
        o25, o45 = np.argsort(-mix25), np.argsort(-mix45)
        d50 = dedup(order, ci, si, L, 0.5)
        d25 = dedup(order, ci, si, L, 0.25)
        dp50 = dedup(o25, ci, si, L, 0.5)

        variants = {
            "等权 top300（现状）": (order[:300], None),
            "加权中位 top300": (order[:300], "score"),
            "等权 top100": (order[:100], None),
            "状态混合25 top300": (o25[:300], None),
            "状态混合45 top300": (o45[:300], None),
            "状态混合25 加权中位": (o25[:300], "score"),
            "去重50 top300": (d50[:300], None),
            "去重50 加权中位": (d50[:300], "score"),
            "去重25 top300": (d25[:300], None),
            "状态混合+去重50 top300": (dp50[:300], None),
        }
        for name, (sel, wmode) in variants.items():
            for W in W_LIST:
                good = sel[(si[sel] + W) < d.T]
                if len(good) < 30:
                    continue
                e, j = si[good], ci[good]
                raw = np.expm1(d.Lg[e + W, j] - d.Lg[e, j]) * 100
                fin = np.isfinite(raw)
                fv = raw[fin]
                act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
                if not np.isfinite(act) or len(fv) < 30:
                    continue
                if wmode == "score":
                    pred = wmedian(fv, np.clip(score[good][fin], 0, None) + 1e-3)
                else:
                    pred = float(np.median(fv))
                store.setdefault(name, {}).setdefault(W, []).append(
                    (pred, act, float(np.percentile(fv, 10)), float(np.percentile(fv, 90))))
        # 统计现状 top300 里同一股票重复了多少
        top = order[:300]
        uniq = len(set(int(x) for x in ci[top]))
        dupcnt.append(1 - uniq / len(top))
        done += 1
        if done % 30 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== 模板 {done} 个，种子 {seed}，"
          f"现状 top300 里重复片段占比 中位 {np.median(dupcnt)*100:.0f}% ===")
    for W in W_LIST:
        print(f"\n--- 之后 {W} 期 ---")
        print(f"{'变体':<24}{'MAE':>8}{'方向命中':>10}{'相关':>8}{'80%覆盖':>10}")
        rows = []
        for name, per in store.items():
            if W not in per or len(per[W]) < 40:
                continue
            arr = np.array(per[W])
            p, a, lo_, hi_ = arr[:, 0], arr[:, 1], arr[:, 2], arr[:, 3]
            rows.append((name, np.mean(np.abs(p - a)), np.mean((p > 0) == (a > 0)) * 100,
                         spearman(p, a), np.mean((a >= lo_) & (a <= hi_)) * 100))
        rows.sort(key=lambda r: r[1])
        for name, mae, hit, cor, cov in rows:
            print(f"{name:<24}{mae:8.1f}{hit:9.1f}%{cor:8.3f}{cov:9.1f}%")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 120, int(a[1]) if len(a) > 1 else 1234)
