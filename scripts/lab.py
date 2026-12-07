# -*- coding: utf-8 -*-
"""离线实验台：同一个候选池，换不同的「怎么把相似片段汇总成预测」，看哪个更准。

只算一次各通道相关度，然后对所有变体做轻量重排，所以加变体几乎不要钱。

用法：
    python scripts/lab.py [模板数] [周期] [模板长度] [种子]
"""
import os, sys, time
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS, CHANNELS, price_gate

PERIOD, L = "w", 52
THR = 0.85
W_LIST = None      # 由模板长度决定
FIELDS = ["price", "vol", "amp", "kdj", "macd", "mkt"]


# ---------- 通用小工具 ----------
def rankdata(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(1, len(x) + 1, dtype=float)
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return float("nan")
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def wmedian(v, w):
    o = np.argsort(v)
    v, w = v[o], w[o]
    c = np.cumsum(w)
    if c[-1] <= 0:
        return float(np.median(v))
    return float(v[np.searchsorted(c, c[-1] / 2.0)])


# ---------- 候选池 ----------
def parts_for(d, j0, i0, i1, L, w):
    t = d.Lg[i0:i1 + 1, j0].astype(np.float64)
    if not np.isfinite(t).all():
        return None
    sdv = t.std()
    if sdv <= 0:
        return None
    z = ((t - t.mean()) / sdv).astype(np.float32)
    sd, valid = d.sd(L)
    keep = sd.shape[0] - max(W_LIST)
    if keep <= 10:
        return None
    Win = sliding_window_view(d.x, L, axis=0)
    LOW = price_gate(THR)
    ci, si, cp = [], [], []
    for b0 in range(0, d.N, 96):
        b1 = min(b0 + 96, d.N)
        Wb = np.ascontiguousarray(Win[:keep, b0:b1, :].transpose(1, 0, 2))
        dots = Wb.reshape(b1 - b0, keep, L) @ z
        with np.errstate(invalid="ignore", divide="ignore"):
            c = dots / (L * sd[:keep, b0:b1].T)
        c[~valid[:keep, b0:b1].T] = -2.0
        a, b = np.where(c >= LOW)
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
        if w.get(ch, 0.0) <= 0:
            continue
        zt = d.tmpl_z(j0, i0, i1, chi)
        if zt is not None:
            parts[ch] = d.ch_corr(chi, ci, si, L, zt)
    parts["mkt"] = d.mkt_sim(i1, si)
    return parts, si, ci


def composite(parts, w, n):
    num = np.zeros(n); den = np.zeros(n)
    for ch in FIELDS:
        wc = float(w.get(ch, 0.0))
        if wc <= 0 or ch not in parts:
            continue
        arr = parts[ch]
        ok = np.isfinite(arr)
        num[ok] += wc * arr[ok].astype(np.float64)
        den[ok] += wc
    return np.where(den > 0, num / np.maximum(den, 1e-12), -2.0)


# ---------- 变体：给定候选池，返回选中的索引 ----------
def variants(parts, score):
    n = len(score)
    order = np.argsort(-score)
    pc = parts["price"]
    out = {}
    for k in (100, 300, 500, 1000):
        out[f"等权 top{k}"] = order[:k]
    out["价格排序 top300"] = np.argsort(-pc)[:300]
    strict = np.where(pc >= 0.80)[0]
    out["价格≥0.80 top300"] = strict[np.argsort(-score[strict])][:300]
    out["综合分 top300（现状）"] = order[:300]
    return out


def main(N=120, period="w", L=52, seed=1234):
    global PERIOD, W_LIST
    PERIOD = period
    E = Engine(period)
    d = E.get(period)
    w = PRESETS["heavy"]
    hz = max(10, int(min(L, d.T - L - 50)))
    W_LIST = tuple(sorted({max(1, int(round(L / 4))), max(2, int(round(L / 2))),
                           max(3, int(round(L * 3 / 4))), hz}))
    print("预测周期 W =", W_LIST, flush=True)

    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    # 变体 → {W: [(pred, act, lo, hi), ...]}
    store = {}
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
        vs = variants(parts, score)
        # 加权的候选（用分数做权重，稍后算加权中位）
        for name, sel in vs.items():
            for W in W_LIST:
                good = sel[(si[sel] + W) < d.T]
                if len(good) < 30:
                    continue
                e, j = si[good], ci[good]
                fv = np.expm1(d.Lg[e + W, j] - d.Lg[e, j]) * 100
                act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
                if not np.isfinite(act):
                    continue
                rec = (float(np.median(fv)), act,
                       float(np.percentile(fv, 10)), float(np.percentile(fv, 90)))
                store.setdefault(name, {}).setdefault(W, []).append(rec)
                if name == "综合分 top300（现状）":
                    rec2 = (wmedian(fv, np.clip(score[good] - score[good].min() + 1e-3, 1e-3, None)),
                            act, float(np.percentile(fv, 10)), float(np.percentile(fv, 90)))
                    store.setdefault("分数加权中位 top300", {}).setdefault(W, []).append(rec2)
        done += 1
        if done % 30 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== 模板 {done} 个，{period} 周期，模板 {L} 期，种子 {seed}，"
          f"用时 {time.time()-t0:.0f}s，预测周期 {W_LIST} ===\n")
    for W in W_LIST:
        print(f"--- 之后 {W} 期 ---")
        print(f"{'变体':<22}{'MAE':>8}{'方向命中':>10}{'相关':>8}{'80%覆盖':>10}")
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
            print(f"{name:<22}{mae:8.1f}{hit:9.1f}%{cor:8.3f}{cov:9.1f}%")
        print()


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 120,
         a[1] if len(a) > 1 else "w",
         int(a[2]) if len(a) > 2 else 52,
         int(a[3]) if len(a) > 3 else 1234)
