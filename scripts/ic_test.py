# -*- coding: utf-8 -*-
"""真正的量化验证：横截面 rank IC + 五档分层收益。

和之前 validate.py 的区别：
- validate.py 是「一个模板一个点」，算的是预测幅度 vs 实际幅度的相关，不是 IC。
- 这里把某个历史时点的全市场股票放在一起，每只股票用同一段长度做模板各预测一次，
  然后在**横截面内**算 rank IC（预测排序 vs 实际收益排序），并按预测值分 5 档看单调性。

防泄漏的关键：
1. 候选片段的「之后 W 期」必须完整发生在 t0 之前（e + W <= t0），否则用的是未来数据。
2. 排除模板股票自身与模板区间重叠的片段。
3. 实际收益只用 t0 → t0+W。

用法：
    python scripts/ic_test.py [时点数] [模板股票数] [候选池股票数] [模板长度]
"""
import os, sys, time
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS, CHANNELS, price_gate

THR = 0.85
TOP_PICK = 30
W_LIST = (13, 26)
TOP = 30
FIELDS = ["price", "vol", "amp", "kdj", "macd", "mkt"]
YEARS = ["2006", "2008", "2010", "2012", "2014", "2016", "2018", "2020", "2022", "2024"]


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
    if ok.sum() < 6:
        return float("nan")
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def pick_t0(d, year):
    """取该年某个周（要有足够历史，也要留出 W 期）"""
    idx = [i for i, s in enumerate(d.dates) if s.startswith(year + "W")]
    if not idx:
        return None
    t0 = idx[0] + 20
    if t0 < 260 or t0 + max(W_LIST) >= d.T:
        return None
    return t0


def predict_one_time(d, t0, L, tmpl_idx, pool_idx, w):
    """在 t0 时点：tmpl_idx 里每只股票做模板，pool_idx 里所有片段当候选。
    返回 {W: (pred 数组, 实际收益数组)}"""
    sdA, validA = d.sd(L)
    Win = sliding_window_view(d.x, L, axis=0)      # (T-L+1, N, L)
    e_max = t0 - max(W_LIST)                        # 候选结束点上限（防泄漏）
    if e_max - L + 1 < 200:
        return None
    keep = e_max - L + 2                            # 可用候选结束点数 e ∈ [L-1, e_max]
    LOW = price_gate(THR)
    T = d.T

    # 模板矩阵
    js, cols = [], []
    for j in tmpl_idx:
        seg = d.Lg[t0 - L + 1:t0 + 1, j].astype(np.float64)
        if not np.isfinite(seg).all():
            continue
        s = seg.std()
        if s <= 0:
            continue
        js.append(j)
        cols.append((seg - seg.mean()) / s)
    if len(js) < 50:
        return None
    tmpl_j = np.array(js)
    Z = np.asarray(cols, dtype=np.float32).T        # (L, M)
    M = Z.shape[1]

    cis = [[] for _ in range(M)]
    sis = [[] for _ in range(M)]
    cps = [[] for _ in range(M)]

    B = 400          # 候选股票块
    MB = 64          # 模板块
    for b0 in range(0, len(pool_idx), B):
        pb = pool_idx[b0:b0 + B]
        Wb = np.ascontiguousarray(Win[L - 1:L - 1 + keep, pb, :].transpose(1, 0, 2))
        rows = Wb.reshape(-1, L)
        sdb = (1.0 / (L * sdA[L - 1:L - 1 + keep, pb].T)).reshape(-1).astype(np.float32)
        okb = validA[L - 1:L - 1 + keep, pb].T.reshape(-1)
        for m0 in range(0, M, MB):
            m1 = min(m0 + MB, M)
            dots = rows @ Z[:, m0:m1]
            for m in range(m0, m1):
                col = dots[:, m - m0] * sdb
                col[~okb] = -2.0
                idx = np.nonzero(col >= LOW)[0]
                if idx.size == 0:
                    continue
                jl = idx // keep
                ee = idx % keep + L - 1
                jj = pb[jl]
                # 排除模板股票自身与模板区间重叠的片段
                selfhit = (jj == tmpl_j[m]) & (ee >= t0 - L + 1)
                if selfhit.any():
                    keepm = ~selfhit
                    jj, ee, cc = jj[keepm], ee[keepm], col[idx[keepm]]
                else:
                    cc = col[idx]
                if jj.size == 0:
                    continue
                cis[m].append(jj)
                sis[m].append(ee)
                cps[m].append(cc.astype(np.float32))

    preds = {W: np.full(M, np.nan) for W in W_LIST}
    p10s = {W: np.full(M, np.nan) for W in W_LIST}
    p90s = {W: np.full(M, np.nan) for W in W_LIST}
    acts = {W: np.full(M, np.nan) for W in W_LIST}
    bases = {W: np.full(M, np.nan) for W in W_LIST}     # 实际的大盘中位收益（只用于评估）
    SIG = np.full(M, np.nan)                            # 个股模板期内的周收益波动（%）
    base_arr = {W: d.base_at(W) for W in W_LIST}
    S = {W: {k: np.full(M, np.nan) for k in
             ("med_b", "p10_b", "p90_b", "sd_b", "med_e", "p10_e", "p90_e", "sd_e", "sd_r")}
         for W in W_LIST}
    for m in range(M):
        if not cis[m]:
            continue
        ci = np.concatenate(cis[m]); si = np.concatenate(sis[m]); cp = np.concatenate(cps[m])
        if len(ci) > 8000:
            kk = np.argpartition(-cp, 8000)[:8000]
            ci, si, cp = ci[kk], si[kk], cp[kk]
        if len(ci) < 100:
            continue
        parts = {"price": cp}
        for chi, ch in enumerate(CHANNELS):
            zt = d.tmpl_z(int(tmpl_j[m]), t0 - L + 1, t0, chi)
            if zt is None:
                continue
            parts[ch] = d.ch_corr(chi, ci, si, L, zt)
        ms = d.mkt_sim(t0, si)
        if np.isfinite(ms).any():
            parts["mkt"] = ms
        num = np.zeros(len(ci)); den = np.zeros(len(ci))
        for ch in FIELDS:
            wc = float(w.get(ch, 0.0))
            if wc <= 0 or ch not in parts:
                continue
            arr = parts[ch]
            ok = np.isfinite(arr)
            num[ok] += wc * arr[ok].astype(np.float64)
            den[ok] += wc
        score = np.where(den > 0, num / np.maximum(den, 1e-12), -2.0)
        sel = np.argsort(-score)[:TOP]
        e, j = si[sel], ci[sel]
        for W in W_LIST:
            ok = e + W < T
            if ok.sum() < 15:
                continue
            ee, jj = e[ok], j[ok]
            fv = np.expm1(d.Lg[ee + W, jj].astype(np.float64)
                          - d.Lg[ee, jj].astype(np.float64)) * 100
            bv = np.expm1(base_arr[W][ee]) * 100        # 该片段之后的全市场中位收益
            fin = np.isfinite(fv) & np.isfinite(bv)
            if fin.sum() < 15:
                continue
            fv, bv = fv[fin], bv[fin]
            ev = fv - bv                                # 该片段的个股超额
            preds[W][m] = float(np.median(fv))
            p10s[W][m] = float(np.percentile(fv, 10))
            p90s[W][m] = float(np.percentile(fv, 90))
            # 拆成「市场基准 + 个股超额」两段，供后面组合区间用
            S[W]["med_b"][m] = float(np.median(bv))
            S[W]["p10_b"][m] = float(np.percentile(bv, 10))
            S[W]["p90_b"][m] = float(np.percentile(bv, 90))
            S[W]["sd_b"][m] = float(np.std(bv))
            S[W]["med_e"][m] = float(np.median(ev))
            S[W]["p10_e"][m] = float(np.percentile(ev, 10))
            S[W]["p90_e"][m] = float(np.percentile(ev, 90))
            S[W]["sd_e"][m] = float(np.std(ev))
            S[W]["sd_r"][m] = float(np.std(fv))
        for W in W_LIST:
            if t0 + W >= T:
                continue
            jm = int(tmpl_j[m])
            a = np.expm1(d.Lg[t0 + W, jm] - d.Lg[t0, jm]) * 100
            acts[W][m] = a if np.isfinite(a) else np.nan
            b0 = float(np.expm1(base_arr[W][t0])) * 100
            bases[W][m] = b0 if np.isfinite(b0) else np.nan
        # 个股自身波动（模板区间内的周收益标准差），用于按个股缩放区间宽度
        seg = d.Lg[t0 - L + 1:t0 + 1, int(tmpl_j[m])].astype(np.float64)
        rr = np.diff(seg)
        if np.isfinite(rr).all() and len(rr) > 5:
            SIG[m] = float(np.std(rr) * 100)
    return tmpl_j, preds, acts, p10s, p90s, S, bases, SIG


def main(n_year=None, n_tmpl=800, n_pool=3000, L=52, seed=2024):
    E = Engine("w")
    d = E.get("w")
    w = PRESETS["heavy"]
    rng = np.random.default_rng(seed)
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng.shuffle(codes)
    pool_all = np.array([d.idx[c] for c in codes])
    tmpl_all = pool_all[:n_tmpl]
    pool_idx = pool_all[:n_pool]

    rows = []
    for year in (YEARS[-n_year:] if n_year else YEARS):
        t0 = pick_t0(d, year)
        if t0 is None:
            continue
        t1 = time.time()
        got = predict_one_time(d, t0, L, tmpl_all, pool_idx, w)
        if got is None:
            print(f"{year} 数据不足，跳过", flush=True)
            continue
        tmpl_j, preds, acts, p10s, p90s, S, bases, SIG = got
        for W in W_LIST:
            p, a = preds[W], acts[W]
            lo_, hi_ = p10s[W], p90s[W]
            bat = bases[W]
            g = S[W]
            ok = (np.isfinite(p) & np.isfinite(a) & np.isfinite(lo_) & np.isfinite(hi_)
                  & np.isfinite(bat))
            if ok.sum() < 100:
                continue
            ic = spearman(p[ok], a[ok])
            q = np.quantile(p[ok], [0.2, 0.4, 0.6, 0.8])
            grp = np.digitize(p[ok], q)
            gmeans = [float(np.mean(a[ok][grp == k])) for k in range(5)]
            cov = float(np.mean((a[ok] >= lo_[ok]) & (a[ok] <= hi_[ok])) * 100)
            rows.append(dict(year=year, t0=t0, act_date=d.dates[min(t0 + W, d.T - 1)],
                             W=W, n=int(ok.sum()), ic=ic, g=gmeans, cov=cov,
                             pm=float(np.mean(p[ok])), am=float(np.mean(a[ok])),
                             psd=float(np.std(p[ok])), asd=float(np.std(a[ok])),
                             act=a[ok], lo=lo_[ok], hi=hi_[ok], med=p[ok],
                             bat=bat[ok],
                             gb=g["med_b"][ok], gsb=g["sd_b"][ok],
                             ge=g["med_e"][ok], gse=g["sd_e"][ok],
                             p10b=g["p10_b"][ok], p90b=g["p90_b"][ok],
                             p10e=g["p10_e"][ok], p90e=g["p90_e"][ok],
                             sig=SIG[ok]))
            print(f"{year}({d.dates[t0]}) W={W:>2} n={ok.sum():>4} IC={ic:+.3f} "
                  f"80%覆盖={cov:5.1f}% Q1..Q5={['%+.1f' % x for x in gmeans]} "
                  f"多空={gmeans[4]-gmeans[0]:+.1f}pt [{time.time()-t1:.0f}s]", flush=True)

    print("\n=== 汇总 ===")
    for W in W_LIST:
        rs = [r for r in rows if r["W"] == W]
        if len(rs) < 3:
            continue
        ics = np.array([r["ic"] for r in rs])
        icm, icsd = ics.mean(), ics.std(ddof=1)
        tstat = icm / (icsd / np.sqrt(len(ics))) if icsd > 0 else float("nan")
        print(f"\nW={W} 期：{len(rs)} 个时点")
        print(f"  rank IC 均值 {icm:+.3f}  标准差 {icsd:.3f}  IC_IR {icm/icsd if icsd>0 else float('nan'):.2f}  "
              f"t 值 {tstat:.2f}  IC>0 占比 {np.mean(ics>0)*100:.0f}%")
        gg = np.array([r["g"] for r in rs])
        gm = gg.mean(axis=0)
        print("  五档平均收益：" + "  ".join(f"Q{i+1} {gm[i]:+.1f}pt" for i in range(5)))
        print(f"  多空（Q5-Q1）平均 {gm[4]-gm[0]:+.1f}pt，"
              f"单调性（Q1<Q2<Q3<Q4<Q5 的时点占比）{np.mean(np.all(np.diff(gg, axis=1) > 0, axis=1))*100:.0f}%")
        pm = np.array([r["pm"] for r in rs]); am = np.array([r["am"] for r in rs])
        psd = np.array([r["psd"] for r in rs]); asd = np.array([r["asd"] for r in rs])
        print(f"  截面预测值标准差 {psd.mean():.1f}pt vs 实际收益标准差 {asd.mean():.1f}pt"
              f"（区分度只到 {psd.mean()/asd.mean()*100:.0f}%）")
        print(f"  ★ 跨时点版（每期均值 vs 每期实际均值）相关 {spearman(pm, am):+.3f}"
              f"  ← 这是「什么时候」的信息，不是「哪只」")
        # 用大样本精确估计区间覆盖率，并给出校准系数
        A = np.concatenate([r["act"] for r in rs])
        LO = np.concatenate([r["lo"] for r in rs])
        HI = np.concatenate([r["hi"] for r in rs])
        MD = np.concatenate([r["med"] for r in rs])
        BAT = np.concatenate([r["bat"] for r in rs])
        GB = np.concatenate([r["gb"] for r in rs])
        GSB = np.concatenate([r["gsb"] for r in rs])
        GE = np.concatenate([r["ge"] for r in rs])
        GSE = np.concatenate([r["gse"] for r in rs])
        P10B = np.concatenate([r["p10b"] for r in rs])
        P90B = np.concatenate([r["p90b"] for r in rs])
        P10E = np.concatenate([r["p10e"] for r in rs])
        P90E = np.concatenate([r["p90e"] for r in rs])

        def cov(lo, hi, act):
            return float(np.mean((act >= lo) & (act <= hi)) * 100)

        print(f"  —— 区间构造方式对比（n={len(A)}，目标 80%）——")
        print(f"    A 现状：相似片段总收益分位            {cov(LO, HI, A):5.1f}%"
              f"  平均宽度 {np.mean(HI-LO):5.1f}pt")
        print(f"    B 大盘分位 + 超额分位（保守相加）      "
              f"{cov(P10B + P10E, P90B + P90E, A):5.1f}%"
              f"  平均宽度 {np.mean(P90B+P90E-P10B-P10E):5.1f}pt")
        cen = GB + GE
        half = 1.2816 * np.sqrt(GSB ** 2 + GSE ** 2)
        print(f"    C 大盘+超额，误差传播 1.28σ         {cov(cen - half, cen + half, A):5.1f}%"
              f"  平均宽度 {np.mean(2*half):5.1f}pt")
        print(f"    D 只预测超额（目标也换成超额）        {cov(P10E, P90E, A - BAT):5.1f}%"
              f"  平均宽度 {np.mean(P90E-P10E):5.1f}pt　← 剔除了大盘不可预知的部分")

        best = None
        for k in np.arange(0.6, 4.01, 0.05):
            lo2 = MD - k * (MD - LO)
            hi2 = MD + k * (HI - MD)
            c2 = cov(lo2, hi2, A)
            if best is None or abs(c2 - 80) < abs(best[1] - 80):
                best = (float(k), float(c2))
        print(f"    现状区间要达标需 k={best[0]:.2f}（覆盖 {best[1]:.1f}%，宽度 "
              f"{np.mean((MD + best[0]*(HI-MD)) - (MD - best[0]*(MD-LO))):.0f}pt）")

        # 按个股自身波动缩放区间宽度（低波股窄、高波股宽）
        SG = np.concatenate([r["sig"] for r in rs])
        med_s = np.nanmedian(SG)
        scale = np.clip(np.where(np.isfinite(SG), SG / max(med_s, 1e-9), 1.0), 0.4, 3.0)
        lo_e = MD - (MD - LO) * scale
        hi_e = MD + (HI - MD) * scale
        print(f"    E 现状区间 × 个股波动缩放            {cov(lo_e, hi_e, A):5.1f}%"
              f"  平均宽度 {np.mean(hi_e-lo_e):5.1f}pt")
        cen2 = GB + GE
        lo_f = cen2 - (cen2 - (P10B + P10E)) * scale
        hi_f = cen2 + ((P90B + P90E) - cen2) * scale
        print(f"    F 大盘+超额区间 × 个股波动缩放        {cov(lo_f, hi_f, A):5.1f}%"
              f"  平均宽度 {np.mean(hi_f-lo_f):5.1f}pt")
        # 波动率分组的覆盖率一致性：好的区间应该在每组都接近 80%
        qq = np.nanquantile(SG, [0.33, 0.67])
        for nm, sel in (("低波", SG <= qq[0]), ("中波", (SG > qq[0]) & (SG <= qq[1])), ("高波", SG > qq[1])):
            if sel.sum() < 50:
                continue
            print(f"       {nm}组（n={sel.sum():>4}）：现状 {cov(LO[sel], HI[sel], A[sel]):5.1f}%"
                  f"　× 波动缩放后 {cov(lo_e[sel], hi_e[sel], A[sel]):5.1f}%")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else None,
         int(a[1]) if len(a) > 1 else 800,
         int(a[2]) if len(a) > 2 else 3000,
         int(a[3]) if len(a) > 3 else 52)







