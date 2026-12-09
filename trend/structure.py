# -*- coding: utf-8 -*-
"""V2.9 P0：趋势结构识别（价格结构 + 波动状态 + 量价行为）。

只做**现有 42 个特征里没有的**东西：
  · 摆动结构：高点/低点是否抬高或降低（HH / HL / LH / LL）、摆动点数量
  · 回调结构：最近一次回调的深度、延续长度、回撤比例
  · 突破质量：是否突破前高、有没有假突破
  · 波动状态：ATR 及其历史分位、波动扩张/收缩、上下行波动不对称、跳空、振幅压缩、波动聚集
  · 量价行为：量价相关性、上涨/下跌日的量能差、放量滞涨、缩量回调

已有的 mom5/13/26/60、slope20、dist_ma20/60、dd_from_high、vol_state、volratio、
amp20、breakout、rel_ind 都不重复计算。

阶段标签（主升浪/上涨初期/顶部震荡/下跌趋势/底部反转/横盘）是**规则**判定的，
不是模型预测；它的用途是给"条件化路径生成"分组，以及给页面上一个可解释的标签。

用法：
    python -m trend.structure --period w --code sz300979      # 看单只股票当前结构
    python -m trend.structure --period w --stats             # 看全市场阶段分布
"""
import os
import sys
import argparse
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

STRUCT_NAMES = [
    "st_hh", "st_hl", "st_lh", "st_ll", "st_swings",
    "st_pb_depth", "st_pb_len", "st_retr", "st_pos120",
    "st_atr_pct", "st_atr_rank", "st_vol_exp", "st_vol_asym",
    "st_gap", "st_rng_comp", "st_vol_ac",
    "st_pv_corr", "st_upvol", "st_stall", "st_fbrk",
]

STAGES = ["主升浪", "上涨初期", "顶部震荡", "下跌趋势", "底部反转", "横盘"]

W = 120        # 结构观察窗口
KPIV = 3       # 摆动点分形半宽（前后各 3 根）


def _win(d, i, w=W):
    lo = max(0, i - w + 1)
    return d.Lg[lo:i + 1]


def _pivots(L, k=KPIV):
    """返回 (piv_hi, piv_lo) 布尔矩阵，形状与 L[k:-k] 对齐，True 表示该点是摆动高/低点。"""
    w, n = L.shape
    if w < 2 * k + 3:
        return None, None, 0
    core = L[k:w - k]
    hi = np.ones_like(core, dtype=bool)
    lo = np.ones_like(core, dtype=bool)
    for s in range(1, k + 1):
        hi &= core >= L[k - s:w - k - s]
        hi &= core >= L[k + s:w - k + s]
        lo &= core <= L[k - s:w - k - s]
        lo &= core <= L[k + s:w - k + s]
    return hi, lo, k


def _last_two(P, col):
    """某一列最后一个/倒数第二个 True 的行号（找不到返回 -1）。"""
    idx = np.flatnonzero(P[:, col])
    if idx.size == 0:
        return -1, -1
    if idx.size == 1:
        return int(idx[-1]), -1
    return int(idx[-1]), int(idx[-2])


def _quiet(fn):
    """静音"空切片 / 全 NaN 切片"这类 RuntimeWarning。

    次新股、长期停牌的列在这些 nan-reduction 上必然触发（`Mean of empty slice`、
    `All-NaN slice encountered`、`Degrees of freedom <= 0`），每次请求刷 5 条，
    而结果本来就是 NaN（下游会当缺失处理）。其它模块早就用 catch_warnings 静音了，
    这里漏了（`_srv.log` 里全是它）。
    """
    def wrap(*a, **kw):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return fn(*a, **kw)
    wrap.__name__ = fn.__name__
    wrap.__doc__ = fn.__doc__
    return wrap


@_quiet
def struct_feats(d, i, cols=None):
    """给定日期的结构特征矩阵（N, F）；cols 可限制只算部分股票（索引）。"""
    L = _win(d, i)
    w, N = L.shape
    if cols is not None:
        L = L[:, cols]
        N = L.shape[1]
    close = L[-1]
    eps = 1e-9
    out = np.zeros((N, len(STRUCT_NAMES)), dtype=np.float32)
    mu = lambda a: np.nanmean(a, axis=0)

    ret1 = np.diff(L, axis=0) if w > 1 else np.zeros((1, N))
    hi_px = np.nanmax(L, axis=0)
    lo_px = np.nanmin(L, axis=0)
    rng = np.maximum(hi_px - lo_px, eps)
    # （这里原来有一行 `dd = close / hi_px - 1.0`，算完从未使用，已删）
    out[:, 8] = (close - lo_px) / rng                              # st_pos120
    out[:, 4] = 0.0

    # 摆动结构
    piv_hi, piv_lo, k = _pivots(L)
    if piv_hi is not None:
        m = piv_hi.shape[0]
        for c in range(N):
            li, pi = _last_two(piv_hi, c)
            lj, pj = _last_two(piv_lo, c)
            vh = []
            if li >= 0:
                vh.append(L[k + li, c])
            if pi >= 0:
                vh.append(L[k + pi, c])
            vl = []
            if lj >= 0:
                vl.append(L[k + lj, c])
            if pj >= 0:
                vl.append(L[k + pj, c])
            hh = hl = lh = ll = 0.0
            if len(vh) == 2:
                hh = 1.0 if vh[0] > vh[1] else 0.0
                lh = 1.0 - hh
            if len(vl) == 2:
                hl = 1.0 if vl[0] > vl[1] else 0.0
                ll = 1.0 - hl
            out[c, 0], out[c, 1], out[c, 2], out[c, 3] = hh, hl, lh, ll
            out[c, 4] = float(np.count_nonzero(piv_hi[:, c]) + np.count_nonzero(piv_lo[:, c])) / 10.0
            # 回调：最后一个摆动高点之后的最低点
            if li >= 0:
                seg = L[k + li:, c]
                out[c, 6] = float(seg.size) / w
                if seg.size:
                    low_after = float(np.nanmin(seg))
                    h = float(L[k + li, c])
                    out[c, 5] = (low_after - h)                 # 负数=回调深度（log）
            # 回撤比例：上一段上涨（前低→本高）被吃掉多少
            if li >= 0 and pi >= 0 and pj >= 0:
                leg = float(L[k + li, c] - L[k + pj, c])
                if abs(leg) > eps:
                    out[c, 7] = (float(L[k + li, c] - np.nanmin(L[k + li:, c])) / abs(leg))
            # 假突破：最近 5 根内突破过前高、现在又跌回
            if li >= 0 and w - k - li > 1:
                prior_hi = float(L[k + pi, c]) if pi >= 0 else float(np.nanmax(L[:k + li, c]))
                recent = L[max(0, w - 5):, c]
                cl = float(close[c])
                if np.nanmax(recent) > prior_hi > 0 and cl < prior_hi:
                    out[c, 19] = 1.0

    # 波动状态
    tr = np.abs(ret1)
    atr14 = mu(tr[-14:]) if tr.shape[0] >= 14 else mu(tr)
    out[:, 9] = atr14 * 100
    if tr.shape[0] >= 40:
        hist = np.array([mu(tr[max(0, t - 13):t + 1]) for t in range(tr.shape[0])])
        out[:, 10] = (hist <= atr14[None, :]).mean(axis=0)
    if tr.shape[0] >= 60:
        s20 = np.nanstd(ret1[-20:], axis=0)
        s60 = np.nanstd(ret1[-60:], axis=0)
        out[:, 11] = s20 / np.maximum(s60, eps)
        up = ret1[-60:] > 0
        dn = ret1[-60:] < 0
        a_up = np.where(up, np.abs(ret1[-60:]), np.nan)
        a_dn = np.where(dn, np.abs(ret1[-60:]), np.nan)
        with np.errstate(invalid="ignore"):
            out[:, 12] = np.nanmean(a_up, axis=0) / np.maximum(np.nanmean(a_dn, axis=0), eps)
        # 波动聚集：|r| 的一阶自相关
        a = np.abs(ret1[-60:])
        a0, a1 = a[:-1], a[1:]
        c0 = a0 - np.nanmean(a0, axis=0)
        c1 = a1 - np.nanmean(a1, axis=0)
        den = np.sqrt(np.nansum(c0 ** 2, 0) * np.nansum(c1 ** 2, 0))
        out[:, 15] = np.where(den > eps, np.nansum(c0 * c1, 0) / np.maximum(den, eps), 0)
    # OHLC / 量比：d.ohlc 是 (N,T,4)=开高低收原价，d.feat[...,0] 是量比
    lo_i = max(0, i - w + 1)
    try:
        O = d.ohlc[:, lo_i:i + 1, 0].T
        Hh = d.ohlc[:, lo_i:i + 1, 1].T
        Ll = d.ohlc[:, lo_i:i + 1, 2].T
        Cc = d.ohlc[:, lo_i:i + 1, 3].T
        if cols is not None:
            O, Hh, Ll, Cc = O[:, cols], Hh[:, cols], Ll[:, cols], Cc[:, cols]
        m = O.shape[0]
        prev_c = np.vstack([Cc[:1], Cc[:-1]])
        tr_true = np.maximum.reduce([Hh - Ll, np.abs(Hh - prev_c), np.abs(Ll - prev_c)])
        trn = tr_true / np.maximum(Cc, eps)
        atr14n = mu(trn[-14:])
        out[:, 9] = atr14n * 100                       # ATR（相对收盘价，%）
        if m >= 40:
            hist = np.array([mu(trn[max(0, t - 13):t + 1]) for t in range(m)])
            out[:, 10] = (hist <= atr14n[None, :]).mean(axis=0)
        if m > 1:
            gap = np.abs(np.log(np.maximum(O[1:], eps) / np.maximum(Cc[:-1], eps)))
            out[:, 13] = np.nanmean(gap[-20:], axis=0) / np.maximum(atr14n, eps)
        if m >= 60:
            amp = (Hh - Ll) / np.maximum(Cc, eps)
            out[:, 14] = mu(amp[-10:]) / np.maximum(mu(amp[-60:]), eps)
    except Exception:
        pass
    # 量价行为（量比通道）
    try:
        VR = d.feat[:, lo_i:i + 1, 0].T
        if cols is not None:
            VR = VR[:, cols]
        if VR.shape[0] == L.shape[0] and VR.shape[0] >= 60:
            v20 = np.maximum(VR[-20:], eps)
            r20 = ret1[-20:]
            dv = np.diff(np.log(v20), axis=0)
            rr = r20[1:]
            c0 = dv - np.nanmean(dv, axis=0)
            c1 = rr - np.nanmean(rr, axis=0)
            den = np.sqrt(np.nansum(c0 ** 2, 0) * np.nansum(c1 ** 2, 0))
            out[:, 16] = np.where(den > eps, np.nansum(c0 * c1, 0) / np.maximum(den, eps), 0)
            upm = ret1[-20:] > 0
            dnm = ret1[-20:] < 0
            vu = np.where(upm, v20, np.nan)
            vd = np.where(dnm, v20, np.nan)
            with np.errstate(invalid="ignore"):
                out[:, 17] = np.nanmean(vu, axis=0) / np.maximum(np.nanmean(vd, axis=0), eps)
            big = v20 > 1.5
            stall = big & (np.abs(r20) < 0.5 * np.maximum(atr14, eps)[None, :])
            out[:, 18] = stall.sum(axis=0) / 10.0
    except Exception:
        pass
    return out


@_quiet
def stage_of(d, i, cols=None, feats=None):
    """规则判定趋势阶段（返回字符串数组）。只用 as_of 之前的数据。

    阈值都用"这只股票自己的波动"做单位（回撤 / ATR·√20），避免牛熊环境下
    固定百分比阈值把绝大多数股票都判成同一个状态。

    feats：可以传入已经算好的 `struct_feats(d, i, cols)`，避免重复计算（调用方常有）。
    """
    L = _win(d, i)
    if cols is not None:
        L = L[:, cols]
    n = L.shape[1]
    close = L[-1]
    ma20 = np.nanmean(L[-20:], axis=0)
    ma60 = np.nanmean(L[-60:], axis=0) if L.shape[0] >= 60 else ma20
    hi = np.nanmax(L, axis=0)
    # L 是**对数价**（d.Lg = ln(price)），所以距离必须用对数差，不能做算术比。
    # 旧写法 close/hi - 1 = ln(P)/ln(Hi) - 1 与价位强相关：
    # 同样 -20% 的真实回撤，3 元股算出 -0.169、300 元股算出 -0.038（差 4.4 倍），
    # 再与 unit = atr·√20（真·对数单位）比阈值，于是低价股更容易被判"下跌趋势"
    # （实测按价位分层：0~5 元 62% 下跌趋势 / 15~50 元 82% 横盘）。
    dd = close - hi                                          # 距窗口高点（log）
    r20 = (close - L[-21]) if L.shape[0] > 21 else np.zeros(n)   # 近 20 期收益（log）
    f = feats if feats is not None else struct_feats(d, i, cols)
    hh, hl, lh, ll = f[:, 0] > 0.5, f[:, 1] > 0.5, f[:, 2] > 0.5, f[:, 3] > 0.5
    vol_exp = f[:, 11]
    atr = np.maximum(f[:, 9] / 100.0, 1e-4)                  # 相对 ATR
    unit = atr * np.sqrt(20)                                 # 20 日尺度
    with np.errstate(divide="ignore", invalid="ignore"):
        ddn = np.where(unit > 0, dd / unit, 0.0)             # 回撤 / 20日波动
        rdn = np.where(unit > 0, r20 / unit, 0.0)
    up_trend = ma20 > ma60
    lab = np.full(n, "", dtype=object)

    def put(mask, name):
        sel = mask & (lab == "")
        lab[sel] = name

    # 优先级从强到弱，先到先得（每个状态只在自己最有把握的地方认领）
    #
    # 阈值单位是 `unit = ATR·√20`（真·对数单位）。V3.6 修掉"把对数价当价格做算术比"
    # 之后，dd/r20 的幅度回到真实量级（|ddn| 中位从 0.46 变成 1.45，约 3 倍），
    # 所以阈值必须同步放大，否则 −0.8 这条会被 69% 的股票命中（修完当天实测
    # 下跌趋势 69%、横盘 12%，等于对三分之二的市场说同一句话）。
    # 这里按"跨价位、跨日期都保持原设计的判别力"重标：整体乘 2.5。
    # 实测（周线 6 个日期）：横盘 48~64%、下跌趋势 13~21%、上涨初期 5~27%、
    # 顶部震荡 4~16%、主升浪 4~21%，与 docs/experiments.md 记录的分布同量级。
    put((~up_trend) & (lh | ll) & (ddn < -2.0), "下跌趋势")
    put((ddn < -5.0) & (rdn > 2.5) & hl, "底部反转")
    put(up_trend & hh & hl & (ddn > -2.5), "主升浪")
    put(up_trend & (lh | ll) & (ddn > -3.8) & (vol_exp > 1.10), "顶部震荡")
    put(up_trend & (ddn <= -2.5), "上涨初期")
    put((~up_trend) & hl & (rdn > 0), "上涨初期")
    put((np.abs(rdn) < 2.5) & (np.abs(ddn) < 3.0) & (vol_exp < 1.15), "横盘")
    lab[lab == ""] = "横盘"          # 结构不明确的，归到横盘（不硬造类别）
    return lab


MTF_BARS = {"d": [5, 20, 60, 120], "w": [4, 13, 26, 52], "m": [3, 6, 12]}
MTF_LABEL = {"d": ["超短", "短", "中", "长"], "w": ["超短", "短", "中", "长"],
             "m": ["超短", "短", "中", "长"]}


@_quiet
def window_state(d, i, cols, w):
    """单一回看窗口（w 根 K 线）的状态：方向、位置、结构、波动。"""
    L = _win(d, i, max(w + KPIV * 2 + 1, w))
    if cols is not None:
        L = L[:, cols]
    if L.shape[0] < 5:
        n = L.shape[1]
        return dict(ret=np.zeros(n), pos=np.full(n, 0.5), dd=np.zeros(n),
                    hh=np.zeros(n), hl=np.zeros(n), atr=np.zeros(n), n=n)
    seg = L[-min(w, L.shape[0]):]
    close = L[-1]
    hi = np.nanmax(seg, axis=0)
    lo = np.nanmin(seg, axis=0)
    rng = np.maximum(hi - lo, 1e-9)
    atr = np.nanstd(np.diff(L, axis=0)[-min(60, L.shape[0] - 1):], axis=0)
    piv_hi, piv_lo, k = _pivots(L)
    n = close.shape[0]
    hh = np.zeros(n); hl = np.zeros(n)
    if piv_hi is not None:
        for c in range(n):
            li, pi = _last_two(piv_hi, c)
            lj, pj = _last_two(piv_lo, c)
            if li >= 0 and pi >= 0:
                hh[c] = 1.0 if L[k + li, c] > L[k + pi, c] else 0.0
            if lj >= 0 and pj >= 0:
                hl[c] = 1.0 if L[k + lj, c] > L[k + pj, c] else 0.0
    # 与 stage_of 同口径：L 是对数价，收益/回撤用对数差（下游拿 atr·√w 当单位比阈值）
    return dict(ret=close - seg[0],
                pos=(close - lo) / rng, dd=close - hi,
                hh=hh, hl=hl, atr=atr, n=n)


@_quiet
def mtf_states(d, i, code):
    """多周期联动：同一只股票在 短/中/长 三个回看窗口下的状态 + 一致性判断。"""
    j = int(d.idx[code]) if hasattr(d, "idx") else int(code)
    bars = MTF_BARS.get(d.period, [20, 60, 120])
    labels = MTF_LABEL.get(d.period, ["短", "中", "长"])
    out = []
    for w, lab in zip(bars[-3:], labels[-3:]):
        st = window_state(d, i, np.array([j]), w)
        ret = float(st["ret"][0]); unit = float(st["atr"][0]) * np.sqrt(w)
        pos = float(st["pos"][0]); dd = float(st["dd"][0])
        if (ret > 0.2 * unit and pos > 0.5) or ret > 0.7 * unit:
            trend = "上涨"
        elif (ret < -0.2 * unit and pos < 0.5) or ret < -0.7 * unit:
            trend = "下跌"
        else:
            trend = "震荡"
        out.append(dict(label=lab, bars=int(w), trend=trend,
                        # ret / dd 是对数差，展示时换成百分比（expm1 比 ×100 更准）
                        ret_pct=round(float(np.expm1(ret)) * 100, 1),
                        pos_pct=round(pos * 100, 0),
                        dd_pct=round(float(np.expm1(dd)) * 100, 1),
                        hh=bool(st["hh"][0] > 0.5), hl=bool(st["hl"][0] > 0.5)))
    # 一致性
    t3 = [o["trend"] for o in out]
    if len(set(t3)) == 1:
        verdict = ("三个周期一致向上" if t3[0] == "上涨" else
                   ("三个周期一致向下" if t3[0] == "下跌" else "三个周期都在震荡"))
    elif t3[0] == "上涨" and "下跌" in t3[1:]:
        verdict = "短期在涨、中长周期还在跌（反弹，不是反转）"
    elif t3[0] == "下跌" and "上涨" in t3[1:]:
        verdict = "短期在跌、中长周期还在涨（回调，趋势未破）"
    else:
        verdict = "短中长周期不同步（" + "/".join(t3) + "）"
    return dict(period=d.period, items=out, verdict=verdict)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--code", default=None)
    ap.add_argument("--stats", action="store_true")
    a = ap.parse_args()
    from trend.data import TrendData
    td = TrendData(a.period)
    d = td.d
    i = d.T - 1
    if a.code:
        j = int(d.idx[a.code])
        f = struct_feats(d, i, np.array([j]))[0]
        nm = getattr(td, "names", None)
        nm = nm[j] if nm is not None else a.code
        print(f"{a.code} {nm} 结构特征：")
        for nm, v in zip(STRUCT_NAMES, f):
            print(f"  {nm:<12} {v:+.3f}")
        print("阶段：", stage_of(d, i, np.array([j]))[0])
    if a.stats or not a.code:
        lab = stage_of(d, i)
        vals, cnt = np.unique(lab, return_counts=True)
        tot = cnt.sum()
        print(f"\n{a.period} 最新一日阶段分布（{d.dates[i]}，{tot} 只）：")
        for v, c in sorted(zip(vals, cnt), key=lambda x: -x[1]):
            print(f"  {v:<6} {c:>5} 只 ({c / tot * 100:.1f}%)")
