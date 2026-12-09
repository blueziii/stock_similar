# -*- coding: utf-8 -*-
"""趋势引擎的数据层：三分类标签 + 五层特征 + 面板组装。

标签（波动率标准化，避免把微小涨跌当趋势）：

    R_t,H = log(P_{t+H}/P_t)
    τ_t   = c · σ_t · √H        σ_t = as_of 时点之前估的单期波动（EWMA，log 收益）
    y     = 2 上涨 (R > τ) / 1 震荡 (|R| ≤ τ) / 0 下跌 (R < −τ)

特征分组（对齐用户提出的 A/B/C/D 消融）：
    A 组：市场 + 行业
    B 组：A + 个股价格/动量
    C 组：B + 量能与相对强度
    D 组：C + 基本面/公告（暂无数据，接口留好）

所有特征都只用 <= as_of 的数据；面板按 stride 抽样以控制内存。
"""
import os
import sys
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "web"))
sys.path.insert(0, ROOT)

from engine import Engine  # noqa: E402
from prediction_v2.data import P2Data  # noqa: E402
from trend.events import get_book, FEATURES as EV_FEATURES  # noqa: E402

CLS_NAMES = {0: "下跌", 1: "震荡", 2: "上涨"}

# 每个特征属于哪个消融组
FEATURE_GROUP = {
    # --- A：市场 ---
    "mkt_mom20": "A", "mkt_mom60": "A", "mkt_disp": "A", "mkt_up": "A",
    "mkt_above": "A", "mkt_amt": "A",
    # --- A：行业 ---
    "ind_mom20": "A", "ind_mom60": "A", "ind_excess13": "A",
    "ind_breadth": "A", "ind_disp": "A", "ind_strength_z": "A",
    # --- B：个股价格/动量 ---
    "mom5": "B", "mom13": "B", "mom26": "B", "mom60": "B",
    "slope20": "B", "dist_ma20": "B", "dist_ma60": "B",
    "dd_from_high": "B", "vol_state": "B",
    # --- C：量能与相对强度 ---
    "volratio": "C", "volratio_chg": "C", "amp20": "C",
    "rel_ind13": "C", "rel_ind26": "C", "breakout": "C",
    # --- D：公告事件（业绩预告） ---
    "ev_net90": "D", "ev_cnt90": "D", "ev_pos90": "D", "ev_neg90": "D",
    "ev_net180": "D", "ev_last_sign": "D", "ev_last_str": "D", "ev_days": "D",
    "ev_fc90": "D", "ev_reduce90": "D", "ev_add90": "D", "ev_buyback90": "D",
    "ev_unlock90": "D", "ev_contract90": "D", "ev_legal90": "D",
}

FEATURE_ORDER = list(FEATURE_GROUP.keys())

# 特征**定义**版本：42 个特征的算法/口径只要改一处就必须 bump。
# 它进 `_panel_sig`，保证"改了特征公式"也会让落盘面板失效——
# 以前签名只比特征**名字**，改口径后面板被静默复用，模型用旧特征训练、推理用新特征（train/serve skew）。
FEATURE_VERSION = "feat-v2-2026-12"

# "一年"折成多少根 K 线：dd_from_high 用它（周线 250 根 = 4.8 年、月线 = 20 年都是手误）
LOOK_HIGH = {"d": 250, "w": 52, "m": 12}


class TrendData:
    """一个周期（d/w）的趋势面板数据视图。"""

    def __init__(self, period="w", engine=None):
        self.period = period
        self.E = engine or Engine(period)
        self.d = self.E.get(period)
        self.p2 = P2Data(period, engine=self.E)
        self.T, self.N = self.d.T, self.d.N

    # ---------- 标签 ----------
    def labels(self, i, H, c=0.5):
        """返回 (y, R, tau, sigma)：y∈{0,1,2}，无效为 -1。只用 <=i 的 σ。"""
        d = self.d
        j_all = np.arange(self.N)
        y = np.full(self.N, -1, dtype=np.int8)
        R = np.full(self.N, np.nan)
        tau = np.full(self.N, np.nan)
        sig = np.full(self.N, np.nan)
        if i + H >= self.T:
            return y, R, tau, sig
        lp0 = d.Lg[i]
        lp1 = d.Lg[i + H]
        R = np.where(np.isfinite(lp0) & np.isfinite(lp1), lp1 - lp0, np.nan)
        # σ：用 (i-L, i] 的 log 收益算 EWMA，逐只股票（这里用滚动 std 近似以提速）
        past = min(250, i)
        if past < 40:
            return y, R, tau, sig
        seg = d.Lg[i - past:i + 1]                      # (past+1, N)
        r = np.diff(seg, axis=0)
        with np.errstate(invalid="ignore"):
            import warnings
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                sig = np.nanstd(r[-120:], axis=0)       # 单期波动（近 120 期）
        tau = c * sig * np.sqrt(H)
        ok = np.isfinite(R) & np.isfinite(tau) & (tau > 0)
        y[ok & (R > tau)] = 2
        y[ok & (np.abs(R) <= tau)] = 1
        y[ok & (R < -tau)] = 0
        return y, R, tau, sig

    # ---------- 特征 ----------
    def market_feats(self, i):
        d = self.d
        out = {}
        if d.mkt is not None:
            row = d.mkt[i]
            for nm, key in (("mom", "mkt_mom20"), ("disp", "mkt_disp"),
                            ("up", "mkt_up"), ("above", "mkt_above"), ("amt", "mkt_amt")):
                v = float(row[{"mom": 0, "disp": 1, "up": 2, "amt": 3, "above": 4}[nm]])
                out[key] = v if np.isfinite(v) else np.nan
        ml = self.p2.mkt_lg
        # 两条动量必须同量纲：原来 `mkt_mom20` 取的是 mkt 通道的"过去 20 期**平均每期**收益"
        # （量级 0.001），而 `mkt_mom60` 是"过去 60 期**累计**收益"（量级 0.26），
        # 同名字段差 20~50 倍，任何"mom20 与 mom60 谁大"的比较都是错的。
        # 这里统一成累计口径（与 ind_mom20/ind_mom60 一致）。
        out["mkt_mom20"] = float(ml[i] - ml[i - 20]) if i >= 20 and np.isfinite(ml[i]) else np.nan
        out["mkt_mom60"] = float(ml[i] - ml[i - 60]) if i >= 60 and np.isfinite(ml[i]) else np.nan
        return out

    # ---------- 行业序列（一次算好，T×K 很小） ----------
    def _prep_ind(self, past=13, look=156):
        if getattr(self, "_indF", None) is not None:
            return self._indF
        p2 = self.p2
        K = len(p2.ind_names)
        T = self.T
        d = self.d
        ind_lg, mkt = p2.ind_lg, p2.mkt_lg
        F = {k: np.full((T, K), np.nan) for k in
             ("mom20", "mom60", "excess13", "ret13", "ret26", "breadth", "disp", "strength_z")}
        for k in range(K):
            a = ind_lg[:, k]
            F["mom20"][20:, k] = a[20:] - a[:-20]
            F["mom60"][60:, k] = a[60:] - a[:-60]
            F["ret13"][13:, k] = a[13:] - a[:-13]
            F["ret26"][26:, k] = a[26:] - a[:-26]
            F["excess13"][13:, k] = F["ret13"][13:, k] - (mkt[13:] - mkt[:-13])
            mem = np.asarray(p2.members[k] if k < len(p2.members) else [], dtype=int)
            if mem.size:
                rr = d.Lg[:, mem]
                r13 = np.full((T, mem.size), np.nan)
                r13[13:] = rr[13:] - rr[:-13]
                # 广度 = 上涨成员 / **有数据的成员**。
                # 原来写 `np.nanmean(r13 > 0, axis=1)`：NaN > 0 得到的是 False 而不是 NaN，
                # 分母变成"全部成员"，于是行业里大量成员还没上市时广度被系统性压向 0
                # （实测 2020-03 偏差中位 −12.3pt、最大 −38.9pt，随成员覆盖率单调收敛到 0）。
                valid = np.isfinite(r13)
                cnt = valid.sum(axis=1)
                up = (r13 > 0).sum(axis=1)          # NaN>0 为 False，等价于只数有效里的上涨
                F["breadth"][:, k] = np.where(cnt > 0, up / np.maximum(cnt, 1), np.nan)
                with np.errstate(invalid="ignore"):
                    import warnings
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        F["disp"][:, k] = np.nanstd(r13, axis=1)
        # 强弱 z：excess13 在过去 look 期内的分位
        ex = F["excess13"]
        for k in range(K):
            for t in range(past + 30, T):
                lo = max(past, t - look)
                h = ex[lo:t + 1, k]
                h = h[np.isfinite(h)]
                if h.size >= 30 and h.std() > 1e-9:
                    F["strength_z"][t, k] = (ex[t, k] - h.mean()) / h.std()
        self._indF = F
        return F

    def industry_feats(self, i, k_of):
        """按股票给出所属行业的状态（广播到每只股票）。"""
        F = self._prep_ind()
        N = self.N
        out = {}
        for name, key in (("ind_mom20", "mom20"), ("ind_mom60", "mom60"),
                          ("ind_excess13", "excess13"), ("ind_breadth", "breadth"),
                          ("ind_disp", "disp"), ("ind_strength_z", "strength_z")):
            v = np.full(N, np.nan, dtype=np.float32)
            row = F[key][i]
            ok = k_of >= 0
            v[ok] = row[k_of[ok]]
            out[name] = v
        return out

    def stock_feats(self, i, k_of):
        d = self.d
        N = self.N
        out = {}
        lp = d.Lg[i].astype(np.float64)

        def ret(k):
            if i < k:
                return np.full(N, np.nan)
            a = d.Lg[i - k].astype(np.float64)
            return np.where(np.isfinite(a) & np.isfinite(lp), lp - a, np.nan)

        out["mom5"], out["mom13"] = ret(5), ret(13)
        out["mom26"], out["mom60"] = ret(26), ret(60)
        # 趋势斜率（近 20 期 log 价格对时间回归，标准化到每期收益量级）
        if i >= 20:
            seg = d.Lg[i - 19:i + 1].astype(np.float64)
            t = np.arange(20) - 9.5
            denom = float((t ** 2).sum())
            ok = np.isfinite(seg).all(axis=0)
            slope = np.full(N, np.nan)
            slope[ok] = (t[:, None] * (seg[:, ok] - seg[:, ok].mean(axis=0))).sum(axis=0) / denom
            out["slope20"] = slope
        else:
            out["slope20"] = np.full(N, np.nan)
        # 均线距离
        for k in (20, 60):
            if i >= k:
                with warnings.catch_warnings():          # 全 NaN 列（次新/长期停牌）不必刷警告
                    warnings.simplefilter("ignore", RuntimeWarning)
                    ma = np.nanmean(d.Lg[i - k + 1:i + 1], axis=0)
                out["dist_ma%d" % k] = np.where(np.isfinite(ma) & np.isfinite(lp), lp - ma, np.nan)
            else:
                out["dist_ma%d" % k] = np.full(N, np.nan)
        # 距离"一年高点"：按**周期**换算根数（日线 250 / 周线 52 / 月线 12）。
        # 旧实现固定 250 根：周线 = 4.8 年、月线 = 20 年，与"一年"无关，
        # 而且和 structure.py（120 根）、path_market.py（已按周期换算）三处口径各不相同。
        look = min(LOOK_HIGH.get(self.period, 250), i + 1)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            hi = np.nanmax(d.Lg[i - look + 1:i + 1], axis=0)
        out["dd_from_high"] = np.where(np.isfinite(hi) & np.isfinite(lp), lp - hi, np.nan)
        # 波动状态（近 120 期 std，与标签用的 σ 一致）
        seg = d.Lg[max(0, i - 120):i + 1].astype(np.float64)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out["vol_state"] = np.nanstd(np.diff(seg, axis=0), axis=0)
        # 量能：量比与量比变化（feat 通道 0 = 量比）
        if d.feat is not None:
            vr = d.feat[:, i, 0].astype(np.float64)   # feat 形状是 (N, T, 4)
            out["volratio"] = vr
            if i >= 5:
                vr5 = d.feat[:, i - 5, 0].astype(np.float64)
                out["volratio_chg"] = np.where(np.isfinite(vr) & np.isfinite(vr5), vr - vr5, np.nan)
            else:
                out["volratio_chg"] = np.full(N, np.nan)
            out["amp20"] = d.feat[:, i, 1].astype(np.float64)
        else:
            for k in ("volratio", "volratio_chg", "amp20"):
                out[k] = np.full(N, np.nan)
        # 相对行业强度（用预计算的行业收益序列）
        F = self._prep_ind()
        r13, r26 = ret(13), ret(26)
        ind13 = np.full(N, np.nan)
        ind26 = np.full(N, np.nan)
        ok = k_of >= 0
        ind13[ok] = F["ret13"][i, k_of[ok]]
        ind26[ok] = F["ret26"][i, k_of[ok]]
        out["rel_ind13"] = r13 - ind13
        out["rel_ind26"] = r26 - ind26
        # 突破：收盘创 60 期新高
        if i >= 60:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                hi60 = np.nanmax(d.Lg[i - 59:i + 1], axis=0)
            out["breakout"] = np.where(np.isfinite(hi60), (lp >= hi60 - 1e-12).astype(float), np.nan)
        else:
            out["breakout"] = np.full(N, np.nan)
        return out

    # ---------- 面板 ----------
    def panel(self, H=13, stride=2, min_hist=80, tau_c=0.5, start=None, end=None,
              require_label=True):
        """组装面板：返回 dict(X, y, dates, codes, groups)。

        require_label=True（默认）：只保留**标签已成熟且有值**的观测（y≥0），
            分类验收（trend/validate.py）用这个口径。
        require_label=False：只要求特征所在时点有价格，标签可以是 -1（未成熟）。
            路径类实验（path_sim / path_band / path_quantile）只需要 X，
            它们自己按 Lg 造 Y；用 False 才能把**最近几期**的行情取进面板，
            否则面板会被 panel_H 的标签成熟条件截在前面（周线白丢 52 周最新行情）。
        """
        d = self.d
        k_of = self.p2.k_of
        start = int(start if start is not None else min_hist)
        end = int(end if end is not None else (self.T - 1 if not require_label
                                               else self.T - H - 1))
        rows, ys, dts, cds, didx, jidx = [], [], [], [], [], []
        for i in range(start, end + 1, stride):
            y, R, tau, sig = self.labels(i, H, c=tau_c)
            if require_label:
                ok = y >= 0
            else:
                ok = np.isfinite(d.Lg[i])
            if ok.sum() < 50:
                continue
            mf = self.market_feats(i)
            book = get_book()
            ev = {}
            if book.ok:
                ev = {k: np.full(self.N, np.nan, dtype=np.float32) for k in EV_FEATURES}
                for j_, c_ in enumerate(d.codes):
                    f = book.features(c_, d.dates[i])
                    for k_, v_ in f.items():
                        ev[k_][j_] = v_
            inf = self.industry_feats(i, k_of)
            sf = self.stock_feats(i, k_of)
            n_ok = int(ok.sum())
            X = np.empty((n_ok, len(FEATURE_ORDER)), dtype=np.float32)
            for c_, name in enumerate(FEATURE_ORDER):
                if name in mf:
                    X[:, c_] = mf[name]
                elif name in ev:
                    X[:, c_] = ev[name][ok]
                elif name in inf:
                    X[:, c_] = inf[name][ok]
                elif name in sf:
                    X[:, c_] = sf[name][ok]
                else:
                    # 事件库不可用（data/events/ 被清掉、book.ok=False）时 ev 是空 dict，
                    # 15 个 ev_* 全都不在 mf/ev/inf/sf 里 → 原来直接 KeyError，
                    # 于是 validate/path_sim/前端所有接口一起 500。这里退化成 NaN（缺失），
                    # 树模型天然能处理，不该让整条链路崩掉。
                    X[:, c_] = np.nan
            rows.append(X)
            ys.append(y[ok])
            dts.append(np.full(n_ok, d.dates[i]))
            didx.append(np.full(n_ok, i, dtype=np.int32))
            jidx.append(np.where(ok)[0].astype(np.int32))
            cds.append(np.array(d.codes, dtype=object)[ok])
        if not rows:
            raise RuntimeError("面板为空：历史太短或 stride 太大")
        X = np.vstack(rows)
        y = np.concatenate(ys)
        dates = np.concatenate(dts)
        codes = np.concatenate(cds)
        didx = np.concatenate(didx)
        jidx = np.concatenate(jidx)
        return dict(X=X, y=y, dates=dates, didx=didx, jidx=jidx, codes=codes, groups=FEATURE_GROUP,
                    features=FEATURE_ORDER, H=H, period=self.period)
