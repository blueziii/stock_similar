# -*- coding: utf-8 -*-
"""数据层：行业指数 / 行业状态 / 个股相对强度 / 市场状态。

所有函数都要求调用方给 `as_of` 下标，内部只用 `<= as_of` 的数据，
这是 V2.0 那条教训的延续：任何特征都不能用预测时点之后的数据。
"""
import os
import sys
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, os.path.join(ROOT, "web"))

from engine import Engine  # noqa: E402

DATA = os.path.join(ROOT, "data")
MKT_DIMS = ("mom", "disp", "up", "amt", "above")


def _nanmean_rows(a):
    with np.errstate(invalid="ignore"):
        import warnings
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            return np.nanmean(a, axis=1)


class P2Data:
    """一个周期（d/w/m）的数据视图 + 行业分类。"""

    def __init__(self, period="w", engine=None):
        self.period = period
        self.E = engine or Engine(period)
        self.d = self.E.get(period)
        self.T, self.N = self.d.T, self.d.N
        self._load_industry()
        self._build_indices()

    # ---------- 行业 ----------
    def _load_industry(self):
        fp = os.path.join(DATA, "industry.json")
        self.ind_raw = {}
        if os.path.exists(fp):
            with open(fp, encoding="utf-8") as f:
                self.ind_raw = json.load(f).get("map", {})
        names = sorted({v["sw1"] for v in self.ind_raw.values() if "sw1" in v})
        self.ind_names = names
        self.ind_k = {n: i for i, n in enumerate(names)}
        K = len(names)
        self.k_of = np.full(self.N, -1, dtype=np.int32)
        self.members = [[] for _ in range(K)]
        self.fine_of = [""] * self.N
        for j, code in enumerate(self.d.codes):
            v = self.ind_raw.get(code)
            if not v or "sw1" not in v:
                continue
            k = self.ind_k[v["sw1"]]
            self.k_of[j] = k
            self.members[k].append(j)
            self.fine_of[j] = v.get("sw2", "")

    def _build_indices(self):
        """行业等权对数指数（对成员的对数收盘取均值）+ 市场等权指数。"""
        K = len(self.ind_names)
        lg = np.full((self.T, K), np.nan)
        for k, mem in enumerate(self.members):
            if mem:
                lg[:, k] = _nanmean_rows(self.d.Lg[:, mem])
        self.ind_lg = lg
        self.mkt_lg = self.d.mkt_index()          # (T,) 等权市场对数指数

    def industry_of(self, j):
        k = int(self.k_of[j])
        return self.ind_names[k] if k >= 0 else ""

    # ---------- 收益分解的基础量 ----------
    def mkt_ret(self, i0, i1):
        """市场（等权）在 i0→i1 的对数收益。"""
        return float(self.mkt_lg[i1] - self.mkt_lg[i0])

    def ind_ret(self, i0, i1, k):
        return float(self.ind_lg[i1, k] - self.ind_lg[i0, k])

    def ind_excess(self, i0, i1, k):
        """行业相对市场的超额（对数）。"""
        if k < 0 or not np.isfinite(self.ind_lg[i1, k]) or not np.isfinite(self.ind_lg[i0, k]):
            return np.nan
        return self.ind_ret(i0, i1, k) - self.mkt_ret(i0, i1)

    # ---------- 状态快照 ----------
    def market_state(self, i):
        if self.d.mkt is None or i < 0 or i >= self.T:
            return {}
        row = self.d.mkt[i]
        return {nm: (round(float(v), 4) if np.isfinite(v) else None)
                for nm, v in zip(MKT_DIMS, row)}

    def industry_state(self, i, k, look=156, past=13):
        """行业状态：用的是「过去 past 期」的动量与分化，都是 i 时点已知的量。"""
        if k < 0:
            return {}
        st = {"name": self.ind_names[k], "members": len(self.members[k])}
        if i - past >= 0 and np.isfinite(self.ind_lg[i, k]) and np.isfinite(self.ind_lg[i - past, k]):
            st["mom13"] = round(float(self.ind_lg[i, k] - self.ind_lg[i - past, k]) * 100, 2)
            ex = self.ind_excess(i - past, i, k)
            st["excess13"] = round(float(ex) * 100, 2) if np.isfinite(ex) else None
            # 强弱 z：把当前 excess13 放到该行业最近 look 期的分布里
            lo = max(past, i - look)
            hist = np.array([self.ind_excess(t - past, t, k) for t in range(lo, i + 1)])
            hist = hist[np.isfinite(hist)]
            if len(hist) >= 30 and hist.std() > 1e-9:
                st["strength_z"] = round(float((ex - hist.mean()) / hist.std()), 2)
        # 行业内分化：成员过去 past 期的收益标准差
        mem = self.members[k]
        if mem and i - past >= 0:
            r = self.d.Lg[i, mem] - self.d.Lg[i - past, mem]
            r = np.asarray(r, dtype=np.float64)
            r = r[np.isfinite(r)]
            if len(r) >= 5:
                st["disp"] = round(float(np.std(r)) * 100, 2)
        return st

    def relative_strength(self, j, i, past=13, look=156):
        """个股相对行业的强弱：这只票过去 past 期收益 − 行业同期的中位收益，再 z 标准化。"""
        k = int(self.k_of[j])
        if k < 0 or i - past < 0:
            return 0.0
        mem = [m for m in self.members[k] if i - past >= 0]
        if not mem:
            return 0.0
        rr = np.asarray(self.d.Lg[i, mem] - self.d.Lg[i - past, mem], dtype=np.float64)
        rr = rr[np.isfinite(rr)]
        if len(rr) < 5 or not np.isfinite(self.d.Lg[i, j]) or not np.isfinite(self.d.Lg[i - past, j]):
            return 0.0
        me = float(self.d.Lg[i, j] - self.d.Lg[i - past, j])
        rel = me - float(np.median(rr))
        lo = max(past, i - look)
        hist = []
        for t in range(lo, i + 1):
            r2 = np.asarray(self.d.Lg[t, mem] - self.d.Lg[t - past, mem], dtype=np.float64)
            r2 = r2[np.isfinite(r2)]
            if len(r2) >= 5 and np.isfinite(self.d.Lg[t, j]) and np.isfinite(self.d.Lg[t - past, j]):
                hist.append(float(self.d.Lg[t, j] - self.d.Lg[t - past, j]) - float(np.median(r2)))
        hist = np.asarray(hist, dtype=np.float64)
        hist = hist[np.isfinite(hist)]
        if len(hist) < 30 or hist.std() <= 1e-9:
            return 0.0
        return float(np.clip((rel - hist.mean()) / hist.std(), -3, 3))

    def vol_state(self, j, i, past=20, look=156):
        """个股波动率状态：过去 past 期收益标准差 + 它在自身历史中的位置（z）。

        A 股波动率聚集很强，同一个幅度在不同波动状态下含义完全不同，
        所以 V2.1 把「当期波动处于什么水平」也存进快照，并在验证里单独看它有没有信息。
        """
        if i - past < 1:
            return {}
        r = np.diff(self.d.Lg[i - past:i + 1, j].astype(np.float64))
        r = r[np.isfinite(r)]
        if len(r) < max(5, past // 2):
            return {}
        sd = float(np.std(r) * 100)
        lo = max(past + 1, i - look)
        hist = []
        for t in range(lo, i + 1):
            r2 = np.diff(self.d.Lg[t - past:t + 1, j].astype(np.float64))
            r2 = r2[np.isfinite(r2)]
            if len(r2) >= max(5, past // 2):
                hist.append(float(np.std(r2) * 100))
        hist = np.asarray(hist, dtype=np.float64)
        hist = hist[np.isfinite(hist)]
        z = None
        if len(hist) >= 30 and hist.std() > 1e-9:
            z = float(np.clip((sd - hist.mean()) / hist.std(), -3, 3))
        return {"sd20": round(sd, 2), "z": None if z is None else round(z, 2)}

    def exposures(self, j, i, W, n_win=40, min_win=10):
        """用**过去**的 n_win 个不重叠窗口估计 R_target = a + β·R_mkt + γ·R_ind_excess。

        只用 <= i 的数据；窗口互不重叠，避免自相关把 t 值吹大。
        周线 W=26 时全样本最多也就 15 个窗口，所以门槛放在 10；
        系数做了宽区间截断，样本少时不会给出离谱的暴露。
        样本不足时退回 (1.0, 1.0) 并标记 n=0。
        """
        k = int(self.k_of[j])
        ys, x1, x2 = [], [], []
        t = i
        while t - W >= 0 and len(ys) < n_win:
            y = self.d.Lg[t, j] - self.d.Lg[t - W, j]
            m = self.mkt_ret(t - W, t)
            s = self.ind_excess(t - W, t, k) if k >= 0 else 0.0
            if np.isfinite(y) and np.isfinite(m) and np.isfinite(s):
                ys.append(float(y))
                x1.append(float(m))
                x2.append(float(s))
            t -= W
        if len(ys) < min_win:
            return 1.0, 1.0, 0
        X = np.column_stack([np.ones(len(ys)), np.array(x1), np.array(x2)])
        y = np.array(ys)
        try:
            coef, *_ = np.linalg.lstsq(X, y, rcond=None)
        except np.linalg.LinAlgError:
            return 1.0, 1.0, 0
        beta = float(np.clip(coef[1], 0.2, 2.5))   # 股票的市场 beta 不该是负的
        gamma = float(np.clip(coef[2], -0.5, 2.5))
        return beta, gamma, len(ys)
