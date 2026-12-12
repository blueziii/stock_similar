# -*- coding: utf-8 -*-
"""走势状态识别（regime）：把"现在处在什么走势里"变成一个**因果**、可复现的标签。

为什么要有这一层
----------------
V3.18/V3.19/V3.29 已经把"直接回归未来每期价格"这条路走死了：所有模型都打不过零漂移。
那一类模型的问题是**它被迫在每一期给出方向**；而真实走势里，"方向"只在少数状态里存在，
大部分时间是无方向的震荡。所以换个问法：

    不预测价格 → 先识别当前状态 → 再预测状态怎么演变 → 最后按状态生成价格路径

本模块只负责第一步（状态），第二、三步在 `regime_transition.py` / `trajectory_forecast.py`。

状态口径
--------
四个宏观状态（`state` 编码固定，全项目一致）：

    0 DOWN  下跌趋势：斜率向下且位置偏低（持续下跌 / 反弹是反抽）
    1 RANGE 震荡：斜率不显著，价格在区间内反复
    2 UP    上涨趋势：斜率向上且位置偏高（持续上涨 / 回调是回踩）
    3 TURN  趋势转换：位置到极端但短期动能反向（顶部滞涨 / 底部止跌）

两种"学状态"的方式，都要接受同一套样本外验收：

    kind="rule"     结构规则：斜率 / 位置 / 动能三件事按**训练段分位点**切阈值。
                    优点是每一格都能解释、算得快；缺点是阈值形状是人事先定的。
    kind="learned"  学习状态：把同一批结构量标准化后做高斯混合（GMM, K=4），
                    由训练段自己决定"几种走势、边界在哪"。

关键约束（和全项目一致，任何一条破了结论就作废）：

  · **因果**：t 时点的状态只用 <= t 的行情；阈值/质心只用**训练段**（t <= cutoff）的行拟合，
    之后一律固定。`decode()` 会走遍全历史，但每一格都不看未来。
  · **可复现**：状态只由"行情 + 参数"决定，不含随机数；GMM 固定 seed。
  · **不重叠建模**：状态序列与收益率增量的统计量（漂移/转移/持续期）只在**成熟**样本上统计
    （t + H <= cutoff），否则"未来状态"会漏进转移矩阵。

用法：
    python -m trend.regime_model --period w --diagnose      # 看状态分布与持续期
"""
import os
import sys
import json
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

STATE_NAMES = ["下跌", "震荡", "上涨", "转换"]
N_STATE = 4
DOWN, RANGE, UP, TURN = 0, 1, 2, 3

# 特征定义版本：任何一处算法改动都要 bump，否则落盘缓存会被静默复用
REGIME_FEATURE_VERSION = "rgf-v1-2026-12"

# 状态标签版本：规则/质心/映射变了就 bump（进缓存签名）
REGIME_VERSION = "regime-v1-2026-12"

LOOK_HIGH = {"d": 250, "w": 52, "m": 12}

# 持续期分桶：桶 0..DUR_BUCKETS-1，最后一桶是">= DUR_BUCKETS-1"
DUR_BUCKETS = 8


# ---------------------------------------------------------------- 结构量


def state_features(d, period="w", min_hist=None, verbose=False):
    """逐时点的结构量（全部只用 <= t 的行情）。

    返回 dict of (T, N) float32：

        trend   近 20 根对数价格回归斜率 ÷ 单期波动（无量纲，相当于"每期斜率有几个 σ"）
        z13/z26 13/26 期累计收益 ÷ (σ·√k)：短期动能与中期动能
        pos     收盘价在近 120 根区间里的位置（0=区间最低，1=区间最高）
        voln    近 20 期波动 ÷ 近 60 期波动（>1 波动扩张）
        dd      距"一年高点"的对数距离 ÷ (σ·√look)：回撤深度
        vol     单期波动 σ（近 20 期滚动标准差），后面缩放路径幅度要用
    """
    d = d
    Lg = np.asarray(d.Lg, dtype=np.float64)
    T, N = Lg.shape
    look_high = LOOK_HIGH.get(period, 52)
    min_hist = int(min_hist if min_hist is not None else max(30, look_high // 2))

    out = {k: np.full((T, N), np.nan, dtype=np.float32)
           for k in ("trend", "z13", "z26", "pos", "voln", "dd", "vol")}

    r1 = np.full((T, N), np.nan)
    r1[1:] = Lg[1:] - Lg[:-1]
    t_idx = np.arange(20) - 9.5
    denom = float((t_idx ** 2).sum())

    def _roll_std(a, w):
        seg = a[-w:]
        cnt = np.isfinite(seg).sum(axis=0)
        with np.errstate(invalid="ignore"):
            s = np.nanstd(seg, axis=0)
        s = np.where(cnt >= max(5, w // 2), s, np.nan)
        return s

    for t in range(min_hist, T):
        # ---- 波动：近 20 / 近 60 期 ----
        v20 = _roll_std(r1[max(0, t - 19):t + 1], 20)
        v60 = _roll_std(r1[max(0, t - 59):t + 1], 60)
        out["vol"][t] = v20
        with np.errstate(invalid="ignore", divide="ignore"):
            out["voln"][t] = v20 / np.where(v60 > 1e-9, v60, np.nan)

        # ---- 斜率：近 20 根对数价格对时间回归 ----
        if t >= 20:
            seg = Lg[t - 19:t + 1]
            ok = np.isfinite(seg).all(axis=0)
            if ok.any():
                y = seg[:, ok]
                yc = y - y.mean(axis=0)
                slope = (t_idx[:, None] * yc).sum(axis=0) / denom
                trendv = np.full(N, np.nan)
                with np.errstate(invalid="ignore", divide="ignore"):
                    trendv[ok] = slope / np.where(v20[ok] > 1e-9, v20[ok], np.nan)
                out["trend"][t] = trendv

        # ---- 动能 ----
        lp = Lg[t]
        for k, key in ((13, "z13"), (26, "z26")):
            if t >= k:
                a = Lg[t - k]
                with np.errstate(invalid="ignore", divide="ignore"):
                    out[key][t] = (lp - a) / np.where(v20 * np.sqrt(k) > 1e-9,
                                                     v20 * np.sqrt(k), np.nan)
        # ---- 区间位置（近 120 根）| 回撤深度（近一年高点）----
        seg = Lg[max(0, t - 119):t + 1]
        with np.errstate(invalid="ignore"):
            hi = np.nanmax(seg, axis=0)
            lo = np.nanmin(seg, axis=0)
        rng = hi - lo
        with np.errstate(invalid="ignore", divide="ignore"):
            pos = (lp - lo) / np.where(rng > 1e-9, rng, np.nan)
        out["pos"][t] = np.where((rng > 1e-9) & np.isfinite(lp), pos, np.nan)
        look = min(look_high, t + 1)
        seg2 = Lg[t - look + 1:t + 1]
        hi1 = np.nanmax(seg2, axis=0)
        with np.errstate(invalid="ignore", divide="ignore"):
            out["dd"][t] = (lp - hi1) / np.where(v20 * np.sqrt(look) > 1e-9,
                                                 v20 * np.sqrt(look), np.nan)
        if verbose and (t - min_hist) % 50 == 0:
            # 百分比形式：日线 T≈1900 > 插件上限 1000，`t/T` 会被拒收。
            print("  进度 %.0f%% feat %d/%d" % (100.0 * t / max(1, T), t, T), flush=True)
    for k in out:
        np.nan_to_num(out[k], copy=False, nan=np.nan, posinf=np.nan, neginf=np.nan)
    return out


FEAT_KEYS = ("trend", "z13", "z26", "pos", "voln", "dd")


def durations(states, valid):
    """每个格子的"当前状态已经持续了多少根"（含当根，>=1；无效为 0）。"""
    T, N = states.shape
    dur = np.zeros((T, N), dtype=np.int16)
    for t in range(T):
        if t == 0:
            dur[t] = np.where(valid[t], 1, 0)
            continue
        same = (states[t] == states[t - 1]) & valid[t] & valid[t - 1]
        dur[t] = np.where(valid[t], np.where(same, dur[t - 1] + 1, 1), 0)
        np.clip(dur[t], 0, 32000, out=dur[t])
    return dur


# ---------------------------------------------------------------- 状态模型


class RegimeSpec:
    """状态定义本身（阈值 / 质心）。只在训练段拟合，之后冻结。"""

    def __init__(self, period, kind="rule", k=4, seed=0, **kw):
        self.period = period
        self.kind = kind
        self.k = int(k)
        self.seed = int(seed)
        self.cutoff = None
        self.n_train_rows = 0
        self.params = {}

    # ---- 拟合 ----
    def fit(self, feats, valid, cutoff):
        """valid: (T,N) bool，可参与拟合的格子（特征齐全且 t <= cutoff）。"""
        self.cutoff = int(cutoff)
        mask = valid.copy()
        mask[cutoff + 1:] = False
        rows = np.column_stack([feats[k][mask] for k in FEAT_KEYS])
        rows = rows[np.isfinite(rows).all(axis=1)]
        self.n_train_rows = int(rows.shape[0])
        if rows.shape[0] < 5000:
            raise RuntimeError("训练段样本太少（%d），无法拟合状态定义" % rows.shape[0])
        if self.kind == "rule":
            self._fit_rule(rows)
        elif self.kind == "learned":
            self._fit_learned(rows)
        else:
            raise ValueError("未知 kind: %r" % self.kind)
        return self

    def _fit_rule(self, rows):
        # 分位点全部在训练段上定；阈值写成"分位点"而不是绝对值，
        # 这样换周期（日/周/月）不用重调。
        #
        # 注意 TURN 的第一版只用了"位置到极端 + 短期动能反向"，实测只占 **0.1%**
        # （价格上涨到 120 根区间 90% 分位时，短期动能几乎总是正的），
        # 这样稀的状态做不了转移估计。现在加上"短期斜率与中期动能背离"这一支：
        # 它才是用户说的"趋势减弱 / 突破后回落 / 反弹"的常态形态。
        tr = rows[:, 0]      # trend
        z13 = rows[:, 1]
        z26 = rows[:, 2]
        pos = rows[:, 3]
        self.params = dict(
            trend_hi=float(np.quantile(tr, 0.62)),
            trend_lo=float(np.quantile(tr, 0.38)),
            pos_hi=float(np.quantile(pos, 0.55)),
            pos_lo=float(np.quantile(pos, 0.45)),
            pos_top=float(np.quantile(pos, 0.80)),
            pos_bot=float(np.quantile(pos, 0.20)),
            z13_rev=0.0,                              # 顶部滞涨：短期动能转负
            z13_stop=0.0,                             # 底部止跌：短期动能转正
            z26_lo=float(np.quantile(z26, 0.25)),      # 中期动能弱 → 短期上行 = 反弹
            z26_hi=float(np.quantile(z26, 0.75)),      # 中期动能强 → 短期下行 = 转弱
        )

    def _fit_learned(self, rows):
        from sklearn.mixture import GaussianMixture
        Z, mu, sd = _standardize(rows)
        rng = np.random.default_rng(self.seed)
        take = min(Z.shape[0], 200000)
        sel = rng.choice(Z.shape[0], size=take, replace=False)
        gm = GaussianMixture(n_components=self.k, covariance_type="full",
                             random_state=self.seed, n_init=3, max_iter=200)
        gm.fit(Z[sel])
        lab = gm.predict(Z)                       # 全训练段都打上
        means = np.array([Z[lab == c, 0].mean() if (lab == c).any() else 0.0
                          for c in range(self.k)])
        order = np.argsort(means)                 # 按平均动能从小到大
        # 把 K 个簇压成 4 个宏观状态的语义映射：
        #   动能最低 → DOWN，最高 → UP，中间那些里"位置极端但动能反向"的记 TURN，其余 RANGE。
        # （原来这里写的是 remap[-1]——那是"最后一个**旧**簇的新编号"，不是"动能最高的簇"，
        #   导致最高动能簇被映射成 DOWN，学习态直接少掉一半状态。）
        sem = np.zeros(self.k, dtype=int)
        for oldi in range(self.k):
            sem[oldi] = RANGE
        sem[order[0]] = DOWN
        sem[order[-1]] = UP
        for oldi in order[1:-1]:
            m = lab == oldi
            if not m.any():
                sem[oldi] = RANGE
                continue
            posm = float(rows[m, 3].mean())
            z13m = float(rows[m, 1].mean())
            extreme = (posm > 0.68 and z13m < 0) or (posm < 0.32 and z13m > 0)
            sem[oldi] = TURN if extreme else RANGE
        self.params = dict(mu=mu.tolist(), sd=sd.tolist(),
                           weights=gm.weights_.tolist(),
                           means=gm.means_.tolist(),
                           # 存**协方差矩阵的逆**（不是协方差的倒数）：full 协方差下
                           # 用对角近似会让密度算错，实测能把最高动能那一簇直接判没
                           # （状态占比出现"上涨 0.0%"，全被错分到相邻簇）。
                           precisions=[np.linalg.inv(c).tolist() for c in gm.covariances_],
                           logdet=[float(np.linalg.slogdet(c)[1]) for c in gm.covariances_],
                           semantic=sem.tolist())

    # ---- 解码（因果） ----
    def decode(self, feats):
        T, N = feats["trend"].shape
        out = np.full((T, N), -1, dtype=np.int8)
        if self.kind == "rule":
            tr = feats["trend"]
            pos = feats["pos"]
            z13 = feats["z13"]
            z26 = feats["z26"]
            p = self.params
            ok = np.isfinite(tr) & np.isfinite(pos) & np.isfinite(z13) & np.isfinite(z26)
            s = np.full((T, N), RANGE, dtype=np.int8)
            # 转换态：三条并列，任一成立即为"趋势正在变"
            #   a) 位置到顶且短期动能转负（顶部滞涨）
            #   b) 位置到底且短期动能转正（底部止跌）
            #   c) 短期斜率与中期动能背离（反弹 / 转弱）
            turn = (((pos >= p["pos_top"]) & (z13 < p["z13_rev"]))
                    | ((pos <= p["pos_bot"]) & (z13 > p["z13_stop"]))
                    | ((tr > 0) & (z26 < p["z26_lo"]))
                    | ((tr < 0) & (z26 > p["z26_hi"])))
            turn = np.where(np.isfinite(turn), turn, False)
            s = np.where((tr >= p["trend_hi"]) & (pos >= p["pos_hi"]), UP, s)
            s = np.where((tr <= p["trend_lo"]) & (pos <= p["pos_lo"]), DOWN, s)
            # TURN 优先级最高（它描述的是"趋势正在结束"，比趋势本身更重要）
            s = np.where(turn, TURN, s)
            out[ok] = s[ok]
        else:
            Z = self._standardize_apply(feats)
            flat_ok = np.isfinite(Z).all(axis=-1)
            K = len(self.params["semantic"])
            logp = np.full(Z.shape[:-1] + (K,), -np.inf)
            for c in range(K):
                logp[..., c] = _gauss_logpdf(Z, self.params, c) + np.log(self.params["weights"][c] + 1e-12)
            lab = np.argmax(logp, axis=-1)
            sem = np.asarray(self.params["semantic"], dtype=np.int8)
            s = sem[lab]
            out[flat_ok] = s[flat_ok]
        return out

    def _standardize_apply(self, feats):
        mu = np.asarray(self.params["mu"], dtype=np.float64)
        sd = np.asarray(self.params["sd"], dtype=np.float64)
        arr = np.stack([feats[k] for k in FEAT_KEYS], axis=-1).astype(np.float64)
        return (arr - mu) / sd

    # ---- 存取 ----
    def to_dict(self):
        return dict(period=self.period, kind=self.kind, k=self.k, seed=self.seed,
                    cutoff=self.cutoff, n_train_rows=self.n_train_rows,
                    params=self.params, version=REGIME_VERSION,
                    feat_version=REGIME_FEATURE_VERSION)

    @classmethod
    def from_dict(cls, b):
        o = cls(b["period"], b["kind"], b.get("k", 4), b.get("seed", 0))
        o.cutoff = b["cutoff"]
        o.n_train_rows = b.get("n_train_rows", 0)
        o.params = b["params"]
        return o


def _standardize(rows):
    mu = rows.mean(axis=0)
    sd = rows.std(axis=0)
    sd = np.where(sd > 1e-9, sd, 1.0)
    return (rows - mu) / sd, mu, sd


def _gauss_logpdf(Z, params, c):
    """Z: (..., F) 标准化后；用完整协方差的逆与 logdet 算密度。"""
    means = np.asarray(params["means"], dtype=np.float64)[c]
    prec = np.asarray(params["precisions"], dtype=np.float64)[c]
    logdet = float(params["logdet"][c])
    d = Z - means
    m = np.einsum("...i,ij,...j->...", d, prec, d)
    F = d.shape[-1]
    return -0.5 * (m + logdet + F * np.log(2 * np.pi))


# ---------------------------------------------------------------- 状态统计（转移 / 漂移）


def state_stats(d, states, dur, vol, cutoff, H, labels_sig=""):
    """只用**成熟**样本统计：t + H <= cutoff 的状态转移、持续期、逐期漂移。

    返回 dict：
        trans    [(K, NB, K)] 转移计数：当前状态 s、持续期桶 b → 下一根的状态
        staying  [(K, NB)]    留在原状态（不离开）的计数 —— 等价于 hazard 的分母
        drift    [(K,)]       处于状态 s 时下一根的**平均对数收益**（绝对口径）
        dstd     [(K,)]       同一批格子的收益标准差
        occ      [(K,)]       训练段各状态占比
        K, NB, cutoff, H
    """
    T, N = states.shape
    # 右端只到 cutoff：**不能**写成 min(cutoff, T-1-H)。
    # 转移是"t-1 → t"的**一步**统计，t 只要存在就够了，不需要 H 期成熟；
    # 一旦掺进 T，同一份模型在"截断未来行情"和"全量行情"下 last 不同 → 转移矩阵不同 →
    # 同一个历史 as_of 的紫线会变（V3.10 在 path_sim 里踩过同一个坑）。
    last = int(min(cutoff, T - 1))
    K, NB = N_STATE, DUR_BUCKETS
    trans = np.zeros((K, NB, K), dtype=np.int64)
    stay = np.zeros((K, NB), dtype=np.int64)
    drift_sum = np.zeros(K)
    drift_n = np.zeros(K)
    drift_sq = np.zeros(K)
    occ = np.zeros(K, dtype=np.int64)
    # 按日期等权的漂移：先算每一天的截面均值，再对日期求平均。
    # 行池化（把每只股票每个时点都当独立样本）会让"同一天很多股票处于某状态"的日期
    # 拿到更大权重，实测能把"下跌状态下一根 +0.18%"抬成 +0.41%（差 2.3 倍）。
    dw_sum = np.zeros(K)
    dw_sq = np.zeros(K)
    dw_n = np.zeros(K)
    r1 = np.full((T, N), np.nan)
    Lg = np.asarray(d.Lg, dtype=np.float64)
    r1[1:] = Lg[1:] - Lg[:-1]

    for t in range(1, last + 1):
        s0 = states[t - 1]
        s1 = states[t]
        b = np.minimum(dur[t - 1], NB - 1)
        ok = (s0 >= 0) & (s1 >= 0)
        if not ok.any():
            continue
        s0o, s1o, bo = s0[ok], s1[ok], b[ok]
        occ += np.bincount(s0o, minlength=K)
        same = s0o == s1o
        np.add.at(stay, (s0o[same], bo[same]), 1)
        np.add.at(trans, (s0o[~same], bo[~same], s1o[~same]), 1)
        rr = r1[t]
        okr = ok & np.isfinite(rr)
        if okr.any():
            sr = s0[okr]
            rr2 = rr[okr]
            drift_sum += np.bincount(sr, weights=rr2, minlength=K)
            drift_sq += np.bincount(sr, weights=rr2 ** 2, minlength=K)
            drift_n += np.bincount(sr, minlength=K)
            for s_ in np.unique(sr):
                v = rr2[sr == s_]
                if v.size >= 10:
                    dw_sum[s_] += float(v.mean())
                    dw_sq[s_] += float(v.mean()) ** 2
                    dw_n[s_] += 1

    with np.errstate(invalid="ignore", divide="ignore"):
        drift = drift_sum / np.maximum(drift_n, 1)
        var = drift_sq / np.maximum(drift_n, 1) - drift ** 2
    dstd = np.sqrt(np.maximum(var, 0.0))
    drift = np.where(drift_n > 0, drift, 0.0)
    with np.errstate(invalid="ignore", divide="ignore"):
        dw = dw_sum / np.maximum(dw_n, 1)
        dwv = dw_sq / np.maximum(dw_n, 1) - dw ** 2
        dw_t = dw / np.sqrt(np.maximum(dwv, 1e-12) / np.maximum(dw_n, 1))
    dw = np.where(dw_n > 0, dw, 0.0)
    return dict(trans=trans.tolist(), staying=stay.tolist(),
                drift=drift.tolist(), dstd=dstd.tolist(),
                drift_dw=dw.tolist(), drift_dw_t=dw_t.tolist(),
                drift_dw_n=dw_n.astype(int).tolist(),
                occurs_n=drift_n.astype(int).tolist(), occ=occ.tolist(),
                drift_n=int(drift_n.sum()), K=K, NB=NB,
                cutoff=int(cutoff), H=int(H), labels_sig=labels_sig,
                version=REGIME_VERSION, feat_version=REGIME_FEATURE_VERSION,
                # 训练段各状态的"平均持续期"（用于报告与合理性检查）
                mean_dur=_mean_duration(states, dur, last, K))


def _mean_duration(states, dur, last, K):
    out = []
    for s in range(K):
        m = (states[:last + 1] == s) & (dur[:last + 1] > 0)
        vals = dur[:last + 1][m]
        out.append(float(vals.mean()) if vals.size else 0.0)
    return out


# ---------------------------------------------------------------- 组装


class RegimeModel:
    """状态定义 + 状态统计，一套模型给"预测状态演变"和"生成路径"共用。"""

    def __init__(self, period, kind="rule", k=4, seed=0):
        self.period = period
        self.spec = RegimeSpec(period, kind=kind, k=k, seed=seed)
        self.states = None
        self.dur = None
        self.feats = None
        self.stats = None

    def fit(self, d, feats, cutoff, H, verbose=False):
        T, N = feats["trend"].shape
        valid = (np.isfinite(feats["trend"]) & np.isfinite(feats["pos"])
                 & np.isfinite(feats["z13"]) & np.isfinite(feats["z26"]))
        self.spec.fit(feats, valid, cutoff)
        self.feats = feats
        self.Lg = np.asarray(d.Lg, dtype=np.float32)
        self.codes = list(d.codes)
        self.states = self.spec.decode(feats)
        self.dur = durations(self.states, self.states >= 0)
        self.stats = state_stats(d, self.states, self.dur, feats["vol"], cutoff, H,
                                 labels_sig="%s|%s|%s" % (self.period, self.spec.kind,
                                                          REGIME_FEATURE_VERSION))
        if verbose:
            print(self.summary(), flush=True)
        return self

    def state_at(self, i, j):
        s = int(self.states[i, j])
        dd = int(self.dur[i, j])
        return (s, max(1, dd)) if s >= 0 else (None, 0)

    def summary(self):
        st = self.stats
        occ = np.asarray(st["occ"], dtype=float)
        tot = max(occ.sum(), 1)
        lines = ["  %s %s：训练格 %d，状态占比 %s，平均持续期 %s" % (
            self.period, self.spec.kind, tot,
            " / ".join("%s %.1f%%" % (STATE_NAMES[s], occ[s] / tot * 100) for s in range(N_STATE)),
            " / ".join("%s %.1f" % (STATE_NAMES[s], st["mean_dur"][s]) for s in range(N_STATE)))]
        return "\n".join(lines)


def load_regime(period="w", kind="rule", H=26, cutoff=None, k=4, cache_dir=None,
                verbose=False):
    """取（或建）一个状态模型。cutoff 默认取"所有标签已成熟"的最后一根。"""
    from web.engine import Engine
    E = Engine(period)
    d = E.get(period)
    T = d.T
    cutoff = int(cutoff if cutoff is not None else T - 1 - H)
    cache_dir = cache_dir or os.path.join(ROOT, "data", "trend", "regime")
    # 缓存名里必须带**数据规模**：数据更新后股票数会变（N 改变），而 cutoff+特征版本
    # 可能完全没变，只按旧名读会拿到列数对不上的旧矩阵（IndexError: index N out of bounds）。
    fp = os.path.join(cache_dir, "%s_%s_k%d_%s_c%d_H%d_n%d_t%d_s3.pkl" % (
        period, kind, k, REGIME_FEATURE_VERSION.replace("/", "_"), cutoff, H,
        int(d.N), int(T)))
    if os.path.exists(fp):
        try:
            import pickle
            with open(fp, "rb") as f:
                b = pickle.load(f)
            o = RegimeModel(period, kind=kind, k=k)
            o.spec = RegimeSpec.from_dict(b["spec"])
            o.states = b["states"]
            o.dur = b["dur"]
            o.stats = b["stats"]
            o.feats = None
            o.Lg = np.asarray(d.Lg, dtype=np.float32)
            o.codes = list(d.codes)
            return o, E, d
        except Exception:
            pass
    feats = state_features(d, period, verbose=verbose)
    o = RegimeModel(period, kind=kind, k=k).fit(d, feats, cutoff, H, verbose=verbose)
    try:
        import pickle
        os.makedirs(cache_dir, exist_ok=True)
        tmp = fp + ".tmp"
        with open(tmp, "wb") as f:
            pickle.dump(dict(spec=o.spec.to_dict(), states=o.states, dur=o.dur,
                             stats=o.stats), f, protocol=4)
        os.replace(tmp, fp)
    except Exception as e:
        print("  [警告] 状态缓存写不进去：%s" % e, flush=True)
    return o, E, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--kind", default="rule")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--diagnose", action="store_true")
    a = ap.parse_args()
    o, E, d = load_regime(a.period, a.kind, a.H, k=a.k, verbose=True)
    if a.diagnose:
        st = o.stats
        print("\n各状态逐期漂移（对数收益，%）：",
              ["%s %.3f" % (STATE_NAMES[s], st["drift"][s] * 100) for s in range(N_STATE)])
        print("转移矩阵（按持续期桶 0 汇总，行=当前，列=下一根）：")
        tr = np.asarray(st["trans"], dtype=float)
        stay = np.asarray(st["staying"], dtype=float)
        for bkt in range(min(3, st["NB"])):
            tot = tr[:, bkt, :].sum(axis=1) + stay[:, bkt]
            ok = tot > 0
            if not ok.any():
                continue
            print("  桶 %d（持续 %d 期）" % (bkt, bkt + 1))
            for s in range(N_STATE):
                if not ok[s]:
                    continue
                row = tr[s, bkt] / tot[s]
                print("    %s → %s（留 %.0f%%）" % (
                    STATE_NAMES[s],
                    " / ".join("%s %.0f%%" % (STATE_NAMES[t], row[t] * 100)
                               for t in range(N_STATE) if row[t] > 0.005),
                    stay[s, bkt] / tot[s] * 100))
        print("\n状态缓存：data/trend/regime/")


if __name__ == "__main__":
    main()



