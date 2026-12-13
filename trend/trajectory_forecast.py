# -*- coding: utf-8 -*-
"""按状态生成紫线：C（状态期望路径）与 D（状态 + 历史路径检索 + 校准）。

这里只有一条硬指标：**输出一条价格路径**，不给概率、不给目标价、不解释涨跌原因。
内部怎么做可以很复杂，对外只有一条线。

C：状态期望路径
    第 k 根的条件期望收益 = Σ_状态 P(第 k 根是该状态) × 该状态的逐期平均收益
    累乘得到路径。它天生是"折线"——状态概率变了，斜率才变。没有残差、没有起伏，
    所以它在形态上一定不像真实走势；它的作用是把"状态的期望走向"这件事单独量化出来。

D：状态 + 历史路径
    1. 用 `regime_transition.viterbi` 得到最可能的状态序列 S*；
    2. 在**训练段**里找"后续状态序列与 S* 最像"的历史片段（同状态起点、逐位比对、按位加权），
       剔除同一只股票、剔除未成熟片段；
    3. 每段按**自己当时的波动**标准化成"单位波动形态"，再按**当前波动**放大/缩小——
       这是"根据当前波动水平调整路径幅度"，也是唯一有实证支持的一步（波动可预测）；
    4. 把选中的形态加权平均 → 一条有涨有跌、有回调有反弹的曲线；
    5. **校准**：把"中心（C）"与"形态（D 残差形状）"按训练段上实测 MAE 最优的组合线性混合。
       如果形态是噪声，最优组合会把它的权重压到 0——这条路径就会自己退回"不涨不跌"。
       这一步是防止"为了让线好看而牺牲准确度"的闸门，参数只在训练段拟合一次。

两类口径都在 `scripts/eval_regime_path.py` 里和 A（现有紫线）/ B（零漂移）同口径对照。
"""
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from trend.regime_model import state_features, N_STATE  # noqa: E402
from trend.regime_transition import SemiMarkov  # noqa: E402

EWMA_LAM = {"d": 0.94, "w": 0.988, "m": 0.99}


# ---------------------------------------------------------------- 波动（幅度尺子）


def ewma_sigma(d, period="w", lam=None, min_hist=60):
    """逐时点 EWMA 单期波动（因果）：σ²_t = λσ²_{t-1} + (1-λ)r²_t。"""
    Lg = np.asarray(d.Lg, dtype=np.float64)
    T, N = Lg.shape
    lam = float(lam if lam is not None else EWMA_LAM.get(period, 0.94))
    r = np.full((T, N), np.nan)
    r[1:] = Lg[1:] - Lg[:-1]
    v = np.full((T, N), np.nan)
    cur = np.zeros(N)
    n = np.zeros(N, dtype=int)
    for t in range(T):
        rt = r[t]
        ok = np.isfinite(rt)
        if ok.any():
            cur[ok] = lam * cur[ok] + (1.0 - lam) * rt[ok] ** 2
            n[ok] += 1
        v[t] = np.where(n >= min_hist, np.sqrt(np.maximum(cur, 1e-12)), np.nan)
    return v


# ---------------------------------------------------------------- C：状态期望路径


def state_center_drift(model):
    """每个状态的逐期平均收益（**按日期等权**，避免"崩盘周股票多"把均值带偏）。

    这一步的口径很重要：行池化（把每只股票每个时点当独立样本）会让同时处于某状态的
    股票数多的那些周拿到更大权重——2019 以来"大跌那几周 + 之后的反弹"是同一批股票，
    行池化立刻给出"下跌状态下一根涨 0.41%"这种假信号（按日期等权后 0.18%，t=1.1）。
    """
    st = model.stats
    rows = np.asarray(st.get("drift", [0.0] * N_STATE), dtype=float)
    if "drift_dw" in st:
        return np.asarray(st["drift_dw"], dtype=float)
    return rows


def forecast_C(model, i, j, H):
    """状态期望路径。返回价格数组（长度 H+1，第 0 个是起点）。"""
    prob, seq, s0, dur0 = _states(model, i, j, H)
    mu = state_center_drift(model)
    step = prob @ mu                        # (H,) 每根的条件期望收益
    lg = np.cumsum(step)
    p0 = _p0(model, i, j)
    return p0 * np.exp(np.concatenate([[0.0], lg])), dict(state_prob=prob, map_seq=seq,
                                                          s0=s0, dur0=dur0, step=step)


def forecast_path_states(model, i, j, prices, period="w", keep=140):
    """把预测路径当成"新走出来的 K 线"，用**同一套状态规则**判它自己的状态序列。

    用途：用户要求的第 4 条判据——"趋势方向及趋势转换的判断"。预测路径属于什么状态，
    必须用和真实数据完全相同的口径去判，否则就是拿两把尺子量。
    """
    Lg = np.asarray(model.Lg, dtype=np.float64)
    H = int(len(prices) - 1)
    hist = Lg[max(0, i - keep + 1):i + 1, j]
    fc = np.log(np.asarray(prices[1:], dtype=float))
    series = np.concatenate([hist, fc])
    if not np.isfinite(series).all() or series.size < 130:
        return None

    class _F:                                   # 最小可用的 d 替身（只要 Lg）
        pass
    f = _F()
    f.Lg = series[:, None]
    feats = state_features(f, period, min_hist=61)
    st = model.spec.decode(feats)
    tail = st[-H:, 0] if H > 0 else st[:, 0]
    return tail.astype(np.int16)


def mdd_of(prices):
    """峰谷最大回撤（负数，比例）。"""
    p = np.asarray(prices, dtype=float)
    p = p[np.isfinite(p)]
    if p.size < 2:
        return 0.0
    peak = np.maximum.accumulate(p)
    return float(np.min(p / peak - 1.0))


def mdd_ratio_train(pool, H, samples, min_n=20, sig_override=None):
    """训练段上 |MDD| / (σ·√H) 的中位数——"幅度标定"要用到的唯一常数。

    这一条有实证依据（V3.20/V3.21：回撤幅度可预测、校准后 P80 覆盖 78.8~80.1%），
    而"方向"没有。所以只允许用**幅度**去定标，方向和水平一律交给校准闸门。

    `min_n`：要求的最少有效样本数。日线/周线用 20；**月线只能用 10**——
    月线总共 96 根，H=24 时"标签已成熟"的训练段只剩 20 来根，阈值 20 会让
    `kmdd=None`，于是月线的「形态中心」永远不可用（页面只能退零漂移带）。

    `sig_override`：波动矩阵的**预热回填版**（每列开头的 NaN 用该列第一个有效值补）。
    月线 EWMA(λ=0.99) 预热很长，前 48 期一个有效 sig 都没有，H=24 的标定样本全落在
    那段里 → 一个样本都算不出来。回填只发生在**训练段内部**（不跨 as_of），不构成泄漏。
    """
    vals = []
    Lg = pool.Lg
    S = pool.sig if sig_override is None else sig_override
    for (i, j) in samples:
        fut = Lg[i + 1:i + 1 + H, j]
        if not np.isfinite(fut).all():
            continue
        p = np.exp(np.concatenate([[Lg[i, j]], fut]))
        sg = float(S[i, j])
        if not np.isfinite(sg) or sg <= 0:
            continue
        vals.append(abs(mdd_of(p)) / (sg * np.sqrt(H)))
    if len(vals) < int(min_n):
        return None
    return float(np.median(vals))


def _states(model, i, j, H):
    from trend.regime_transition import forecast_states
    return forecast_states(model, i, j, H)


def _p0(model, i, j):
    return float(np.exp(np.asarray(model.Lg, dtype=np.float64)[i, j]))


# ---------------------------------------------------------------- D：状态 + 历史路径


class PathPool:
    """训练段里已实现的片段索引（全部成熟：t + H <= cutoff）。

    为了控制内存与耗时，起点时点与候选股票可以抽稀（`t_stride` / `j_cap`）：
    日线 H=60 时全网格是 1900×5200×60 次比较，单次查询就要几秒；
    抽稀后（起点每 3 根、候选 2500 只）降到 1/5，且**抽样固定 seed**、可复现。
    抽稀只影响"检索池有多大"，不影响因果性。
    """

    def __init__(self, model, d, H, sig=None, period="w", t_stride=1, j_cap=None, seed=0):
        self.model = model
        self.d = d
        self.H = int(H)
        self.Lg = np.asarray(d.Lg, dtype=np.float64)
        self.T, self.N = self.Lg.shape
        st = np.asarray(model.states, dtype=np.int8)
        self.states = st
        self.cutoff = int(model.stats["cutoff"])
        # 候选起点必须满足 t' + H <= cutoff：整个窗口的**后续**都要已经走完，
        # 否则检索池里就混进了"训练截止之后才发生的行情"。
        # 原来写的是 min(cutoff, T-1-H)，等于允许 t'=cutoff —— 每个片段都把未来
        # H 期偷了进来（tests/test_regime_causal.py 直接抓到的就是这个）。
        self.last = int(min(self.cutoff - self.H, self.T - 1 - self.H))
        self.sig = ewma_sigma(d, period) if sig is None else sig
        # 增量：r[t] = Lg[t] - Lg[t-1]
        self.r = np.full((self.T, self.N), np.nan)
        self.r[1:] = self.Lg[1:] - self.Lg[:-1]
        self.t_stride = max(1, int(t_stride))
        self.tsel = np.arange(1, self.last + 1, self.t_stride)
        if j_cap is None or int(j_cap) >= self.N:
            self.jsel = np.arange(self.N)
        else:
            rng = np.random.default_rng(seed)
            self.jsel = np.sort(rng.choice(self.N, size=int(j_cap), replace=False))
        self.states_sub = self.states[:, self.jsel]
        self.sig_sub = self.sig[:, self.jsel]

    def candidates(self, i, j, map_seq, H, top_m=200, min_agree=0.5,
                   vol_band=0.8, w_decay=0.04):
        """按状态序列相似度挑历史片段。返回 dict(shape, n, agree, spread)。"""
        H = int(H)
        T = self.T
        tsel, jsel = self.tsel, self.jsel
        if tsel.size < 5:
            return None
        w = 1.0 / (1.0 + w_decay * np.arange(H))       # 越近的位权重越大
        w = w / w.sum()
        shape = (tsel.size, jsel.size)
        A = np.zeros(shape, dtype=np.float32)
        VALID = np.ones(shape, dtype=bool)
        for k in range(H):
            idx = tsel + (k + 1)
            ok = idx < T
            eq = np.zeros(shape, dtype=np.float32)
            if ok.any():
                ss = self.states[idx[ok]][:, jsel]
                eq[ok] = (ss == map_seq[k])
                VALID[ok] &= (ss >= 0)
            A += w[k] * eq
        A = np.where(VALID, A, -1.0)
        # 逐位 A 已含第一步，所以"起点状态一致"体现在 A ≥ w[0]
        A = np.where(A >= min_agree, A, -1.0)
        # 波动相近（幅度尺度可迁移）
        sig_now = float(self.sig[i, j])
        if not np.isfinite(sig_now) or sig_now <= 0:
            sig_now = float(np.nanmedian(self.sig_sub))
        with np.errstate(invalid="ignore", divide="ignore"):
            vr = np.log(np.maximum(self.sig_sub[tsel, :], 1e-9) / max(sig_now, 1e-9))
        A = np.where(np.abs(vr) <= vol_band, A, -1.0)
        # 不拿自己（同股同时点）
        ri = np.searchsorted(tsel, i)
        if ri < tsel.size and tsel[ri] == i:
            ci = np.searchsorted(jsel, j)
            if ci < jsel.size and jsel[ci] == j:
                A[ri, ci] = -1.0
        flat = A.ravel()
        good = np.flatnonzero(flat >= 0)
        if good.size < 30:
            return None
        order = good[np.argsort(-flat[good])][:top_m]
        ri, ci = np.unravel_index(order, A.shape)
        tt, jj = tsel[ri], jsel[ci]
        # 收集已实现增量（H 根）与波动
        rk = np.empty((tt.size, H))
        okk = np.ones(tt.size, dtype=bool)
        for k in range(H):
            v = self.r[tt + k + 1, jj]
            rk[:, k] = v
            okk &= np.isfinite(v)
        if okk.sum() < 20:
            return None
        tt, jj, rk = tt[okk], jj[okk], rk[okk]
        agree = A[ri[okk], ci[okk]]
        sg = self.sig[tt, jj]
        okv = np.isfinite(sg) & (sg > 1e-9)
        tt, jj, rk, agree, sg = tt[okv], jj[okv], rk[okv], agree[okv], sg[okv]
        if tt.size < 20:
            return None
        # 权重：状态相似度 × 波动接近度
        wv = agree ** 2 * np.exp(-0.5 * (np.log(np.maximum(sg, 1e-9) / max(sig_now, 1e-9))) ** 2)
        wv = wv / wv.sum()
        # 单位波动形态（每根增量 ÷ 当时 σ）→ 加权平均 → 按当前 σ 放大
        unit = rk / sg[:, None]
        shape_unit = (wv[:, None] * unit).sum(axis=0)
        shape_run = shape_unit * sig_now
        return dict(shape=shape_run, n=int(tt.size), agree=float(agree.mean()),
                    spread=float(np.std(unit.sum(axis=1))),
                    rows_src=dict(t=tt.astype(int).tolist()[:200],
                                  j=jj.astype(int).tolist()[:200]))


def forecast_D(model, pool, i, j, H, cal=None, mode="blend", cand=None):
    """状态 + 历史路径。

    mode:
        "blend"  用 cal=(a,b) 把中心与形态混合（a,b 在训练段上按 MAE 拟合）
        "shape"  纯形态（b=1, a=0），幅度按当前波动缩放——"形态真实"那一档
    cand: 可复用已算好的检索结果（同一个样本要出多档时省一次检索）。
    """
    pc, info = forecast_C(model, i, j, H)
    p0 = pc[0]
    lg_center = np.log(pc[1:] / p0)
    if cand is None:
        cand = pool.candidates(i, j, info["map_seq"], H)
    if cand is None:
        lg = lg_center
        extra = dict(fallback="no_candidates")
    else:
        lg_shape = np.cumsum(cand["shape"])
        if mode == "shape" or cal is None:
            a, b = 0.0, 1.0
        else:
            a, b = cal
        lg = a * lg_center + b * lg_shape
        extra = dict(n_cand=cand["n"], agree=cand["agree"], a=float(a), b=float(b),
                     pooled=cand["spread"])
    price = p0 * np.exp(np.concatenate([[0.0], lg]))
    return price, dict(info, **extra)


def forecast_D4(model, pool, i, j, H, kmdd, cand=None):
    """D4：零漂移中心 + 状态相关形态，**幅度标定到可预测的回撤幅度**。

    与 D3 的区别只有两处，都是为了让"形态"这一档不靠方向也能站住：
      1. 形态先去漂移（只留起伏，不假装知道自己往哪走）；
      2. 起伏幅度按 `|MDD| = kmdd · σ_now · √H` 反解缩放系数——回撤幅度是唯一
         在严格样本外站住过的可预测量（V3.20/V3.21），方向不是。
    """
    pc, info = forecast_C(model, i, j, H)
    p0 = pc[0]
    if cand is None:
        cand = pool.candidates(i, j, info["map_seq"], H)
    if cand is None or kmdd is None:
        return np.full(H + 1, p0), dict(fallback="no_candidates")
    inc = np.asarray(cand["shape"], dtype=float)
    inc = inc - inc.mean()                       # 去漂移：只留起伏
    target = kmdd * float(pool.sig[i, j]) * np.sqrt(H)
    best, bs = np.inf, 0.0
    for s in np.linspace(0.1, 3.0, 30):
        mdd = abs(mdd_of(np.exp(np.concatenate([[0.0], s * np.cumsum(inc)]))))
        if abs(mdd - target) < best:
            best, bs = abs(mdd - target), float(s)
    lg = bs * np.cumsum(inc)
    price = p0 * np.exp(np.concatenate([[0.0], lg]))
    return price, dict(info, n_cand=cand["n"], k_mdd=float(kmdd), scale=bs,
                       mdd_target=float(target), mdd_got=float(-best + target))


# ---------------------------------------------------------------- 校准（只在训练段拟合）


def fit_blend(model, pool, samples, H, grid_a=None, grid_b=None, verbose=False):
    """在训练段的对照样本上，按**实测 MAE 最优**拟合 (a, b)。

    samples: [(i, j), ...]（只允许训练段内且窗口已成熟的点）
    """
    grid_a = np.asarray(grid_a if grid_a is not None else np.arange(0, 1.01, 0.25))
    grid_b = np.asarray(grid_b if grid_b is not None else np.arange(0.0, 1.01, 0.1))
    cen, shp, act = [], [], []
    for (i, j) in samples:
        pc, info = forecast_C(model, i, j, H)
        p0 = pc[0]
        cand = pool.candidates(i, j, info["map_seq"], H)
        if cand is None:
            continue
        act.append(pool.Lg[i + 1:i + 1 + H, j] - np.log(p0))
        cen.append(np.log(pc[1:] / p0))
        shp.append(np.cumsum(cand["shape"]))
    if len(act) < 20:
        return (0.0, 0.0), dict(n=len(act), reason="样本不足")
    A = np.stack(act); C = np.stack(cen); S = np.stack(shp)
    best = (np.inf, 0.0, 0.0)
    for a in grid_a:
        for b in grid_b:
            pred = a * C + b * S
            mae = float(np.mean(np.abs(np.exp(pred) - np.exp(A))))
            if mae < best[0]:
                best = (mae, float(a), float(b))
    if verbose:
        print("  校准：最优 a=%.2f b=%.2f（训练段 MAE %.5f，n=%d）" % (best[1], best[2], best[0], len(act)),
              flush=True)
    return (best[1], best[2]), dict(n=len(act), mae_in_sample=best[0])

