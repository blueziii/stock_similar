# -*- coding: utf-8 -*-
"""V2.8.2：把紫线从「逐点中位数 + 插值」改成「代表性情景路径」。

问题（已确认）：
  1. 主线的每个节点都是 0.5 分位回归 → 天然把波动往中间收缩，连起来容易趋平；
  2. 节点之间用 Fritsch–Carlson 平滑插值 → 曲线更圆滑，不像真实报价序列；
  3. 情景线只是叠加的装饰，不参与主线形状。

改法（不换模型、不放大收益）：
  · 趋势骨架 μ_t：按**每一期**训练（t=1..H），得到逐期增量，不再靠插值；
  · 残差 ε*_t：从**严格样本外的逐期收益残差**里做连续块抽样（块长 2/4/8 用数据选，不看好看）；
  · 路径：r_t = μ_t + s·ε*_t（s = 当前 EWMA 波动 / 该历史样本的波动，只用 as_of 之前信息），
         P_t = P_{t−1}·exp(r_t)，首点严格等于当前收盘价；
  · 主紫线：300 条候选里选**代表性情景（medoid）**——终点收益、实现波动、最大回撤、
    与原点的距离都接近中心；确定性选择（种子由 code+as_of 决定），刷新不变。

明确边界：这条线是**有代表性的可能走势**，不是数学期望、不是点预测，绝对收益能力并未提升。

用法：
    python -m trend.path_sim --period w --H 26            # 构建（约 1~2 分钟）
"""
import os
import sys
import json
import time
import hashlib
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from trend.data import TrendData, FEATURE_ORDER  # noqa: E402
from trend.path_model import make_regressor  # noqa: E402
from trend.path_neutral import xsec_mean  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")
BLOCKS = (2, 4, 8)


def sim_path(period, H):
    return os.path.join(OUT, f"path_sim_{period}_H{H}.pkl")


# ---------------- 构建：逐期趋势模型 + 逐期残差池 ----------------
def build(period="w", H=26, stride=None, seed=0, n_jobs=6, verbose=True,
          max_train_rows=260000, max_pool_rows=120000):
    t0 = time.time()
    td = TrendData(period)
    d = td.d
    if stride is None:
        stride = {"d": 10, "w": 3, "m": 1}.get(period, 3)
    mh = min(80, max(40, H))
    P = load_or_build_panel(td, H, stride, mh)
    X, didx, jidx, dates = P["X"], P["didx"], P["jidx"], P["dates"]
    vol_col = FEATURE_ORDER.index("vol_state")

    # 逐期训练的样本切分：前 75% 时点做训练，后 25% 做样本外残差池（标签成熟）
    ud = sorted(set(dates.tolist()))
    n = len(ud)
    cut = ud[int(round(n * 0.75))]
    cut_i = int(didx[np.isin(dates, [cut])].min())
    tr = didx + H <= cut_i
    pool = (didx >= cut_i) & (didx + H < d.T)
    # 行数上限：日线面板 80 万行 × H 个模型太慢；骨架模型对行数不敏感（已验 IC 不变）
    rng0 = np.random.default_rng(seed)
    tr_idx = np.where(tr)[0]
    if tr_idx.size > max_train_rows:
        tr_idx = rng0.choice(tr_idx, size=max_train_rows, replace=False)
    tr = np.zeros(len(didx), dtype=bool); tr[tr_idx] = True
    pool_idx = np.where(pool)[0]
    if pool_idx.size > max_pool_rows:
        pool_idx = rng0.choice(pool_idx, size=max_pool_rows, replace=False)
    pool = np.zeros(len(didx), dtype=bool); pool[pool_idx] = True
    if verbose:
        print(f"[sim] {period} H={H}：训练 {int(tr.sum())} 行 / 残差池 {int(pool.sum())} 行"
              f"（池子时点 {ud[int(round(n*0.75))]} 起）", flush=True)

    # 逐期目标：R_t (t=1..H)，去截面均值
    Y = {}
    for t in range(1, H + 1):
        y = np.full(len(didx), np.nan)
        ok = didx + t < d.T
        y[ok] = d.Lg[didx[ok] + t, jidx[ok]] - d.Lg[didx[ok], jidx[ok]]
        Y[t] = y - xsec_mean(y, didx)

    # 1) 逐期趋势模型
    reg = {}
    for t in range(1, H + 1):
        y = Y[t]
        s = tr & np.isfinite(y)
        if s.sum() < 5000:
            continue
        m = make_regressor(seed=seed, n_jobs=n_jobs)
        m.fit(X[s], y[s])
        reg[t] = m
        if verbose and t % 6 == 0:
            print(f"  逐期模型 {t}/{H}", flush=True)

    # 2) 样本外逐期残差池：ε_t = 实际单期超额收益 − 预测的单期增量
    pool_rows = np.where(pool)[0]
    if pool_rows.size < 3000:
        raise RuntimeError("残差池样本太少")
    mu = np.zeros((pool_rows.size, H), dtype=np.float32)      # 预测单期增量
    prev = np.zeros(pool_rows.size, dtype=np.float32)
    for t in range(1, H + 1):
        if t not in reg:
            mu[:, t - 1] = 0.0
            continue
        cum = reg[t].predict(X[pool_rows])
        mu[:, t - 1] = cum - prev
        prev = cum
    act = np.full((pool_rows.size, H), np.nan, dtype=np.float32)   # 实际单期超额收益
    prev_a = np.zeros(pool_rows.size, dtype=np.float32)
    i_all = didx[pool_rows]
    j_all = jidx[pool_rows]
    for t in range(1, H + 1):
        ok = i_all + t < d.T
        cum_a = np.full(pool_rows.size, np.nan, dtype=np.float32)
        if ok.any():
            cur = (d.Lg[i_all[ok] + t, j_all[ok]] - d.Lg[i_all[ok], j_all[ok]]).astype(np.float32)
            fin = np.isfinite(cur)
            v = cur[fin]
            if v.size:
                cur[fin] = v - float(np.mean(v))
            cum_a[ok] = cur
        act[:, t - 1] = cum_a - prev_a
        prev_a = np.where(np.isfinite(cum_a), cum_a, prev_a)
    eps = act - mu
    keep = np.isfinite(eps).all(axis=1)
    eps = eps[keep]
    pool_rows = pool_rows[keep]
    if eps.shape[0] < 500:
        raise RuntimeError(f"残差池完整样本太少（{eps.shape[0]} 行）")
    vol = X[pool_rows][:, vol_col].astype(np.float32)
    vol = np.where(np.isfinite(vol) & (vol > 0), vol, np.nanmedian(vol))

    # 3) 块长用数据选：让"重抽样序列的一阶自相关/波动聚集"最接近真实残差
    choice = _choose_block(eps, BLOCKS, seed=seed)
    if verbose:
        print(f"  块长选择：{choice['best']}（各块长的 AC1/AC|r| 偏差见 JSON）", flush=True)

    import joblib
    joblib.dump(dict(reg=reg, eps=eps, vol=vol, H=H, period=period, features=list(FEATURE_ORDER),
                     block=choice["best"], block_evidence=choice["evidence"],
                     pool_span=[str(ud[int(round(n * 0.75))]), ud[-1]],
                     trained_at=time.time(), n_pool=int(pool_rows.size)),
                sim_path(period, H))
    if verbose:
        print(f"  已保存 {sim_path(period, H)}（{(time.time()-t0):.0f}s，"
              f"池子 {pool_rows.size} 行 × {H} 期）", flush=True)
    return dict(reg=reg, eps=eps, vol=vol)


def _ac1(a):
    a = a[np.isfinite(a)]
    if a.size < 100:
        return np.nan
    x, y = a[:-1], a[1:]
    if x.std() < 1e-12 or y.std() < 1e-12:
        return np.nan
    return float(np.corrcoef(x, y)[0, 1])


def _choose_block(eps, blocks, seed=0):
    """块长选择：重抽样后序列的一阶自相关、|r| 自相关应最接近真实残差。"""
    rng = np.random.default_rng(seed)
    n, H = eps.shape
    real_ac1 = _ac1(eps.ravel())
    real_acr = _ac1(np.abs(eps).ravel())
    ev = {}
    for L in blocks:
        # 用该块长拼出若干条长度 H 的序列，统计同等指标
        seqs = []
        for _ in range(400):
            out = []
            while len(out) < H:
                r = int(rng.integers(0, n))
                st = int(rng.integers(0, max(1, H - L + 1)))
                out += eps[r, st:st + L].tolist()
            seqs.append(out[:H])
        s = np.array(seqs, dtype=np.float32)
        a1 = _ac1(s.ravel())
        ar = _ac1(np.abs(s).ravel())
        ev[L] = dict(ac1=round(float(a1), 4), acr=round(float(ar), 4),
                     d_ac1=round(abs(a1 - real_ac1), 4), d_acr=round(abs(ar - real_acr), 4))
    best = min(ev, key=lambda L: ev[L]["d_ac1"] + ev[L]["d_acr"])
    return dict(best=int(best), evidence=dict(real=dict(ac1=round(real_ac1, 4), acr=round(real_acr, 4)),
                                              by_block=ev))


# ---------------- 推理：代表性情景（medoid） ----------------
def _trend_increments(td, i, code, b):
    """当前时点的逐期趋势增量 μ_t（从逐期模型，不是插值）。"""
    from trend.path_predict import features_row
    x = features_row(td, i, code).reshape(1, -1)
    H = b["H"]
    mu = np.zeros(H)
    prev = 0.0
    for t in range(1, H + 1):
        m = b["reg"].get(t)
        if m is None:
            mu[t - 1] = 0.0
            continue
        cum = float(m.predict(x)[0])
        mu[t - 1] = cum - prev
        prev = cum
    return mu


def simulate(td, code, as_of_index=None, H=26, n_paths=300, n_show=6, verbose=False,
             lazy_build=True):
    import joblib
    fp = sim_path(td.period, H)
    if not os.path.exists(fp):
        if not lazy_build:
            return None
        try:                       # 按需构建：某个档位第一次分析时建一次（周 26 约 40s）
            build(td.period, H, verbose=False)
        except Exception:
            return None
    b = joblib.load(fp)
    d = td.d
    j = int(d.idx[code])
    ok = np.where(np.isfinite(d.Lg[:, j]))[0]
    i = int(ok[-1] if as_of_index is None else min(int(as_of_index), ok[-1]))
    p0 = float(np.exp(d.Lg[i, j]))
    mu = _trend_increments(td, i, code, b)
    eps, volpool = b["eps"], b["vol"]
    # 当前波动（只用 as_of 之前）：用特征里的 vol_state
    from trend.path_predict import features_row
    xrow = features_row(td, i, code)
    sig_now = float(xrow[FEATURE_ORDER.index("vol_state")])
    if not np.isfinite(sig_now) or sig_now <= 0:
        sig_now = float(np.nanmedian(volpool))
    L = int(b["block"])
    okrow = np.isfinite(eps).all(axis=1)
    eps = eps[okrow]
    volpool = volpool[okrow]
    n, Hh = eps.shape
    seed = int(hashlib.md5(f"{code}|{d.dates[i]}|{td.period}|{Hh}|sim".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    paths, rets = [], []
    for _ in range(n_paths):
        out, rows = [], []
        while len(out) < Hh:
            r = int(rng.integers(0, n))
            st = int(rng.integers(0, max(1, Hh - L + 1)))
            blk = eps[r, st:st + L]
            scale = float(np.clip(sig_now / max(1e-6, volpool[r]), 0.4, 2.5))
            out += (blk * scale).tolist()
            rows.append(r)
        r = np.array(out[:Hh], dtype=float) + mu[:Hh]
        paths.append(p0 * np.exp(np.cumsum(r)))
        rets.append(r)
    paths = np.array(paths)
    rets = np.array(rets)
    # medoid：终点收益 / 实现波动 / 最大回撤 / 与中心路径的偏离 都靠中间
    term = np.log(paths[:, -1] / p0)
    rv = np.std(rets, axis=1)
    mdd = np.array([_mdd(p) for p in paths])
    center = np.median(paths, axis=0)
    dist = np.mean(np.abs(np.log(paths / center)), axis=1)
    def z(v):
        m = np.median(v)
        s = np.median(np.abs(v - m)) or 1e-9
        return np.abs(v - m) / s
    score = z(term) + z(rv) + z(mdd) + z(dist)
    order = np.argsort(score)
    med = int(order[0])
    alt = [int(k) for k in order[1:1 + n_show]]
    def to_path(p, first):
        out = [{"step": 0, "price": round(float(first), 2)}]
        out += [{"step": int(t + 1), "price": round(float(p[t]), 2)} for t in range(Hh)]
        return out
    skel = p0 * np.exp(np.cumsum(mu[:Hh]))
    return dict(
        H=Hh, block=L, p0=round(p0, 2), n_paths=n_paths,
        trend=[round(float(v) * 100, 3) for v in mu],           # 每期趋势增量（%）
        medoid=to_path(paths[med], p0),
        trend_path=to_path(skel, p0),                 # 纯骨架（无残差），供图上一根细点线
        scenarios=[to_path(paths[k], p0) for k in alt],
        metrics=dict(medoid_end_ret=round(float(np.expm1(term[med])) * 100, 2),
                     medoid_vol=round(float(rv[med]) * 100, 2),
                     medoid_mdd=round(float(mdd[med]) * 100, 2),
                     pool_median_end=round(float(np.expm1(np.median(term))) * 100, 2),
                     pool_vol_median=round(float(np.median(rv)) * 100, 2)),
        note=("代表性走势情景（从 300 条里选出的 medoid）：不是点预测、不是数学期望，"
              "趋势骨架来自逐期模型、起伏来自样本外残差的连续块抽样"),
        block_evidence=b.get("block_evidence"), pool_span=b.get("pool_span"))


def _mdd(p):
    peak = np.maximum.accumulate(p)
    return float(np.min(p / peak - 1.0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--stride", type=int, default=None)
    a = ap.parse_args()
    build(a.period, a.H, a.stride)
