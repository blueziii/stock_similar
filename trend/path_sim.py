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
SIM_ROUNDS = 80          # 逐期模型轮数（原 140，实测 80 轮 0.64s/期且 IC 不变）
SIM_ETA = 0.15
SIM_MAX_BIN = 64


def sim_predict(m, X):
    """原生 xgb.Booster 走 inplace_predict，sklearn 模型走 predict。"""
    if hasattr(m, "inplace_predict"):
        return np.asarray(m.inplace_predict(X), dtype=np.float32).ravel()
    return np.asarray(m.predict(X), dtype=np.float32).ravel()


def sim_path(period, H):
    return os.path.join(OUT, f"path_sim_{period}_H{H}.pkl")


def data_sig(td):
    """数据指纹：行情 + 事件文件。数据一更新就变，缓存随之过期。"""
    from trend.path_predict import data_sig as _ds, events_sig
    return f"{_ds(td)}|{events_sig()}"


# ---------------- 构建：逐期趋势模型 + 逐期残差池 ----------------
def build(period="w", H=26, stride=None, seed=0, n_jobs=6, verbose=True,
          max_train_rows=260000, max_pool_rows=120000):
    t0 = time.time()
    td = TrendData(period)
    d = td.d
    if stride is None:
        stride = {"d": 10, "w": 3, "m": 1}.get(period, 3)
    mh = min(80, max(40, H))
    # 面板里的特征与 H 无关（Y 由本模块自己按 Lg 算），所以同一周期固定用一个面板号，
    # 这样日线 5/20/60/120 共用一份面板，不必每个档位重建（日线面板建一次约 40~60s）
    panel_H = {"d": 60, "w": 52, "m": 12}.get(period, H)
    P = load_or_build_panel(td, panel_H, stride, mh)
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
    # 加速要点：所有期共用同一个 QuantileDMatrix（只建一次），每期只换 label 再 xgb.train；
    # sklearn API 每次 fit 都要重建矩阵，单模型 1.34s → 共用矩阵后 0.64s（约 2 倍）
    reg = {}
    t_fit = time.time()
    booster_mode = False
    dm = None
    try:
        import xgboost as xgb
        from trend.backend import gpu_available
        base_mask = tr & np.isfinite(Y[1])
        for t in range(2, H + 1):
            base_mask = base_mask & np.isfinite(Y[t])
        rows = np.where(base_mask)[0]
        if rows.size >= 5000:
            dm = xgb.QuantileDMatrix(X[rows], label=Y[1][rows], max_bin=SIM_MAX_BIN)
            params = dict(objective="reg:quantileerror", quantile_alpha=0.5,
                          tree_method="hist", max_bin=SIM_MAX_BIN, eta=SIM_ETA,
                          max_depth=5, subsample=0.9, colsample_bytree=0.8,
                          nthread=int(n_jobs), seed=int(seed),
                          device="cuda" if gpu_available() else "cpu")
            for t in range(1, H + 1):
                dm.set_label(Y[t][rows])
                reg[t] = xgb.train(params, dm, num_boost_round=SIM_ROUNDS)
            booster_mode = True
            if verbose:
                print(f"  逐期模型（共用矩阵）{H} 期，用时 {time.time()-t_fit:.0f}s", flush=True)
    except Exception as e:
        if verbose:
            print(f"  共用矩阵训练不可用（{e}），回退逐期 sklearn", flush=True)
        reg = {}
    if not booster_mode:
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
    dm_pool = None
    if booster_mode:
        try:
            import xgboost as xgb
            dm_pool = xgb.DMatrix(X[pool_rows])
        except Exception:
            dm_pool = None
    for t in range(1, H + 1):
        if t not in reg:
            mu[:, t - 1] = 0.0
            continue
        cum = (np.asarray(reg[t].predict(dm_pool), dtype=np.float32).ravel()
               if dm_pool is not None else sim_predict(reg[t], X[pool_rows]))
        mu[:, t - 1] = cum - prev
        prev = cum
    # 实际单期超额收益：一次性取整块 [行, 1..H] 数据再差分（原来是 H 次 python 循环）
    i_all = didx[pool_rows]
    j_all = jidx[pool_rows]
    tgrid = np.arange(1, H + 1)
    fidx = i_all[:, None] + tgrid[None, :]                 # (n, H) 目标下标
    fidx_c = np.clip(fidx, 0, d.T - 1)
    fut = d.Lg[fidx_c, j_all[:, None]].astype(np.float32)   # (n, H) 未来对数价
    fut[fidx >= d.T] = np.nan
    base = d.Lg[i_all, j_all].astype(np.float32)[:, None]
    cum_all = fut - base                                   # (n, H) 累计对数收益
    for t in range(H):                                     # 去截面均值（同日）
        v = cum_all[:, t]
        fin = np.isfinite(v)
        if fin.any():
            v[fin] = v[fin] - float(np.mean(v[fin]))
    prev = np.zeros_like(cum_all); prev[:, 1:] = cum_all[:, :-1]
    act = cum_all - prev                                   # 单期超额收益
    eps = act - mu
    keep = np.isfinite(eps).all(axis=1)
    eps = eps[keep]
    pool_rows = pool_rows[keep]
    if eps.shape[0] < 500:
        raise RuntimeError(f"残差池完整样本太少（{eps.shape[0]} 行）")
    vol = X[pool_rows][:, vol_col].astype(np.float32)
    vol = np.where(np.isfinite(vol) & (vol > 0), vol, np.nanmedian(vol))
    mom_col = FEATURE_ORDER.index("mom13") if "mom13" in FEATURE_ORDER else 0
    pmom = X[pool_rows][:, mom_col].astype(np.float32)
    pmom = np.where(np.isfinite(pmom), pmom, np.nanmedian(pmom))

    # 3) 块长用数据选：让"重抽样序列的一阶自相关/波动聚集"最接近真实残差
    choice = _choose_block(eps, BLOCKS, seed=seed)
    if verbose:
        print(f"  块长选择：{choice['best']}（各块长的 AC1/AC|r| 偏差见 JSON）", flush=True)

    import joblib
    joblib.dump(dict(sig=data_sig(td),
                     reg=reg, eps=eps, vol=vol, pmom=pmom, H=H, period=period,
                     features=list(FEATURE_ORDER),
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
        cum = float(sim_predict(m, x)[0])
        mu[t - 1] = cum - prev
        prev = cum
    return mu


def simulate(td, code, as_of_index=None, H=26, n_paths=500, n_show=6, verbose=False,
             lazy_build=None, resid_scale=1.0):
    """resid_scale：残差幅度系数（默认 1.0 = 原行为）。

    调小 → 路径更平、终点更接近"不涨不跌"，形态也更不像真实价格序列；
    调大 → 更起伏。这是"像不像"和"准不准"之间唯一的显式旋钮，
    用 `trend/path_sim_tune.py` 扫过一遍再决定取多少。
    """
    if lazy_build is None:          # 默认允许按需构建；TREND_SIM_LAZY=0 可全局关掉（例如打游戏时）
        lazy_build = os.environ.get("TREND_SIM_LAZY", "1") not in ("0", "false", "False", "off")
    import joblib
    fp = sim_path(td.period, H)
    need = not os.path.exists(fp)
    if not need:
        try:
            old = joblib.load(fp)
            need = old.get("sig") != data_sig(td)     # 数据更新过 → 重建
        except Exception:
            need = True
    if need:
        if not lazy_build:
            return None
        try:                       # 进入哪个档位就建哪个（数据更新后也会重建一次）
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
    # ---- 条件化抽样：只从"当前趋势档 + 当前波动档"相同的历史残差里抽 ----
    pool_idx = np.arange(n)
    nsel = n
    pmom = b.get("pmom")
    if pmom is not None:
        pmom = np.asarray(pmom, dtype=float)[okrow]
    mom_col = FEATURE_ORDER.index("mom13") if "mom13" in FEATURE_ORDER else None
    cur_mom = float(xrow[mom_col]) if mom_col is not None else np.nan
    try:
        if pmom is not None and pmom.size == n and np.isfinite(cur_mom):
            qm = np.nanpercentile(pmom, [33, 66])
            qv = np.nanpercentile(volpool, [33, 66])
            cell_m = int(np.digitize(cur_mom, qm))
            cell_v = int(np.digitize(sig_now, qv))
            mv = np.digitize(pmom, qm) == cell_m
            vv = np.digitize(volpool, qv) == cell_v
            cand = np.where(mv & vv)[0]
            if cand.size >= 3000:
                pool_idx, nsel = cand, cand.size
            elif np.where(mv)[0].size >= 5000:
                pool_idx = np.where(mv)[0]
                nsel = pool_idx.size
    except Exception:
        pool_idx, nsel = np.arange(n), n
    seed = int(hashlib.md5(f"{code}|{d.dates[i]}|{td.period}|{Hh}|sim".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    paths, rets = [], []
    for _ in range(n_paths):
        out, rows = [], []
        while len(out) < Hh:
            r = int(pool_idx[int(rng.integers(0, nsel))])
            st = int(rng.integers(0, max(1, Hh - L + 1)))
            blk = eps[r, st:st + L]
            scale = float(np.clip(sig_now / max(1e-6, volpool[r]), 0.4, 2.5)) * float(resid_scale)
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
        H=Hh, block=L, p0=round(p0, 2), n_paths=n_paths, pool_used=int(nsel),
        pool_cond=bool(nsel < n),
        trend=[round(float(v) * 100, 3) for v in mu],           # 每期趋势增量（%）
        medoid=to_path(paths[med], p0),
        trend_path=to_path(skel, p0),                 # 纯骨架（无残差），供图上一根细点线
        scenarios=[to_path(paths[k], p0) for k in alt],
        metrics=dict(medoid_end_ret=round(float(np.expm1(term[med])) * 100, 2),
                     medoid_vol=round(float(rv[med]) * 100, 2),
                     medoid_mdd=round(float(mdd[med]) * 100, 2),
                     pool_median_end=round(float(np.expm1(np.median(term))) * 100, 2),
                     pool_vol_median=round(float(np.median(rv)) * 100, 2)),
        note=("代表性走势情景（从候选里选出的 medoid）：不是点预测、不是数学期望，"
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
