# -*- coding: utf-8 -*-
"""V3.0：残差情景路径 —— 严格按 as_of 隔离的 walk-forward 设计。

## 这一版修了什么（2026-12）

### P0 残差池的未来信息泄漏（最要命的一条）

旧实现：训练集取"前 75% 时点"，后 25% 时点做样本外残差池，然后**整池**给所有
`as_of_index` 用。于是给 2025-06 回放生成的紫线，可以从 2025-07、2026 的残差里抽形状
（那时还没发生）。`trend/replay.py` 与 `trend/path_roll.py`（含 `path_roll_shrink`）
全都踩在这个上面。

现在：
  · 残差池每条记录都带 `pool_didx`（该残差所属的观测时点下标）；
  · `simulate()` 只允许用 `pool_didx + H <= as_of_index` 的残差（预测窗口在 as_of 时已走完）；
  · 条件化分档（趋势档/波动档）的三分位阈值**只用筛选后的池**计算；
  · 筛选后不足 `MIN_POOL` 条就明确返回 None（"当时没有足够的成熟残差"），不伪造。

### P1 骨架只用旧行情训练

旧实现骨架模型只在前 75% 时点训练，`data` 更新到 2026-12 了，模型还停在更早。
现在用 walk-forward：
  · 时点切成 `1 + n_blocks` 段，第 0 段只做初始训练；
  · 第 b 段（b≥1）用"截至该段开始、标签已成熟"的数据训练模型，再在该段内预测，
    得到**真正的样本外**残差（同时留档该段的模型）；
  · 最终骨架模型用**全部标签已成熟的数据**重训，供"当前时点"的实盘预测使用；
  · `simulate(as_of)` 按 as_of 落在哪一段选模型：段内 → 用该段模型（因果）；
    已是最后一根 K 线 → 用最终模型。as_of 早于第一个 OOF 段 → 返回 None。

这样"改 as_of 之后的行情不会改变 as_of 之前的预测"这条不变式才真正成立
（测试见 `tests/test_no_lookahead.py`）。

### P2 块长的自相关口径

旧 `_choose_block` 把 `(n, H)` 残差矩阵 `ravel()` 成一维再算 AC(1)，于是
"上一行末尾 → 下一行开头"被当成连续时间。现在按**每一行单独**算 AC(1)/AC(|r|)
再取平均，重抽样出来的序列用同一口径。

## 缓存

`data/trend/path_sim_{period}_H{H}.pkl`，有效期由 `cache_payload()` 里那一串签名决定：
`SIM_VERSION` + `ENGINE_VERSION` + 特征清单 + 周期/档位 + 行情签名 + 事件签名 +
所有影响数值的参数（块长候选、轮数、学习率、max_bin、seed、折数）。
任何一项变了就重建，不再只看行情文件大小。

用法：
    python -m trend.path_sim --period w --H 26          # 构建（约 2~6 分钟）
"""
import os
import sys
import time
import hashlib
import argparse
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from trend.data import TrendData, FEATURE_ORDER  # noqa: E402
from trend.path_model import make_regressor  # noqa: E402
from trend.path_predict import (load_or_build_panel, data_sig, events_sig,  # noqa: E402
                                PANEL_H, N_BLOCKS)

OUT = os.path.join(ROOT, "data", "trend")
BLOCKS = (2, 4, 8)
SIM_ROUNDS = 80          # 逐期模型轮数（原 140，实测 80 轮 0.64s/期且 IC 不变）
SIM_ETA = 0.15
SIM_MAX_BIN = 64
# 缓存口径版本：eps 定义、骨架训练方式、块长统计口径、抽样方式任一改动都要 bump
# v3.1：训练目标补回"同日全市场截面去均值"（v3.0 漏掉，骨架会带上市场漂移）
# v3.2：产物里增加 params（stride/采样上限/折数…），签名改为覆盖全部输入
SIM_VERSION = "sim-v3.2-2026-12"
# 折数 N_BLOCKS 定义在 path_predict（分类器折要用同一份），这里从那里导入
# 筛选后残差池的最小行数；不足就明确"当时没有足够成熟样本"
MIN_POOL = 500
# 条件化抽样时每个格子至少要有的行数
MIN_CELL = 3000
MIN_CELL_BY_MOM = 5000


def sim_predict(m, X):
    """原生 xgb.Booster 走 inplace_predict，sklearn 模型走 predict。"""
    if hasattr(m, "inplace_predict"):
        return np.asarray(m.inplace_predict(X), dtype=np.float32).ravel()
    return np.asarray(m.predict(X), dtype=np.float32).ravel()


def sim_path(period, H):
    return os.path.join(OUT, f"path_sim_{period}_H{H}.pkl")


def build_params(period, H, stride, n_blocks, seed, max_train_rows, max_pool_rows,
                 blocks=BLOCKS):
    """一次构建的**全部输入参数**。存进 pkl，签名由它算出来。

    以前签名只覆盖了「版本 + 行情 + 特征 + 折数 + 块长候选 + 轮数/学习率/max_bin/seed」，
    漏了**事件文件**、**stride**、**max_train_rows / max_pool_rows**。
    也就是说事件数据更新、或者改了采样上限，旧缓存会被误判为有效。
    """
    return dict(period=str(period), H=int(H), stride=int(stride), n_blocks=int(n_blocks),
                blocks=[int(x) for x in blocks], seed=int(seed),
                max_train_rows=int(max_train_rows), max_pool_rows=int(max_pool_rows))


def cache_payload(td, params):
    """决定缓存能否复用的全部输入（字符串形式，同时存进 pkl 便于诊断）。"""
    from trend import ENGINE_VERSION
    p = params
    return "|".join([
        SIM_VERSION, ENGINE_VERSION, p["period"], str(p["H"]),
        ",".join(FEATURE_ORDER),
        data_sig(td),                       # 行情
        events_sig(),                       # 事件文件（原来漏了）
        "stride=%d" % p["stride"],          # 采样步长（原来漏了）
        "nb=%d" % p["n_blocks"], "blk=%s" % (tuple(p["blocks"]),),
        "rounds=%d" % SIM_ROUNDS, "eta=%s" % SIM_ETA, "max_bin=%d" % SIM_MAX_BIN,
        "seed=%d" % p["seed"],
        "max_train=%d" % p["max_train_rows"],   # 采样上限（原来漏了）
        "max_pool=%d" % p["max_pool_rows"],     # 采样上限（原来漏了）
    ])


def cache_sig(td, params):
    return hashlib.md5(cache_payload(td, params).encode("utf-8")).hexdigest()


def cache_ok(b, td, H=None):
    """本地缓存是否还能用。返回 (ok, 原因)。签名覆盖全部输入参数。"""
    if not b:
        return False, "缓存为空"
    p = b.get("params")
    if not isinstance(p, dict):
        return False, "缓存没有参数记录（旧格式，需重建）"
    if H is not None and int(p.get("H", -1)) != int(H):
        return False, "档位不一致（缓存 H=%s）" % p.get("H")
    if b.get("sig") != cache_sig(td, p):
        return False, "签名不一致（行情/事件/特征/参数/版本变过）"
    for k in ("reg", "eps", "pool_didx", "vol", "pmom", "blocks"):
        if k not in b:
            return False, "缺少字段 %s" % k
    if list(b.get("features") or []) != list(FEATURE_ORDER):
        return False, "特征清单变了"
    return True, ""


# ---------------- 截面口径 ----------------
def _xsec_mean_full(d, i_uniq, H):
    """每个池时点、每期 k 的**全市场**截面平均累计对数收益。

    与训练标签同口径（`labels()` 里 y 减去的是同一观测日全市场同 k 期收益的均值），
    旧实现拿"池内这几百行"自己 demean，是不够格的近似。

    试过按 t 向量化成"一次算一张 (时点数 × 股票数) 的矩阵"，**反而更慢**
    （w26：20ms → 57ms），因为每次只要算一行、每行只有 5000 个数，
    numpy 的 nanmean 已经是 C 循环，向量化多出来的大数组分配/掩码复制才是开销。
    保持逐时点实现，只把警告静音和"稀疏时点不给值"的守卫写清楚。
    """
    i_uniq = np.asarray(i_uniq, dtype=int)
    out = np.full((i_uniq.size, H), np.nan, dtype=np.float64)
    for a, i in enumerate(i_uniq):
        if i >= d.T:
            continue
        base = d.Lg[i].astype(np.float64)
        for t in range(1, H + 1):
            if i + t >= d.T:
                break
            v = d.Lg[i + t].astype(np.float64) - base
            v = v[np.isfinite(v)]
            if v.size >= 20:
                out[a, t - 1] = float(v.mean())
    return out


# ---------------- 训练 ----------------
def _train_nodes(X, Y, rows, H, seed, n_jobs, verbose=False, tag=""):
    """在给定行上逐期训练；优先 xgboost 共用 QuantileDMatrix，失败回退 sklearn。

    rows 可以是布尔掩码或下标数组。
    """
    reg = {}
    booster_mode = False
    dm = None
    idx = np.where(rows)[0] if np.asarray(rows).dtype == bool else np.asarray(rows)
    okm = np.isfinite(Y[1][idx])
    for t in range(2, H + 1):
        okm &= np.isfinite(Y[t][idx])
    try:
        import xgboost as xgb
        from trend.backend import gpu_available
        r = idx[okm]
        if r.size >= 5000:
            dm = xgb.QuantileDMatrix(X[r], label=Y[1][r], max_bin=SIM_MAX_BIN)
            params = dict(objective="reg:quantileerror", quantile_alpha=0.5,
                          tree_method="hist", max_bin=SIM_MAX_BIN, eta=SIM_ETA,
                          max_depth=5, subsample=0.9, colsample_bytree=0.8,
                          nthread=int(n_jobs), seed=int(seed),
                          device="cuda" if gpu_available() else "cpu")
            for t in range(1, H + 1):
                dm.set_label(Y[t][r])
                reg[t] = xgb.train(params, dm, num_boost_round=SIM_ROUNDS)
            booster_mode = True
            if verbose:
                print(f"    {tag}逐期模型（共用矩阵）{H} 期，{r.size:,} 行", flush=True)
    except Exception as e:
        if verbose:
            print(f"    {tag}共用矩阵训练不可用（{e}），回退逐期 sklearn", flush=True)
        reg = {}
    if not booster_mode:
        for t in range(1, H + 1):
            y = Y[t]
            s = np.zeros(len(Y[t]), dtype=bool)
            s[idx] = True
            s &= np.isfinite(y)
            if s.sum() < 5000:
                continue
            m = make_regressor(seed=seed, n_jobs=n_jobs)
            m.fit(X[s], y[s])
            reg[t] = m
            if verbose and t % 6 == 0:
                print(f"    {tag}逐期模型 {t}/{H}", flush=True)
    return reg, booster_mode


def _cum_predict(reg, X_rows, H, booster_mode, tag=""):
    """逐期累计预测 → (n, H) 的累计对数收益预测。"""
    n = X_rows.shape[0]
    cum = np.zeros((n, H), dtype=np.float32)
    dm = None
    if booster_mode:
        try:
            import xgboost as xgb
            dm = xgb.DMatrix(X_rows)
        except Exception:
            dm = None
    for t in range(1, H + 1):
        if t not in reg:
            continue
        v = (np.asarray(reg[t].predict(dm), dtype=np.float32).ravel()
             if dm is not None else sim_predict(reg[t], X_rows))
        cum[:, t - 1] = v
    return cum


def build(period="w", H=26, stride=None, seed=0, n_jobs=6, verbose=True,
          max_train_rows=260000, max_pool_rows=120000, n_blocks=None, save=True):
    t0 = time.time()
    td = TrendData(period)
    d = td.d
    if stride is None:
        stride = {"d": 10, "w": 3, "m": 1}.get(period, 3)
    nb = int(n_blocks or N_BLOCKS.get(period, 3))
    mh = min(80, max(40, H))
    # 面板里的 X 与 H 无关（Y 由本模块自己按 Lg 算），同一周期固定用一个面板号，
    # 这样日线 5/20/60/120 共用一份面板（建一次 40~60s），path_band 也共用同一份。
    # require_label=False：不要求当期标签已成熟，否则面板会被 panel_H 截断，
    # 最近 panel_H 期的行情根本进不了训练集。
    panel_H = PANEL_H.get(period, H)
    P = load_or_build_panel(td, panel_H, stride, mh, verbose=verbose, require_label=False)
    X, didx, jidx, dates = P["X"], P["didx"], P["jidx"], P["dates"]

    # ---- 逐期目标：R_t = ln(C_{i+t}/C_i)，**减去同日全市场截面均值** ----
    # 这一步不能省：紫线的口径是"零漂移中心 + 个股相对强弱"（见 trend/path_neutral.py）。
    # 训练目标不去均值，模型就会去学"市场会怎么走"（那部分已在 path_market 里被否决），
    # 骨架会带上市场漂移，跟后面用超额残差拼出来的路径也不是一个量纲——
    # 实测漏掉这一步后，周线 52 档的检验段 |对数误差| 从 0.30 涨到 2.01。
    uidx = np.unique(didx)
    pos_of = np.searchsorted(uidx, didx)                     # 每行属于哪个观测日
    M_all = _xsec_mean_full(d, uidx, H)                      # (n_uniq_dates, H) 全市场截面均值
    Y = {}
    for t in range(1, H + 1):
        y = np.full(len(didx), np.nan)
        ok = didx + t < d.T
        y[ok] = d.Lg[didx[ok] + t, jidx[ok]] - d.Lg[didx[ok], jidx[ok]]
        Y[t] = y - M_all[pos_of, t - 1]                      # 截面超额（与残差同口径）

    # ---- walk-forward 切分：第 0 段只做初始训练，第 1..nb 段出样本外残差 ----
    cuts = np.array_split(uidx, nb + 1)
    segs = []
    for b in range(1, nb + 1):
        lo = int(cuts[b][0])
        hi = int(cuts[b + 1][0]) if b < nb else d.T
        segs.append(dict(idx=b, start=lo, end=hi,
                         first_date=str(d.dates[min(lo, d.T - 1)]),
                         last_date=str(d.dates[min(hi - 1, d.T - 1)]),
                         n_dates=int(cuts[b].size)))
    if verbose:
        print(f"[sim] {period} H={H} stride={stride} 折数 {nb}："
              f"初始训练段 didx<{segs[0]['start']}；样本外 "
              + " / ".join(s["first_date"] for s in segs), flush=True)

    rng = np.random.default_rng(seed)
    eps_parts, didx_parts, rows_parts, block_models = [], [], [], []
    for sg in segs:
        tr = (didx + H <= sg["start"])
        tr_idx = np.where(tr)[0]
        if tr_idx.size > max_train_rows:
            tr_idx = rng.choice(tr_idx, size=max_train_rows, replace=False)
            tr_idx.sort()
        tr_m = np.zeros(len(didx), dtype=bool)
        tr_m[tr_idx] = True
        pool = (didx >= sg["start"]) & (didx < sg["end"]) & (didx + H < d.T)
        pool_idx = np.where(pool)[0]
        if pool_idx.size < 500:
            if verbose:
                print(f"  折 {sg['idx']}：样本外行数只有 {pool_idx.size}，跳过", flush=True)
            continue
        if pool_idx.size > max_pool_rows // nb:
            pool_idx = rng.choice(pool_idx, size=max_pool_rows // nb, replace=False)
            pool_idx.sort()
        reg, booster = _train_nodes(X, Y, tr_m, H, seed, n_jobs, verbose,
                                    tag=f"折{sg['idx']} ")
        if not reg:
            continue
        cum = _cum_predict(reg, X[pool_idx], H, booster)
        block_models.append(dict(idx=sg["idx"], start=sg["start"], end=sg["end"],
                                 first_date=sg["first_date"], last_date=sg["last_date"],
                                 n_train=int(tr_idx.size), n_pool=int(pool_idx.size),
                                 reg=reg))
        eps_parts.append((pool_idx, cum))
        if verbose:
            print(f"  折 {sg['idx']} {sg['first_date']} ~ {sg['last_date']}："
                  f"训练 {tr_idx.size:,} 行 → 样本外 {pool_idx.size:,} 行", flush=True)

    if not eps_parts:
        raise RuntimeError("没有可用的样本外折，无法构造残差池")
    if verbose:
        print(f"  逐期模型总共 {len(block_models)} 折 × 最多 {H} 个节点，"
              f"用时 {time.time()-t0:.0f}s", flush=True)

    # ---- 残差：实际单期超额收益 − 该折模型预测的单期增量 ----
    pool_idx_all = np.concatenate([p[0] for p in eps_parts])
    i_all = didx[pool_idx_all]
    j_all = jidx[pool_idx_all]
    Hs = H
    tgrid = np.arange(1, Hs + 1)
    fidx = i_all[:, None] + tgrid[None, :]
    fidx_c = np.clip(fidx, 0, d.T - 1)
    fut = d.Lg[fidx_c, j_all[:, None]].astype(np.float32)
    fut[fidx >= d.T] = np.nan
    base = d.Lg[i_all, j_all].astype(np.float32)[:, None]
    cum_all = fut - base                                     # (n, H) 原始累计收益
    # 减同日全市场截面均值——直接用上面那份 M_all，保证与训练目标**完全同一口径**
    cum_all = cum_all - M_all[pos_of[pool_idx_all]]
    prev = np.zeros_like(cum_all)
    prev[:, 1:] = cum_all[:, :-1]
    act = cum_all - prev                                     # 单期超额收益
    mu = np.zeros_like(cum_all)
    off = 0
    for (pidx, cum_b) in eps_parts:
        n_b = pidx.size
        prev_b = np.zeros_like(cum_b)
        prev_b[:, 1:] = cum_b[:, :-1]
        mu[off:off + n_b] = cum_b - prev_b
        off += n_b
    eps = act - mu
    keep = np.isfinite(eps).all(axis=1)
    eps = eps[keep].astype(np.float32)
    pool_didx = i_all[keep].astype(np.int32)
    pool_rows = pool_idx_all[keep]
    if eps.shape[0] < MIN_POOL:
        raise RuntimeError(f"残差池完整样本太少（{eps.shape[0]} 行，要求 ≥{MIN_POOL}）")
    vol_col = FEATURE_ORDER.index("vol_state")
    vol = X[pool_rows][:, vol_col].astype(np.float32)
    vol = np.where(np.isfinite(vol) & (vol > 0), vol, np.nanmedian(vol))
    mom_col = FEATURE_ORDER.index("mom13") if "mom13" in FEATURE_ORDER else 0
    pmom = X[pool_rows][:, mom_col].astype(np.float32)
    pmom = np.where(np.isfinite(pmom), pmom, np.nanmedian(pmom))

    # ---- 最终骨架模型：用**全部标签已成熟的数据**重训（让模型吃到最新行情）----
    tr_all = (didx + H < d.T)
    tr_all_idx = np.where(tr_all)[0]
    if tr_all_idx.size > max_train_rows:
        tr_all_idx = rng.choice(tr_all_idx, size=max_train_rows, replace=False)
        tr_all_idx.sort()
    tr_all_m = np.zeros(len(didx), dtype=bool)
    tr_all_m[tr_all_idx] = True
    reg_final, _ = _train_nodes(X, Y, tr_all_m, H, seed, n_jobs, verbose, tag="最终 ")
    if not reg_final:
        raise RuntimeError("最终骨架模型训练失败")
    # 最终模型的因果边界：训练标签最晚落在这一期；as_of >= 它才算没用未来
    _didx_tr = didx[tr_all_m]
    reg_causal_from = int(_didx_tr.max() + H) if _didx_tr.size else 0
    reg_causal_at = str(d.dates[min(reg_causal_from, d.T - 1)]) if reg_causal_from else ""

    choice = _choose_block(eps, BLOCKS, seed=seed)
    if verbose:
        print(f"  块长选择：{choice['best']}（各块长的 AC 偏差见 JSON）", flush=True)

    params = build_params(period, H, stride, nb, seed, max_train_rows, max_pool_rows)
    sig_payload = cache_payload(td, params)
    out = dict(sig=hashlib.md5(sig_payload.encode("utf-8")).hexdigest(),
               sig_payload=sig_payload,
               params=params,
               version=SIM_VERSION, features=list(FEATURE_ORDER), H=int(H), period=period,
               n_blocks=nb, stride=int(stride), seed=int(seed),
               reg=reg_final,                 # 实盘用：全部成熟数据
               reg_causal_from=reg_causal_from,   # as_of >= 它才允许用最终模型
               reg_causal_at=reg_causal_at,
               blocks=block_models,           # 历史 as_of 用：当时可用的模型
               eps=eps, pool_didx=pool_didx, vol=vol, pmom=pmom,
               block=choice["best"], block_evidence=choice["evidence"],
               pool_span=[str(d.dates[int(pool_didx.min())]),
                          str(d.dates[int(pool_didx.max())])],
               pool_cond_note="残差全部来自 walk-forward 样本外折；使用时再按 as_of 筛成熟度",
               trained_at=time.time(), n_pool=int(pool_didx.size),
               n_train_final=int(tr_all_idx.size))
    if save:
        from trend.path_predict import atomic_dump
        os.makedirs(OUT, exist_ok=True)
        atomic_dump(out, sim_path(period, H))       # 先写 .tmp：不留半个文件给在线请求
        if verbose:
            print(f"  已保存 {sim_path(period, H)}（{os.path.getsize(sim_path(period,H))/1e6:.1f} MB，"
                  f"共 {time.time()-t0:.0f}s，残差池 {pool_didx.size:,} 行 × {H} 期）", flush=True)
    return out


# ---------------- 块长：按行算自相关 ----------------
def _ac1_rows(a):
    """(n, L) 的每一行单独算一阶自相关，再对有限值取平均。

    旧实现 `ravel()` 后整体算 AC，会把"上一行末尾 → 下一行开头"当成连续时间。
    """
    a = np.asarray(a, dtype=np.float64)
    if a.ndim == 1:
        a = a[None, :]
    if a.shape[1] < 3:
        return np.nan
    x, y = a[:, :-1], a[:, 1:]
    xm = x - np.nanmean(x, axis=1, keepdims=True)
    ym = y - np.nanmean(y, axis=1, keepdims=True)
    num = np.nansum(xm * ym, axis=1)
    den = np.sqrt(np.nansum(xm ** 2, axis=1) * np.nansum(ym ** 2, axis=1))
    with np.errstate(invalid="ignore", divide="ignore"):
        r = num / den
    r = r[np.isfinite(r)]
    return float(np.mean(r)) if r.size else np.nan


def _choose_block(eps, blocks, seed=0, n_sim=400):
    """块长选择：重抽样后的 AC(1) / AC(|r|) 应最接近真实残差（都是按行统计后取平均）。"""
    rng = np.random.default_rng(seed)
    n, H = eps.shape
    real_ac1 = _ac1_rows(eps)
    real_acr = _ac1_rows(np.abs(eps))
    if not np.isfinite(real_ac1) or not np.isfinite(real_acr):
        # 期数太少（比如 H=1）算不出自相关，退回最短块：没有证据就不假装选过
        return dict(best=int(blocks[0]),
                    evidence=dict(real=dict(ac1=None, acr=None), by_block={},
                                  method="per_row_ac1",
                                  note="H 太小，无法估计自相关，取最短块长"))
    ev = {}
    for L in blocks:
        seqs = np.empty((n_sim, H), dtype=np.float32)
        for s in range(n_sim):
            out = []
            while len(out) < H:
                r = int(rng.integers(0, n))
                st = int(rng.integers(0, max(1, H - L + 1)))
                out += eps[r, st:st + L].tolist()
            seqs[s] = np.asarray(out[:H], dtype=np.float32)
        a1 = _ac1_rows(seqs)
        ar = _ac1_rows(np.abs(seqs))
        ev[L] = dict(ac1=round(float(a1), 4), acr=round(float(ar), 4),
                     d_ac1=round(abs(a1 - real_ac1), 4), d_acr=round(abs(ar - real_acr), 4))
    best = min(ev, key=lambda L: ev[L]["d_ac1"] + ev[L]["d_acr"])
    return dict(best=int(best), evidence=dict(real=dict(ac1=round(real_ac1, 4),
                                                       acr=round(real_acr, 4)),
                                             by_block=ev,
                                             method="per_row_ac1"))


# ---------------- 推理 ----------------
def _models_for(b, i):
    """as_of 时点该用哪套模型。返回 (reg, label) 或 (None, 原因)。

    因果要求：只能用"训练标签全部在 as_of 之前成熟"的模型。
      · 最终模型训练到 `didx + H < T`，最后一个标签落在 `reg_causal_from`，
        所以只有 as_of >= reg_causal_from 时用它才是因果的（实盘就是这种情况）；
      · 否则用 as_of 所在的样本外折模型（该折只用折起点之前的数据训练）；
      · as_of 早于第一个折 → 当时没有可用的因果模型，返回 None（不伪造）。
    """
    blocks = b.get("blocks") or []
    if not blocks:
        return None, "缓存里没有折模型（旧格式），请重建"
    live_from = int(b.get("reg_causal_from") or 0)
    if live_from and i >= live_from:
        return b.get("reg") or {}, "最终模型（训练到 %s）" % b.get("reg_causal_at", "")
    for sg in blocks:
        if sg["start"] <= i < sg["end"]:
            return sg.get("reg") or {}, "折 %d（训练截至 %s）" % (sg["idx"], sg["first_date"])
    return None, ("as_of 早于第一个样本外折（%s），当时没有可用的因果模型"
                  % blocks[0]["first_date"])


def _trend_increments(td, i, code, reg, H, xrow=None):
    """当前时点的逐期趋势增量 μ_t（来自指定模型，不是插值）。

    xrow：可传入已经算好的特征行，省一次 features_row（安全，纯只读）。
    DMatrix 每请求新建一份，**不要跨请求共享**：Booster/DMatrix 都不是线程安全的，
    而 Flask 是 threaded=True，浏览器一次并发好几个请求。
    """
    from trend.path_predict import features_row
    x = (features_row(td, i, code) if xrow is None else np.asarray(xrow)).reshape(1, -1)
    dm = None
    try:
        import xgboost as xgb
        if any(hasattr(m, "inplace_predict") for m in reg.values()):
            dm = xgb.DMatrix(x)
    except Exception:
        dm = None
    mu = np.zeros(H)
    prev = 0.0
    for t in range(1, H + 1):
        m = reg.get(t)
        if m is None:
            mu[t - 1] = 0.0
            continue
        cum = float(m.predict(dm)[0]) if (dm is not None and hasattr(m, "inplace_predict")) \
            else float(sim_predict(m, x)[0])
        mu[t - 1] = cum - prev
        prev = cum
    return mu


def _load_cache(td, H):
    """读 path_sim 缓存。走 path_predict 的 mtime 缓存，避免每请求重读几十~上百 MB。"""
    from trend.path_predict import load_pkl_cached
    fp = sim_path(td.period, H)
    if not os.path.exists(fp):
        return None
    try:
        return load_pkl_cached(fp)
    except Exception:
        return None


def simulate(td, code, as_of_index=None, H=26, n_paths=500, n_show=6, verbose=False,
             lazy_build=None, resid_scale=1.0):
    """代表性情景路径。

    resid_scale：残差幅度系数（默认 1.0）。调小 → 路径更平；调大 → 更起伏。
    这是"像不像"和"准不准"之间唯一的显式旋钮，`trend/path_sim_tune.py` 扫过一遍再定。

    **严格因果**：只用 as_of 当时可用的模型 + as_of 之前已经走完预测窗口的残差。
    拿不到就返回 None（调用方必须能处理 None，不要伪造一条线）。
    """
    if lazy_build is None:
        lazy_build = os.environ.get("TREND_SIM_LAZY", "1") not in ("0", "false", "False", "off")
    b = _load_cache(td, H)
    ok, why = cache_ok(b, td, H)
    if not ok:
        if not lazy_build:
            return None
        try:
            build(td.period, H, verbose=False)
        except Exception:
            return None
        b = _load_cache(td, H)
        ok, why = cache_ok(b, td, H)
        if not ok:
            return None
    d = td.d
    j = int(d.idx[code])
    valid = np.where(np.isfinite(d.Lg[:, j]))[0]
    i = int(valid[-1] if as_of_index is None else min(int(as_of_index), valid[-1]))
    p0 = float(np.exp(d.Lg[i, j]))
    Hh = int(b["H"])

    reg, model_used = _models_for(b, i)
    if reg is None:
        return None
    # 特征行只算一次：骨架增量与"当前波动档"都用它（原来各算一遍）
    from trend.path_predict import features_row
    xrow = features_row(td, i, code)
    mu = _trend_increments(td, i, code, reg, Hh, xrow=xrow)

    # ---- P0：残差池按成熟度隔离 ----
    eps_all, vol_all, pmom_all = b["eps"], b["vol"], b["pmom"]
    pool_didx = np.asarray(b["pool_didx"], dtype=np.int64)
    matured = (pool_didx + Hh <= i) & (pool_didx + 1 < d.T)
    eps = eps_all[matured]
    volpool = vol_all[matured]
    pmomP = pmom_all[matured] if pmom_all is not None else None
    n_matured = int(matured.sum())
    if n_matured < MIN_POOL:
        return None                      # 当时没有足够的成熟残差，宁可不出图

    # 当前波动（只用 as_of 之前）
    sig_now = float(xrow[FEATURE_ORDER.index("vol_state")])
    if not np.isfinite(sig_now) or sig_now <= 0:
        sig_now = float(np.nanmedian(volpool))
    Lb = int(b["block"])
    okrow = np.isfinite(eps).all(axis=1)
    eps = eps[okrow].astype(np.float64)
    volpool = volpool[okrow]
    pmomP = pmomP[okrow] if pmomP is not None else None
    n, _ = eps.shape

    # ---- 条件化抽样：只从"当前趋势档 + 当前波动档"相同的**已成熟**残差里抽 ----
    # 三分位阈值只用筛选后的池（旧实现用的是整池，等于偷看了 as_of 之后的分位）
    pool_idx = np.arange(n)
    nsel = n
    mom_col = FEATURE_ORDER.index("mom13") if "mom13" in FEATURE_ORDER else None
    cur_mom = float(xrow[mom_col]) if mom_col is not None else np.nan
    try:
        if pmomP is not None and pmomP.size == n and np.isfinite(cur_mom):
            qm = np.nanpercentile(pmomP, [33, 66])
            qv = np.nanpercentile(volpool, [33, 66])
            cell_m = int(np.digitize(cur_mom, qm))
            cell_v = int(np.digitize(sig_now, qv))
            mv = np.digitize(pmomP, qm) == cell_m
            vv = np.digitize(volpool, qv) == cell_v
            cand = np.where(mv & vv)[0]
            if cand.size >= MIN_CELL:
                pool_idx, nsel = cand, cand.size
            elif np.where(mv)[0].size >= MIN_CELL_BY_MOM:
                pool_idx = np.where(mv)[0]
                nsel = pool_idx.size
    except Exception:
        pool_idx, nsel = np.arange(n), n

    seed = int(hashlib.md5(f"{code}|{d.dates[i]}|{td.period}|{Hh}|{b.get('sig','')}|sim"
                           .encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    paths, rets = [], []
    for _ in range(n_paths):
        out = []
        while len(out) < Hh:
            r = int(pool_idx[int(rng.integers(0, nsel))])
            st = int(rng.integers(0, max(1, Hh - Lb + 1)))
            blk = eps[r, st:st + Lb]
            scale = float(np.clip(sig_now / max(1e-6, volpool[r]), 0.4, 2.5)) * float(resid_scale)
            out += (blk * scale).tolist()
        r_ = np.array(out[:Hh], dtype=float) + mu[:Hh]
        paths.append(p0 * np.exp(np.cumsum(r_)))
        rets.append(r_)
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
        H=Hh, block=Lb, p0=round(p0, 2), n_paths=n_paths, pool_used=int(nsel),
        pool_cond=bool(nsel < n), pool_matured=int(n_matured), pool_total=int(len(pool_didx)),
        as_of=str(d.dates[i]), as_of_index=int(i),
        model_used=model_used, causal=True,
        trend=[round(float(v) * 100, 3) for v in mu],
        medoid=to_path(paths[med], p0),
        trend_path=to_path(skel, p0),
        scenarios=[to_path(paths[k], p0) for k in alt],
        metrics=dict(medoid_end_ret=round(float(np.expm1(term[med])) * 100, 2),
                     medoid_vol=round(float(rv[med]) * 100, 2),
                     medoid_mdd=round(float(mdd[med]) * 100, 2),
                     pool_median_end=round(float(np.expm1(np.median(term))) * 100, 2),
                     pool_vol_median=round(float(np.median(rv)) * 100, 2)),
        note=("代表性走势情景（medoid）：不是点预测、不是数学期望；趋势骨架来自当时可用的模型，"
              "起伏来自 as_of 之前已成熟的样本外残差"),
        block_evidence=b.get("block_evidence"), pool_span=b.get("pool_span"))


def _mdd(p):
    peak = np.maximum.accumulate(p)
    return float(np.min(p / peak - 1.0))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--stride", type=int, default=None)
    ap.add_argument("--n-blocks", type=int, default=None)
    a = ap.parse_args()
    build(a.period, a.H, a.stride, n_blocks=a.n_blocks)
