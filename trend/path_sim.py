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
import json
import hashlib
import argparse
import threading
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from trend.data import TrendData, FEATURE_ORDER, FEATURE_VERSION  # noqa: E402
from trend.progress import Progress  # noqa: E402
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
# v3.3：残差池中心化（去掉模型样本外偏差造成的 +2.6%~3.2% 假漂移，见 eps_bias 字段）
# v3.4：**中心化改为按 as_of 现算**——v3.3 存的是"对全部 OOF 残差求的均值"再落盘，
#       历史 as_of 的模拟会用上它之后那些折的偏差（未来信息），而成熟度筛选发生在中心化之后，
#       等于筛不掉。现在落盘 `eps_raw`（未去偏），`simulate()` 先筛成熟行、再对这一批求偏差、再去偏。
# v3.5：残差池子抽样从"随机抽"改成"2 的幂等距"（随机抽会让池子内容取决于未来数据的长短）
# v3.6：模拟随机种子不再掺缓存签名（数据一更新，同一历史时点的 500 条抽样会整批换掉）
# v3.7：折锚点默认改成 fixed（见 SIM_FOLD_ANCHOR），并且 `cache_ok` 强制校验
#       `bias_scope == "per_asof"` —— 光靠版本号，忘 bump 一次就会让旧口径的缓存混进来。
# v3.12（V3.50）：**块长按折选择**（`block_by_fold`）。原来块长由整池残差（含 as_of 之后
#       那些折的行）的 AC 选出，截掉未来行情后池子变短 → 块长可能变 → 随机种子跟着变 →
#       同一个历史时点的 500 条抽样整批换掉（"池/偏差/模型全同、只有形状不同"）。
SIM_VERSION = "sim-v3.12-2026-12"
# 折数 N_BLOCKS 定义在 path_predict（分类器折要用同一份），这里从那里导入
# 筛选后残差池的最小行数；不足就明确"当时没有足够成熟样本"
MIN_POOL = 500
# 条件化抽样时每个格子至少要有的行数
MIN_CELL = 3000
MIN_CELL_BY_MOM = 5000
# 建面板时要求的最少历史根数：**按周期给常数**（不要依赖 H，否则同一周期会生成多份 170MB 面板）
PANEL_MIN_HIST = {"d": 40, "w": 40, "m": 24}
# fixed 锚点时每折的**固定期数**（单位：唯一观测时点个数，绝对锚点，不随数据总量变化）。
# 取值必须让每个周期都切得出 ≥2 个样本外折（否则 build 会报"没有可用的样本外折"）：
#   日线 stride=10 → 约 192 个时点，20 → 8 折；周线 stride=3 → 约 135 个，40 → 2 折；
#   月线 stride=1 → 96 个，12 → 7 折。
# 月线折长 24 → 12（V3.54）：折长必须 **≥ H** 才能让"折起点之前的标签成熟"有足够训练行，
# H=24 的档位在 24 期折长下第一折几乎凑不出成熟行（实测 build 报"没有可用的样本外折"）；
# 改成 12 期折长后 m_1/3/6/12/24 都能建出来，而且月线折数从 3 变 7、残差池更厚。
# 这一改会改变月线 sim 缓存签名（`n_blocks` 进签名），所以**月线四档必须重建**。
FIXED_FOLD_LEN = {"d": 20, "w": 40, "m": 12}


def _anchor_mode():
    """折锚点方式：默认 **fixed**。

    `frac`（按总样本长度等分）会让新数据一到就整体右移：同一个历史 as_of 被分到另一折、
    换一套折模型与残差池，紫线随之改变（`scripts/check_causal_rebuild.py` 里那三条
    "历史预测不可复现"就是这么暴露出来的）。`fixed` 用绝对期数锚定，历史时点的折永不变。
    """
    return os.environ.get("SIM_FOLD_ANCHOR", "fixed").lower()


def sim_predict(m, X):
    """原生 xgb.Booster 走 inplace_predict，sklearn 模型走 predict。"""
    if hasattr(m, "inplace_predict"):
        return np.asarray(m.inplace_predict(X), dtype=np.float32).ravel()
    return np.asarray(m.predict(X), dtype=np.float32).ravel()


def sim_path(period, H):
    return os.path.join(OUT, f"path_sim_{period}_H{H}.pkl")


def _per_seg_cap(max_pool_rows):
    """每折残差池的行数上限。

    **只依赖 `max_pool_rows`（固定参数）**，不再除以折数 nb —— nb 会随数据增长变化，
    一变化历史残差池的取样规则就变，历史预测也就不再可复现。
    """
    return max(2000, int(max_pool_rows) // 4)


def _stride_pow2(n, cap):
    """最小的 2 的幂步长，使 ceil(n/step) <= cap。步长取 2 的幂 → 池子长大不到一倍时取样不变。"""
    if n <= cap:
        return 1
    step = 1
    while n // step > cap or (n + step - 1) // step > cap:
        step *= 2
    return int(step)


def build_params(period, H, stride, n_blocks, seed, max_train_rows, max_pool_rows,
                 blocks=BLOCKS):
    """一次构建的**全部输入参数**。存进 pkl，签名由它算出来。

    以前签名只覆盖了「版本 + 行情 + 特征 + 折数 + 块长候选 + 轮数/学习率/max_bin/seed」，
    漏了**事件文件**、**stride**、**max_train_rows / max_pool_rows**。
    也就是说事件数据更新、或者改了采样上限，旧缓存会被误判为有效。

    `fold_len`（V3.54 补）：`n_blocks` 是**算出来的**，而签名又是拿"缓存里存的 params"去算的，
    所以改了 `FIXED_FOLD_LEN` 这种代码常量时旧缓存会一路通过——月线折长 24→12 就这么被判成
    "已有效"。现在把折长本身写进 params，并在 `cache_ok` 里与当前常量**独立比对**。
    """
    return dict(period=str(period), H=int(H), stride=int(stride), n_blocks=int(n_blocks),
                blocks=[int(x) for x in blocks], seed=int(seed),
                max_train_rows=int(max_train_rows), max_pool_rows=int(max_pool_rows),
                fold_len=int(FIXED_FOLD_LEN.get(str(period), 40)))


def cache_payload(td, params):
    """决定缓存能否复用的全部输入（字符串形式，同时存进 pkl 便于诊断）。

    全部走 `p.get(..., 缺省)`：旧格式/半成品的 `params` 应当被判成"签名不一致 → 重建"，
    而不是在这里抛 KeyError（那会让 `/api/trend/path` 直接 500，整站趋势功能不可用）。
    """
    from trend import ENGINE_VERSION as _EV
    p = params or {}

    def g(k, d="-"):
        v = p.get(k, d)
        return str(d if v is None else v)

    return "|".join([
        SIM_VERSION, _EV, g("period"), g("H"),
        ",".join(FEATURE_ORDER),
        data_sig(td),                       # 行情
        events_sig(),                       # 事件文件（原来漏了）
        "stride=%s" % g("stride"),          # 采样步长（原来漏了）
        "nb=%s" % g("n_blocks"), "blk=%s" % (tuple(p.get("blocks") or ()),),
        "rounds=%d" % SIM_ROUNDS, "eta=%s" % SIM_ETA, "max_bin=%d" % SIM_MAX_BIN,
        "seed=%s" % g("seed"),
        "max_train=%s" % g("max_train_rows"),   # 采样上限（原来漏了）
        "max_pool=%s" % g("max_pool_rows"),     # 采样上限（原来漏了）
        # 折锚点方式也要进签名：否则从 frac 切到 fixed 之后旧缓存仍被判有效，
        # 看到的还是"边界随数据漂移"的那一版。
        "anchor=%s" % _anchor_mode(),
        # 折长（fixed 锚点的代码常量）也要进签名：`nb` 是算出来的，
        # 单靠 `nb` 挡不住"改了常量但缓存里存的是旧 nb"这种情况。
        "foldL=%s" % g("fold_len"),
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
    if H is not None:
        try:
            if int(p.get("H", -1)) != int(H):
                return False, "档位不一致（缓存 H=%s）" % p.get("H")
        except (TypeError, ValueError):
            return False, "缓存档位字段坏了（H=%r）" % (p.get("H"),)
    try:
        ok_sig = b.get("sig") == cache_sig(td, p)
    except Exception as e:                 # 参数残缺 → 一律判"需重建"，不抛给调用方
        return False, "签名无法比对（%r）" % (e,)
    if not ok_sig:
        return False, "签名不一致（行情/事件/特征/参数/版本变过）"
    # 折长是**代码常量**，签名又是拿"缓存里存的 params"算的 → 必须独立比对，
    # 否则改了 `FIXED_FOLD_LEN` 旧缓存仍被判有效（V3.54：月线折长 24→12 时踩到）。
    if _anchor_mode() == "fixed":
        try:
            want_L = int(FIXED_FOLD_LEN.get(str(p.get("period")), 40))
            if int(p.get("fold_len", -1)) != want_L:
                return False, ("折长变了（缓存 %s → 现在 %s），需重建"
                               % (p.get("fold_len"), want_L))
        except (TypeError, ValueError):
            return False, "缓存没有折长字段（旧格式），需重建"
    for k in ("reg", "eps", "pool_didx", "vol", "pmom", "blocks", "block_by_fold"):
        if k not in b:
            return False, "缺少字段 %s" % k
    if list(b.get("features") or []) != list(FEATURE_ORDER):
        return False, "特征清单变了"
    # 去偏口径必须是"按 as_of 现算"。签名里已经含 SIM_VERSION，但版本号忘 bump 时
    # 旧缓存（全局去偏）会一路通过 —— 这里加一道**独立于版本号**的保险。
    if b.get("bias_scope") != "per_asof":
        return False, "残差去偏口径过旧（bias_scope=%r），需要重建" % (b.get("bias_scope"),)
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
    # 面板里的 X 与 H 无关（Y 由本模块自己按 Lg 算），所以 min_hist 也**不能**依赖 H：
    # 原来写 `mh = min(80, max(40, H))`，而 mh 进了 `_panel_sig`，于是 H=5/20/60/120
    # 各生成一份 170MB 的面板（注释还写着"共用一份"）。这里固定成每周期一个常数。
    mh = PANEL_MIN_HIST.get(period, 40)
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

    # 折边界默认 **fixed**（见 `_anchor_mode`）：新数据一到，`frac` 会让所有边界整体右移，
    # 同一个历史 as_of 可能落进另一折、用另一套折模型与残差池 → 页面上的紫线会变。
    # `fixed` 用绝对期数锚定（`FIXED_FOLD_LEN`），历史时点所属的折永远不变。
    # 想退回旧行为可以设 `SIM_FOLD_ANCHOR=frac`（会改变缓存签名，需要重建）。
    _anchor = _anchor_mode()
    if _anchor == "fixed":
        _L = int(FIXED_FOLD_LEN.get(period, 40))
        nb = max(1, int(len(uidx) // _L) - 1)
        # `SIM_FOLD_NB`：只给"截断未来再重建"的因果复现测试用。
        # 那个测试要比较"同一历史时点在两份重建里的紫线是否完全一致"，而截断会让折数变少、
        # 最后一折的右端被数据末端裁掉（那是 V3.10 为了让缓存不随数据长度变化而刻意做的），
        # 于是两张折几何本来就不一样，测的就不是泄漏了。
        # 这里允许把折数也钉住，让两次重建的折几何**完全相同**（生产不设这个环境变量）。
        _nb_env = os.environ.get("SIM_FOLD_NB")
        if _nb_env:
            nb = max(1, int(_nb_env))
        cuts = [uidx[i * _L:min((i + 1) * _L, len(uidx))] for i in range(nb + 1)]
        cuts = [c if c.size else np.array([uidx[-1]], dtype=uidx.dtype) for c in cuts]
    else:
        cuts = np.array_split(uidx, nb + 1)
    segs = []
    for b in range(1, nb + 1):
        lo = int(cuts[b][0])
        # 最后一折的右端：**fixed 锚点下按 uidx 的"位置 + L"算**，不能用 d.T ——
        # 用 d.T 的话"最后一段"会随数据长度变长/变短（截断历史就变短），
        # 于是这一段的行数、池子取样步长、残差池内容全都跟着变，
        # 历史 as_of 的紫线也就不再可复现（scripts/check_causal_rebuild.py 抓到的正是这个）。
        # 注意单位：`FIXED_FOLD_LEN` 是**唯一时点个数**，而 lo/hi 是 K 线下标，
        # 两者之间差一个 stride，所以必须经 uidx 换算（直接 `lo + L` 会把折切成 1/3 长）。
        if b < nb:
            hi = int(cuts[b + 1][0])
        elif _anchor == "fixed":
            _pos = int(np.searchsorted(uidx, lo))
            hi = int(uidx[min(_pos + int(FIXED_FOLD_LEN.get(period, 40)), len(uidx) - 1)])
        else:
            hi = d.T
        segs.append(dict(idx=b, start=lo, end=hi,
                         first_date=str(d.dates[min(lo, d.T - 1)]),
                         last_date=str(d.dates[min(hi - 1, d.T - 1)]),
                         n_dates=int(cuts[b].size)))
    if segs and segs[-1]["end"] < d.T - 1 and os.environ.get("SIM_TAIL_FOLD", "1") != "0":
        # ---- 补一条"尾折"：起点锚定、终点到数据末端 ----
        # 原来最后一折的右端写死成 `uidx[pos + L]`，末端会留一截"既不在任何折里、
        # 也还没到最终模型生效点"的空档：日线 605 根、周线 4 根。落在空档里的 as_of
        # 拿不到任何模型，`GET /api/trend/replay?period=d&back=13` 直接报
        # "这一档还没有可用的因果模型"（V3.31 查出的生产缺口）。
        #
        # 修法**不是**把最后一折拉长（那会让它的起点随数据漂移，破坏"历史时点所属的折
        # 永远不变"），而是**追加**一折：起点 = 原最后一折的终点（绝对锚定，不随数据变），
        # 终点 = 数据末端。它同样只用 `didx + H <= 折起点` 的数据训练，所以是因果的；
        # 随数据增长的只是这一折的**长度**，而落在它里面的 as_of 本来就是"最近"的时点。
        lo = int(segs[-1]["end"])
        segs.append(dict(idx=int(segs[-1]["idx"]) + 1, start=lo, end=int(d.T),
                         first_date=str(d.dates[min(lo, d.T - 1)]),
                         last_date=str(d.dates[d.T - 1]),
                         n_dates=int(np.count_nonzero((uidx >= lo) & (uidx < d.T)))))
    if verbose:
        print(f"[sim] {period} H={H} stride={stride} 折数 {nb}："
              f"初始训练段 didx<{segs[0]['start']}；样本外 "
              + " / ".join(s["first_date"] for s in segs), flush=True)

    rng = np.random.default_rng(seed)
    eps_parts, didx_parts, rows_parts, block_models = [], [], [], []
    # 逐折进度（桌面端插件读 `进度 n/m`；折数 ≤ 10，不会刷屏）
    _pg = Progress(total=len(segs), label="进度", enabled=verbose)
    for sg in segs:
        tr = (didx + H <= sg["start"])
        tr_idx = np.where(tr)[0]
        if tr_idx.size > max_train_rows:
            # 抽样时保留**最近**的那一段（行按 (时点, 股票) 排好序，取尾部即可），
            # 原来的 `rng.choice(..., replace=False)` 是均匀随机抽：既不是注释说的"全部"，
            # 也会把"最近期"随机丢掉，与"让模型吃到最新行情"的目的相反；
            # 而且 reg_causal_from 由抽样后的最大 didx 决定，重抽一次因果边界就跳。
            tr_idx = tr_idx[-int(max_train_rows):]
        tr_m = np.zeros(len(didx), dtype=bool)
        tr_m[tr_idx] = True
        pool = (didx >= sg["start"]) & (didx < sg["end"]) & (didx + H < d.T)
        pool_idx = np.where(pool)[0]
        if pool_idx.size < 500:
            # 残差不够的折（典型是"尾折"：它比 H 还短，凑不出一个成熟窗口）**不能整折丢掉**：
            # 残差是给形状用的，而 `simulate()` 还需要**模型**才能出线。整折丢掉的话，
            # 落在这一折里的 as_of 依然拿不到模型 → 回放继续报"没有可用的因果模型"。
            # 所以这里保留模型、不贡献残差（残差池里反正还有前面几折的成熟样本）。
            reg, booster = _train_nodes(X, Y, tr_m, H, seed, n_jobs, verbose,
                                        tag=f"折{sg['idx']} ")
            if reg:
                block_models.append(dict(idx=sg["idx"], start=sg["start"], end=sg["end"],
                                         first_date=sg["first_date"], last_date=sg["last_date"],
                                         n_train=int(tr_idx.size), n_pool=0, reg=reg))
            if verbose:
                print(f"  折 {sg['idx']} {sg['first_date']} ~ {sg['last_date']}："
                      f"样本外行数只有 {pool_idx.size}，只留模型、不留残差", flush=True)
            _pg.tick(extra=f"（折 {sg['idx']}）")
            continue
        if pool_idx.size > _per_seg_cap(max_pool_rows):
            # **不能随机抽**：`rng.choice` 抽掉哪些行，取决于"池子有多大"，
            # 而池子大小 = 未来数据的多少 → 历史 as_of 的残差池不再是历史数据的函数
            # （`scripts/check_causal_rebuild.py` 实测：截掉未来后同一时点的成熟残差
            #  从 11,980 变成 27,614，紫线跟着变）。
            # 改成**按 2 的幂等距**取子集：只要池子没长大到需要更大步长，取到的行完全不变。
            pool_idx = pool_idx[::_stride_pow2(pool_idx.size, _per_seg_cap(max_pool_rows))]
        reg, booster = _train_nodes(X, Y, tr_m, H, seed, n_jobs, verbose,
                                    tag=f"折{sg['idx']} ")
        if not reg:
            continue
        cum = _cum_predict(reg, X[pool_idx], H, booster)
        block_models.append(dict(idx=sg["idx"], start=sg["start"], end=sg["end"],
                                 first_date=sg["first_date"], last_date=sg["last_date"],
                                 n_train=int(tr_idx.size), n_pool=int(pool_idx.size),
                                 reg=reg))
        eps_parts.append((int(sg["idx"]), pool_idx, cum))
        if verbose:
            print(f"  折 {sg['idx']} {sg['first_date']} ~ {sg['last_date']}："
                  f"训练 {tr_idx.size:,} 行 → 样本外 {pool_idx.size:,} 行", flush=True)
        _pg.tick(extra=f"（折 {sg['idx']}）")

    if not eps_parts:
        raise RuntimeError("没有可用的样本外折，无法构造残差池")
    if verbose:
        print(f"  逐期模型总共 {len(block_models)} 折 × 最多 {H} 个节点，"
              f"用时 {time.time()-t0:.0f}s", flush=True)

    # ---- 残差：实际单期超额收益 − 该折模型预测的单期增量 ----
    pool_idx_all = np.concatenate([p[1] for p in eps_parts])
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
    for (_fidx, pidx, cum_b) in eps_parts:
        n_b = pidx.size
        prev_b = np.zeros_like(cum_b)
        prev_b[:, 1:] = cum_b[:, :-1]
        mu[off:off + n_b] = cum_b - prev_b
        off += n_b
    eps = act - mu
    keep = np.isfinite(eps).all(axis=1)
    eps_raw = eps[keep].astype(np.float32)
    # **残差必须在抽样前中心化，但偏差只能按 as_of 现算**。
    # v3.3 的做法是：在这里对**全部** OOF 残差求一次均值、减掉、再落盘。问题是
    # `simulate()` 的成熟度筛选（`pool_didx + H <= as_of`）发生在**落盘之后**，
    # 于是历史 as_of 的模拟用到的偏差里，混进了它之后那些折的残差 —— 未来信息。
    # 现在只落盘原始残差 `eps_raw`，偏差在 `simulate()` 里用"已成熟的那一批"现算。
    # （这里的 eps_bias 只用于诊断/对照，不参与任何抽样。）
    eps_bias_global = eps_raw.mean(axis=0)
    pool_didx = i_all[keep].astype(np.int32)
    pool_rows = pool_idx_all[keep]
    if eps_raw.shape[0] < MIN_POOL:
        raise RuntimeError(f"残差池完整样本太少（{eps_raw.shape[0]} 行，要求 ≥{MIN_POOL}）")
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
        # 同上：保留最近的一段，而不是均匀随机抽（那会把"最近行情"一起随机丢掉，
        # 与注释"让模型吃到最新行情"相反，也会让 reg_causal_from 随抽样漂移）
        tr_all_idx = tr_all_idx[-int(max_train_rows):]
    tr_all_m = np.zeros(len(didx), dtype=bool)
    tr_all_m[tr_all_idx] = True
    reg_final, _ = _train_nodes(X, Y, tr_all_m, H, seed, n_jobs, verbose, tag="最终 ")
    if not reg_final:
        raise RuntimeError("最终骨架模型训练失败")
    # 最终模型的因果边界：训练标签最晚落在这一期；as_of >= 它才算没用未来
    _didx_tr = didx[tr_all_m]
    reg_causal_from = int(_didx_tr.max() + H) if _didx_tr.size else 0
    reg_causal_at = str(d.dates[min(reg_causal_from, d.T - 1)]) if reg_causal_from else ""

    # 块长选择只看残差的自相关结构（去均值不改变 AC），用原始残差即可
    choice = _choose_block(eps_raw, BLOCKS, seed=seed)
    # ---- V3.50：块长必须**按折**选，只用该折自己的残差 ----
    # 为什么：块长决定了 `simulate()` 里的随机种子（种子串里含 block），所以块长一变，
    # 同一个历史时点的 500 条抽样整批换掉、medoid 形状跟着变。而原来这个块长是用
    # **整池残差**（含 as_of 之后那些折的行）的 AC 选出来的 —— 截掉未来行情后池子变短，
    # AC 变了 → 块长可能变 → 紫线形状变了。这正是 V3.32 记录的
    # "骨架/模型/池行数/偏差全同、只有形状不同"（`scripts/check_causal_rebuild.py` FAIL）。
    # 改成每折各选一次后，第 k 折的块长只由第 k 折的残差（绝对锚定的那段）决定，
    # 与数据末端无关；实盘（用最终模型）取**最后一个有残差的折**的块长。
    block_by_fold = {}
    _off = 0
    for (_fidx, pidx, _cum) in eps_parts:
        n_b = pidx.size
        seg_eps = eps[_off:_off + n_b]
        _off += n_b
        seg_ok = np.isfinite(seg_eps).all(axis=1)
        seg_eps = seg_eps[seg_ok]
        if seg_eps.shape[0] >= 500:
            block_by_fold[str(int(_fidx))] = int(
                _choose_block(seg_eps.astype(np.float32), BLOCKS, seed=seed)["best"])
    if block_by_fold:
        block_live = int(block_by_fold[sorted(block_by_fold, key=int)[-1]])
    else:
        block_live = int(choice["best"])
    if verbose:
        print(f"  块长选择：全局 {choice['best']}，按折 "
              + " / ".join(f"折{k}:{v}" for k, v in sorted(block_by_fold.items(), key=lambda x: int(x[0])))
              + f"，实盘用 {block_live}（各块长的 AC 偏差见 JSON）", flush=True)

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
               # 折边界本身也留档：复盘时要知道某个历史 as_of 落在哪一折、边界是哪几期
               fold_anchor=str(_anchor_mode()),
               fold_cuts=[str(d.dates[min(int(c[0]), d.T - 1)]) for c in cuts],
               # `eps_raw` = **未去偏**的 walk-forward 样本外残差。去偏在 `simulate()` 里
               # 用"as_of 时已成熟的那一批"现算（v3.4 起），不再落盘一个全局偏差。
               # `eps` 键保留成同一份原始残差（旧含义是"已去偏"，见 SIM_VERSION v3.4 说明）。
               eps=eps_raw, eps_raw=eps_raw, pool_didx=pool_didx, vol=vol, pmom=pmom,
               bias_scope="per_asof",
               eps_bias_global=[float(v) for v in eps_bias_global],   # 只作诊断，不参与抽样
               block=block_live, block_by_fold=block_by_fold,
               block_evidence=choice["evidence"],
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
    # 块长不能 >= H：那样 `integers(0, max(1, H-L+1))` 恒取 0（只剩"行首 H 个值"），
    # 块内起点失去随机性，"用 AC 比较块长"这件事本身也就没有证据了
    # （现网 m_H3 选了 block=8、m_H6 也选了 8、m_H1 选了 2）。
    blocks = [int(L) for L in blocks if int(L) < int(H)] or [max(1, min(int(H) - 1, 2))]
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
def _block_for(b, i):
    """as_of 时点该用哪个块长：**该折自己**选出来的那个（V3.50）。

    块长参与随机种子（`code|date|period|H|SIM_VERSION|block`），所以块长一变，
    同一个历史时点的 500 条抽样整批换掉。原来块长由整池残差（含 as_of 之后那些折）
    的 AC 选出 → 截掉未来行情后池子变短、块长可能变、紫线形状跟着变
    （`scripts/check_causal_rebuild.py` 的 FAIL 就是这个）。现在按折存档：
    第 k 折的 as_of 用第 k 折的块长；实盘（最终模型）用最后一个有残差的折。
    """
    bb = b.get("block_by_fold") or {}
    if not bb:
        return int(b.get("block") or 0) or None
    live_from = int(b.get("reg_causal_from") or 0)
    key = None
    if not (live_from and i >= live_from):
        for sg in (b.get("blocks") or []):
            if sg["start"] <= i < sg["end"]:
                key = str(sg["idx"])
                break
        if key is None:
            return int(b.get("block") or 0) or None
        if key not in bb:                     # 该折残差太少没选过 → 用最早一折的（绝对锚定）
            key = sorted(bb, key=int)[0]
    if key is None:                           # 实盘
        key = sorted(bb, key=int)[-1]
    return int(bb[key])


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
        reg = b.get("reg") or {}
        # 空 dict 不是"可用模型"：以前 `or {}` 让缺失模型变成 mu 全 0 的水平直线，
        # 还照样标着 model_used="最终模型"。这里明确判 None。
        if not reg:
            return None, "缓存里没有最终模型（内容不完整），请重建"
        return reg, "最终模型（训练到 %s）" % b.get("reg_causal_at", "")
    for sg in blocks:
        if sg["start"] <= i < sg["end"]:
            reg = sg.get("reg") or {}
            if not reg:
                return None, "折 %d 的模型缺失（缓存不完整），请重建" % sg.get("idx")
            return reg, "折 %d（训练截至 %s）" % (sg["idx"], sg["first_date"])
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
    """读 path_sim 缓存（每次真的反序列化，见下）。

    注意：**不能说"走 mtime 缓存"**。`path_predict.load_pkl_cached` 的进程内缓存默认是关的
    （`TREND_PKL_CACHE=0`，因为 xgboost Booster 不是线程安全的，threaded=True 下共享会崩），
    所以这里是每个请求都 `joblib.load` 一次——w_H26 约 187ms/38MB，d_H120 约 646ms/142MB。
    `predict()` 里还会再调一次 `simulate()`，所以同一请求会反序列化两遍（已知成本，未优化）。
    """
    from trend.path_predict import load_pkl_cached
    fp = sim_path(td.period, H)
    if not os.path.exists(fp):
        return None
    try:
        return load_pkl_cached(fp)
    except Exception:
        return None


# 主紫线中心向 flat 的收缩系数。实测（scripts/eval_purple_center.py，周线 H=26，标定段搜 λ
# 再在测试段验：λ=0.4 标定最优但**测试段反而更差** 36.62 vs λ=0 的 34.85）→ 样本外最优 λ=0。
# 因此默认 0：主中心 = 平线；形态与不确定性由波动带 + 情景路径表达。
# 环境变量 `PATH_CENTER_SHRINK` 可覆盖（0=全平，1=完全用骨架），仅用于研究对照。
CENTER_SHRINK = float(os.environ.get("PATH_CENTER_SHRINK", "0"))
# 个股超额校准中心是否启用（`PATH_EXC_CAL=0` 可关闭做对照）。
# 校准依据：骨架终点的截面 RankIC 0.2335、十档完全单调（−9.97% → +6.22%，周线 H=26）。
EXC_CAL_ON = os.environ.get("PATH_EXC_CAL", "1") not in ("0", "false", "False", "")

_BUILD_LOCK = threading.Lock()          # 请求内 lazy build 必须串行（固定 .tmp + 分钟级）


def _state_now(td, i, edges):
    """按 market_state 实验的 6 状态定义（动量 1/3 分位 × 波动 1/2 分位）判定 as_of 的状态。

    **必须用 as_of 当时的状态**，不能用最后一根 K 线的状态——后者对历史时点就是未来信息。
    """
    try:
        if not edges or i is None:
            return None
        f = td.market_feats(int(i))
        if not f:
            return None
        m = float(f.get("mkt_mom20", float("nan")))
        mkt = getattr(td.p2, "mkt_lg", None)
        if mkt is None or not np.isfinite(m):
            return None
        r = np.diff(mkt[max(0, int(i) - 60):int(i) + 1])
        v = float(np.nanstd(r)) if len(r) > 10 else float("nan")
        if not np.isfinite(v):
            return None
        mo = edges.get("mom") or []
        vo = edges.get("vol") or []
        if len(mo) < 2 or not vo:
            return None
        mb = 0 if m <= mo[0] else (2 if m > mo[1] else 1)
        vb = 0 if v <= vo[0] else 1
        return mb * 2 + vb
    except Exception:
        return None


def _center_path(p0, H, ml, shrink, exc_pct=0.0):
    """主紫线中心 = **市场腿漂移** + **个股超额校准中心**。

    市场腿（`ml["add_pct"]`，%）：只在通过验收的档位非零，按 as_of 的市场状态取值。
    个股超额（`exc_pct`，%）：由**骨架终点**查 `skel_cal_map_*` 得到该档条件期望超额
    （V3.27：骨架终点的截面 RankIC 0.2335、十档完全单调，此前被错误地收缩到 0）。
    两段都按各自周期线性摊到 H 期，加起来就是一条有真实斜率的中心线。
    """
    add = (float((ml or {}).get("add_pct") or 0.0) + float(exc_pct or 0.0)) / 100.0
    out = []
    for k in range(int(H) + 1):
        frac = k / max(1, int(H))
        out.append(dict(step=int(k), price=round(float(p0) * float(np.exp(add * frac)), 4)))
    return out


def _main_path(p0, H, ml, shrink, exc_pct, rets, mu, med):
    """主紫线 = 校准中心（水平）+ medoid 的残差形状（起伏），终点锚定在中心上。

    `rets`：(n_paths, H) 每条情景的逐期对数收益增量（含骨架 mu）
    `mu`  ：骨架逐期增量（对数）
    `med` ：代表性情景的下标
    形状项 `shape = cumsum(rets[med]) − cumsum(mu)` 是"这条情景比骨架多走了多少"；
    再减掉 `shape[-1]·(k+1)/H` 使它终点归零 → 终点仍严格等于校准中心，不带水平偏差。
    """
    H = int(H)
    add = (float((ml or {}).get("add_pct") or 0.0) + float(exc_pct or 0.0)) / 100.0
    center_log = np.array([add * (k + 1) / max(1, H) for k in range(H)])
    shape = np.cumsum(np.asarray(rets[med], dtype=float)[:H]) - np.cumsum(
        np.asarray(mu, dtype=float)[:H])
    shape = shape - shape[-1] * (np.arange(1, H + 1) / max(1, H))
    out = [dict(step=0, price=round(float(p0), 4))]
    for k in range(H):
        out.append(dict(step=int(k + 1),
                        price=round(float(p0) * float(np.exp(center_log[k] + shape[k])), 4)))
    return out


def _center_mode(ml, shrink, exc_pct=0.0):
    on = bool((ml or {}).get("enabled"))
    has_exc = abs(float(exc_pct or 0.0)) > 1e-9
    parts = []
    if on:
        parts.append("市场腿（状态模型已通过验收，按状态取条件中位）")
    else:
        parts.append("市场腿 0（该档位未通过验收）")
    if has_exc:
        parts.append(f"个股超额校准中心 {exc_pct:+.2f}%")
    else:
        parts.append("个股超额 0")
    return " + ".join(parts)


def market_leg_state(td, H, i=None):
    """市场腿能不能加回来：只有 `path_market` 的独立样本外**验收通过**才允许。

    模型学的是超额（个股 − 全市场），紫线因此等价于"假设大盘不涨不跌"。
    正确做法是 `个股绝对收益 = 市场腿 + 超额腿`，但市场腿必须先过独立样本外检验。
    现状（2026-12 验收产物）：d_H60 / m_H12 / w_H26 全部 `enabled=false`
    （`rejected` 或 `insufficient`）→ 一律按 0 处理，并且把原因写进接口，
    让人看得见"这条线缺了哪一半"，而不是以为它预测的是绝对涨跌。
    """
    out = dict(enabled=False, add_pct=0.0, ref="", reason="")
    # 先看**新**的市场状态实验（market_state：状态分类 + 状态条件下收益分布）。
    # 只有 `passed=True`（每一折 MAE 都优于零漂移且块 bootstrap CI 下界 < 0）才给非零漂移。
    # 2026-12 实测：4 个配置里只有周线 H=52 通过（−5.27/−1.02pp），其余 13/26/20 全部更差。
    try:
        fp2 = os.path.join(OUT, "market_state",
                           f"market_state_{td.period}_H{int(H)}.json")
        if os.path.exists(fp2):
            d2 = json.load(open(fp2, encoding="utf-8"))
            if d2.get("passed"):
                cond = {int(k): float(v) for k, v in (d2.get("cond_by_state") or {}).items()}
                edges = d2.get("edges") or {}
                g_now = _state_now(td, i, edges)
                add = cond.get(g_now, 0.0) if g_now is not None else 0.0
                out.update(enabled=True, add_pct=round(add, 2),
                           state=int(g_now) if g_now is not None else None,
                           ref=os.path.basename(fp2),
                           reason=("市场状态模型通过验收：当前状态 %s → 市场腿 %+.2f%%（H=%d）"
                                   % (g_now, add, int(H))))
                return out
            out["reason"] = ("市场状态模型未通过验收（%s），市场腿按 0"
                             % os.path.basename(fp2))
    except Exception:
        pass
    try:
        fp = os.path.join(OUT, f"path_market_{td.period}_H{int(H)}.json")
        if not os.path.exists(fp):
            out["reason"] = "没有该档位的市场模型验收产物 → 市场腿按 0（紫线为超额路径）"
            return out
        with open(fp, encoding="utf-8") as fh:
            d = json.load(fh)
        v = d.get("verdict") or {}
        out["ref"] = os.path.basename(fp)
        if v.get("enabled"):
            # 真通过验收时才会有这一步：这里没有实现具体的市场预测函数，
            # 因为到现在为止没有任何档位通过；宁可显式说明，也不要伪造一条市场线。
            out["reason"] = ("市场模型在验收里标记为通过，但本版本还没有把它的输出接进重建；"
                             "紫线仍按超额口径")
        else:
            out["reason"] = ("市场模型未通过独立样本外验收（%s：%s）→ 紫线是超额路径，"
                             "等价于假设大盘不涨不跌"
                             % (v.get("status") or "未判定",
                                "；".join(v.get("reasons") or [])[:120]))
    except Exception as e:
        out["reason"] = f"读取市场模型验收产物失败（{e!r}）→ 市场腿按 0"
    return out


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
        # 加锁：build 要跑 2~6 分钟、`atomic_dump` 写的是固定 `${fp}.tmp`，
        # 两个并发请求（或请求 + rebuild_trend_cache 子进程）交叉写同一个 tmp 会互相截断，
        # 之后 _load_cache 的 except 把它当"没缓存"再重建 → "随机重建/偶发 500"。
        with _BUILD_LOCK:
            b = _load_cache(td, H)          # 也许别人刚建好
            ok, why = cache_ok(b, td, H)
            if not ok:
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
    from trend.path_predict import features_row, snap_index
    i = snap_index(d, j, as_of_index)          # 吸附到 ≤ as_of 的最后一根有效 K 线
    if i is None:
        return None
    p0 = float(np.exp(d.Lg[i, j]))
    Hh = int(b["H"])

    reg, model_used = _models_for(b, i)
    if reg is None:
        return None
    # 特征行只算一次：骨架增量与"当前波动档"都用它（原来各算一遍）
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
    # --- 去偏：**只用已成熟的那一批**现算 ---
    # 这一步必须在成熟度筛选之后。v3.3 及以前是把"全部 OOF 残差的均值"落盘、
    # 在抽样前统一减掉 —— 历史 as_of 的模拟因此用上了它之后那些折的偏差（未来信息）。
    # 残差中心化本身是必要的（模型样本外系统性偏低，不去偏会让 medoid 带上
    # +2.6%~+3.2% 的假漂移），但偏差的估计必须只用当时能看到的数据。
    eps_bias = np.nanmean(eps, axis=0)
    eps_bias = np.where(np.isfinite(eps_bias), eps_bias, 0.0)
    eps = eps - eps_bias.astype(eps.dtype)

    # 当前波动（只用 as_of 之前）
    sig_now = float(xrow[FEATURE_ORDER.index("vol_state")])
    if not np.isfinite(sig_now) or sig_now <= 0:
        sig_now = float(np.nanmedian(volpool))
    # 块长必须 < H（旧缓存里可能是 >= H 的值，那样抽样起点恒为 0、等于没有块抽样）。
    # 按折取（V3.50）：只由该折自己的残差决定，与数据末端无关。
    Lb_raw = _block_for(b, i)
    Lb = max(1, min(int(Lb_raw or b.get("block") or 1), int(Hh) - 1 if int(Hh) > 1 else 1))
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

    # 随机种子只由"这次预测的身份"决定：股票 + 时点 + 周期 + 档位 + 算法版本。
    # **绝不能掺进缓存签名**（原来掺了 `b['sig']`）：签名里含行情指纹，数据一更新签名就变，
    # 同一个历史时点的 500 条抽样就整批换掉 —— 于是"截掉未来行情、重建缓存"后，
    # 残差池明明一模一样（实测 3,955 行、偏差 4.221% 全同），紫线却完全变了。
    # 那是纯粹的不可复现，不是新信息（新数据的残差在 as_of 处根本没成熟、进不了池）。
    seed = int(hashlib.md5(f"{code}|{d.dates[i]}|{td.period}|{Hh}|{SIM_VERSION}|{Lb}|sim"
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
    _ml = market_leg_state(td, H, i)          # 市场腿（含状态查表），center 与 payload 共用
    # 个股超额校准中心：骨架终点 → skel_cal_map 查表（单股可算，不需要截面排名）
    _exc_pct = 0.0
    try:
        from trend.score_cal import load_skeleton, lookup_excess
        _obj = load_skeleton(td.period, H, td=td)
        if _obj and skel is not None and len(skel) > 0:
            # 校准超额**默认全量使用**（EXC_CAL_ON）：它是"骨架终点 → 该档实现超额中位数"的映射，
            # 已在标定段验证（RankIC 0.2335、十档单调），且实测逐期 MAE 优于平线。
            # CENTER_SHRINK 只用于"是否直接用原始骨架当中心"这一研究对照，不再缩放校准值。
            if EXC_CAL_ON:
                # **必须换算成对数超额**：`skel` 到这里是价格量纲，直接传价格会让每只股票
                # 都大于最高分位边界、统一落到第 9 档（踩过：三只股票都拿到 +6.22%）。
                _sk_end = float(np.log(float(skel[-1]) / float(p0)))
                _exc_pct = float(lookup_excess(_obj, _sk_end))
            else:
                _exc_pct = 0.0
    except Exception:
        _exc_pct = 0.0
    return dict(
        H=Hh, block=Lb, p0=round(p0, 2), n_paths=n_paths, pool_used=int(nsel),
        pool_cond=bool(nsel < n), pool_matured=int(n_matured), pool_total=int(len(pool_didx)),
    # 诊断：这一次用的偏差是不是"只用当时已成熟残差"算出来的，以及它有多大。
    # `bias_scope="per_asof"` 是 V3.7 的修法；旧缓存里会是 None/全局值 → 提示重建。
    bias_scope="per_asof",
    bias_sum_pct=round(float(np.sum(eps_bias)) * 100, 3),
    bias_first_pct=round(float(eps_bias[0]) * 100, 3),
    bias_global_sum_pct=(round(float(np.sum(b.get("eps_bias_global") or [0.0])) * 100, 3)
                         if b.get("eps_bias_global") else None),
    # 溯源：复盘某一天的紫线时，光有 path_cache 的 sig 不够（那是概率/分类那套模型），
    # 必须能确定**画这条线的** path_sim 缓存、特征版本、残差池范围、折长与种子。
    sig=str(b.get("sig") or ""), sim_version=str(b.get("version") or ""),
    seed=int(b.get("seed") or 0), block_len=int(Lb),
    block_by_fold=dict(b.get("block_by_fold") or {}),
    pool_span=list(b.get("pool_span") or []),
    feat_version=str(FEATURE_VERSION),
    data_cutoff=str(d.dates[-1]),
    return_basis="excess_over_market",
    market_leg=market_leg_state(td, H, i),
    return_basis_note=("标签是 ln(C_{t+k}/C_t) − 同期全市场累计收益，所以紫线是**超额路径**："
                       "等价于假设大盘不涨不跌。市场腿模型未通过独立样本外验收，暂不加回"
                       "（见 market_leg 字段里的验收状态）。"),
        as_of=str(d.dates[i]), as_of_index=int(i),
        model_used=model_used, causal=True,
        trend=[round(float(v) * 100, 3) for v in mu],
        medoid=to_path(paths[med], p0),
        trend_path=to_path(skel, p0),
        # **主紫线中心**（V3.25）。三种候选的实测（scripts/eval_purple_center.py，周线 H=26）：
        #   medoid 逐期 MAE 8.64pt（含随机残差＝纯噪声）
        #   骨架   8.18pt
        #   校准后 8.04pt
        #   零漂移 7.99pt  ← 最好
        # 也就是：在当前"市场腿=0"的架构下，个股绝对价格路径的**最优中心就是平的**。
        # 模型确实有截面排序能力（V3.23：条件超额校准 21 折全过、多空价差扣成本仍正），
        # 但那是**相对**信息，摊到单只股票的绝对价格上不足以战胜大盘自身的波动。
        # 所以主中心按 CENTER_SHRINK 收缩到 flat；等市场腿通过验收后再放开。
        center=_center_path(p0, H, _ml, CENTER_SHRINK, _exc_pct),
        # 主紫线（页面上画的那条）= **校准中心 + 一条真实残差形状**。
        # 纯中心是"匀速直线"（数学上就是期望，没有任何起伏），看起来不像真实走势；
        # 而 500 条情景里的 medoid 又带着随机残差、连水平都不准。
        # 这里把两者拆开用：**水平**取校准中心（已验证 RankIC 0.23、十档单调），
        # **形状**取 medoid 的残差增量，并把它在终点处归零（保证终点仍等于校准中心）。
        main=_main_path(p0, Hh, _ml, CENTER_SHRINK, _exc_pct, rets, mu, med),
        center_mode=_center_mode(_ml, CENTER_SHRINK, _exc_pct),
        scenarios=[to_path(paths[k], p0) for k in alt],
        metrics=dict(medoid_end_ret=round(float(np.expm1(term[med])) * 100, 2),
                     medoid_vol=round(float(rv[med]) * 100, 2),
                     medoid_mdd=round(float(mdd[med]) * 100, 2),
                     pool_median_end=round(float(np.expm1(np.median(term))) * 100, 2),
                     pool_vol_median=round(float(np.median(rv)) * 100, 2)),
        note=("代表性走势情景（medoid）：不是点预测、不是数学期望、也不是概率最高的那条；"
              "趋势骨架来自当时可用的模型，起伏来自 as_of 之前已成熟的样本外残差"),
        # medoid 只有一个"代表"，用户还需要知道**这批模拟路径的整体分布**怎么长。
        # 注意这是"情景分布"，不是经过频率校准的概率区间（校准证据见 path_band / calibrate）。
        dist=dict(n_paths=int(len(paths)),
                  end_p10=round(float(np.expm1(np.percentile(term, 10))) * 100, 2),
                  end_p25=round(float(np.expm1(np.percentile(term, 25))) * 100, 2),
                  end_p50=round(float(np.expm1(np.percentile(term, 50))) * 100, 2),
                  end_p75=round(float(np.expm1(np.percentile(term, 75))) * 100, 2),
                  end_p90=round(float(np.expm1(np.percentile(term, 90))) * 100, 2),
                  up_share=round(float(np.mean(term > 0)) * 100, 1),
                  label="500 条模拟路径的终点分布（情景分布，非校准概率）"),
        block_evidence=b.get("block_evidence"))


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





