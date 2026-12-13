# -*- coding: utf-8 -*-
"""相似形态引擎 v2：支持 日/周/月 三种周期，模板区间由外部指定（可任意历史段）。"""
import os
import json
import warnings
import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")

UNIT = {"d": "天", "w": "周", "m": "月"}
CHANNELS = ("vol", "amp", "kdj", "macd")
DEFAULT_W = {"price": 0.45, "vol": 0.18, "amp": 0.09, "kdj": 0.09, "macd": 0.09, "mkt": 0.10}
# 价格形态的入池门槛（scripts/gate_lab.py 实测最优：0.70）
GATE = 0.70
# 统计样本数：只取最像的这么多个片段。实测 top30 比 top300 好一截（相关 0.32→0.50、
# 方向命中 60.8%→65.8%、MAE 20.7→19.5pt），因为候选池尾部在稀释信号。
# 见 scripts/conc_lab.py。取太少（top5/10）会不稳定，30 是折中。
TOP_N = 30
# mkt 通道用哪几个大盘状态维度（0 mom / 1 disp / 2 up / 3 amt / 4 above），disp 实测有害已去掉
MKT_DIMS = [0, 2, 3, 4]
# 自适应扩样：先取 top30；如果去掉「同一波行情」之后独立情形不足 MIN_EFF 个，
# 就逐级扩大样本数（60 → 120 → 240）。门槛不动，所以不会引入"不像"的片段。
# 代价实测（scripts/expand_lab.py）：effN 中位 1 → 9，但 MAE 19.54→20.00pt、命中 68.0%→66.0%。
# 拿准确度换统计基础，是可开关的取舍。
# 候选窗口的回溯上限（多少期历史参与比对）。
# 数据补全到 1991 年后，日线有 8500 个窗口，全用会让单次预测从 0.3s 涨到 4.8s。
# scripts/depth_lab.py 实测：候选池从 3 年扩到 20 年，MAE 只从 19.71 降到 19.54pt（噪声内），
# 所以没必要全量回溯。日线取 1500 期（约 6 年）、周线 900 期（约 17 年）、月线全历史。
KEEP_MAX = {"d": 1500, "w": 900, "m": 360}
EXPAND_CAPS = (30, 60, 120, 240)
MIN_EFF = 8
NO_MKT = False
# 统计档位：固定，不随模板长度变。短档位显著更准。
HZ_STD = {"d": (5, 20, 60, 120), "w": (4, 13, 26, 52), "m": (1, 3, 6, 12, 24)}
# 主结论用的档位：取「排序相关最高」的那一档（validate.py 三周期实测）
# 日线 60 天 0.642 / 月线 3 月 0.617 / 周线 26 周 0.597，都指向"约一个季度以上"
MAIN_H = {"d": 60, "w": 26, "m": 12}
# 主结论档位（页面「看未来 N 期」的默认值）。日线 60 / 周线 26 来自 scripts/tmpl_lab.py 的排序相关实测；
# 月线原来写 3（三个月），但**紫线/区间并不需要"未来数据"**，3 期短到没法看——改成 12（一年）。
# 默认模板长度：scripts/tmpl_lab.py 实测「排序相关最高」的那一档
#   日线 120 天 0.600 / 周线 52 周 0.582 / 月线 24 月 0.567
# 页面上默认就自动取最近这么长一段做比对，不用手动拖
TMPL_LEN = {"d": 120, "w": 52, "m": 24}
# 各档位实测平均绝对误差（scripts/validate_oos.py，**严格口径** as_of=i1）。
# 2026-12-09 重测（V3.7：修完前复权因子 + ffill/<1元/月线聚合/mkt 量纲/事件去重之后再跑一遍，
# 周线 150 / 日线 100 / 月线 100 个模板）。
# 用来判断「预测幅度有没有超过噪音水平」。注意严格口径下这些 MAE 已经接近甚至超过
# 「永远猜 0」的基线（周线 26 周 26.8 vs 24.8），所以幅度大小本身不代表方向可信。
MAE_REF = {"d": {5: 5.6, 20: 11.1, 60: 17.2, 120: 27.8},
           "w": {4: 10.4, 13: 17.4, 26: 26.8, 52: 34.3},
           # 月线只有 1 期这一档测得出稳定样本；3/6/12 沿用旧值，仅作噪音参照
           "m": {1: 9.9, 3: 19.1, 6: 28.6, 12: 52.0}}


def price_gate(thr):
    """价格相关的「入池」门槛。

    另外五个通道要参与加权，价格只要求大致同形即可入池，
    最终谁被保留由六维加权后的综合分排序（取前 TOP_N 段）决定。
    """
    return max(0.35, min(GATE, float(thr) - 0.15))

# 分位区间校准系数：由 scripts/calibrate.py 标定。
# 现状：data/calib.json 里全部是 1.0（不校准）——样本外检验显示同一档位的覆盖率在不同样本集
# 之间差 8~9 个百分点，网格搜索出的系数随之摆动、应用后反而更差。机制保留，将来数据量上来再启用。
# 结构 {"w": {"13": {"agree": ..., "split": ..., "all": 1.0}, ...}}
try:
    with open(os.path.join(DATA, "calib.json"), encoding="utf-8") as _f:
        CALIB = json.load(_f)
except Exception:
    CALIB = {}
PRESETS = {
    "price": {"price": 1.0, "vol": 0, "amp": 0, "kdj": 0, "macd": 0, "mkt": 0},
    "balance": DEFAULT_W,
    # heavy：通道消融后重新配比（scripts/ablation_lab.py）。原来 price 占 0.60、mkt 只占 0.11，
    # 但"当时大盘环境的相似度"是唯一真正重要的通道（去掉它 MAE 20.07→22.35、相关 0.513→0.278）。
    # macd 去掉（消融显示负贡献）。
    # mkt 权重最终取 0.30 而不是 0.45：mkt 越高，选出的片段越扎堆在同一段大盘环境里
    # （effN 中位 8→6、不同年份 5→4，还会出现 effN<=2 的极端情况），
    # 0.30 的 MAE 反而略好（19.76 vs 19.84），多样性也够。见 scripts/diversify_lab.py。
    "heavy": {"price": 0.45, "vol": 0.12, "amp": 0.04, "kdj": 0.04, "mkt": 0.30},
    "volume": {"price": 0.35, "vol": 0.35, "amp": 0.10, "kdj": 0.06, "macd": 0.05, "mkt": 0.09},
}


def iso_from_week(s):
    """'2026W49' → '2026-12-04'（该 ISO 周的周五）。不是周标签就原样返回。"""
    import re
    import datetime
    m = re.match(r"^(\d{4})W(\d{1,2})$", str(s))
    if not m:
        return str(s)
    try:
        return datetime.date.fromisocalendar(int(m.group(1)), int(m.group(2)), 5).isoformat()
    except Exception:
        return str(s)


class DataSet:
    def __init__(self, period):
        z = np.load(os.path.join(DATA, f"cache_{period}.npz"), allow_pickle=False)
        self.period = period
        self.Lg = z["Lg"]
        self.dates = [str(x) for x in z["dates"]]
        if period in ("w", "m"):
            # 页面上一律显示普通日期，不用 2026W49 这种周标签。
            # 优先用"该周期最后一个真实交易日"（新缓存里的 date_last）：固定取 ISO 周五的话，
            # 当周还没走完时页面会显示一个**未来日期**；月线用月初的话，当月公告会整个漏掉。
            if "date_last" in getattr(z, "files", []):
                self.dates = [str(x) for x in z["date_last"]]
            elif period == "w":
                self.dates = [iso_from_week(x) for x in self.dates]
        self.codes = [str(x) for x in z["codes"]]
        self.names = [str(x) for x in z["names"]]
        self.T, self.N = self.Lg.shape
        self.idx = {c: i for i, c in enumerate(self.codes)}
        # 不用 mmap：Windows 下 mmap 的句柄即使 close() 也不放文件锁，
        # 会导致「更新数据」时无法覆盖 ohlc_*.npy。三个周期合计约 320MB，直接读进内存。
        self.ohlc = np.load(os.path.join(DATA, f"ohlc_{period}.npy"))
        fp = os.path.join(DATA, f"feat_{period}.npy")
        self.feat = np.load(fp) if os.path.exists(fp) else None   # (N,T,4) float16
        mp = os.path.join(DATA, f"market_{period}.npy")
        self.mkt = np.load(mp).astype(np.float64) if os.path.exists(mp) else None
        if self.mkt is not None:
            with np.errstate(invalid="ignore"):
                self.mkt_mean = np.nanmean(self.mkt, axis=0)
                self.mkt_std = np.nanstd(self.mkt, axis=0) + 1e-9
        x = np.nan_to_num(self.Lg, nan=0.0).astype(np.float64)
        m = np.isfinite(self.Lg).astype(np.float64)
        z0 = np.zeros((1, self.N))
        self.C1 = np.vstack([z0, np.cumsum(x, axis=0)])
        self.C2 = np.vstack([z0, np.cumsum(x * x, axis=0)])
        self.CM = np.vstack([z0, np.cumsum(m, axis=0)])
        self.x = x.astype(np.float32)
        self._sd = {}

    def base_at(self, W):
        """全市场第 t 期之后 W 期收益的横截面**中位数**（对数）。

        用中位而不是均值：A 股横截面收益右偏严重，均值会被少数暴涨股拉高。
        实测（scripts/market_lab.py）中位口径的预测 MAE 19.66pt、相关 0.582，
        均值口径是 19.73pt / 0.576；成交额加权更差（19.90pt / 0.557），
        说明「等权」比「市值加权」更能代表多数股票。
        """
        W = int(W)
        if not hasattr(self, "_bc"):
            self._bc = {}
        if W in self._bc:
            return self._bc[W]
        a = np.full_like(self.Lg, np.nan)
        a[:-W] = self.Lg[W:] - self.Lg[:-W]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            b = np.nanmedian(a, axis=1).astype(np.float64)
        self._bc[W] = b
        return b

    def bars(self, j, i0, i1):
        a = np.asarray(self.ohlc[j, i0:i1, :])
        out = []
        for o, h, l, c in a:
            if not np.isfinite(c) or c <= 0 or not np.isfinite(o) or o <= 0:
                out.append(None)
            else:
                out.append([round(float(o), 2), round(float(h), 2),
                            round(float(l), 2), round(float(c), 2)])
        return out

    def mkt_norm(self, i_cut=None):
        """市场状态的标准化参数（均值/标准差），只用 i_cut 及之前的数据估计。

        V2.0 修的一个泄漏点：原来直接用全样本的 mean/std，等于把「未来的分布」
        拿回来标准化历史时点，严格回测时属于未来信息。线上（预测最新一根）时
        i_cut 就是最后一期，与全样本口径等价，所以线上结果不变。
        """
        if self.mkt is None:
            return None
        if i_cut is None or i_cut >= self.T - 1:
            return self.mkt_mean, self.mkt_std
        c = getattr(self, "_mn", None)
        if c is None:
            c = self._mn = {}
        key = int(i_cut)
        if key in c:
            return c[key]
        sub = self.mkt[:key + 1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            with np.errstate(invalid="ignore"):
                mu = np.nanmean(sub, axis=0)
                sd = np.nanstd(sub, axis=0) + 1e-9
        # 早期还没攒够历史（全 NaN 列）时给中性参数，让 sim 自然变 NaN、通道直接跳过
        mu = np.where(np.isfinite(mu), mu, 0.0)
        sd = np.where(np.isfinite(sd) & (sd > 1e-12), sd, 1.0)
        c[key] = (mu, sd)
        return c[key]

    def mkt_sim(self, i_now, idx_arr, i_cut=None):
        """候选片段结束时点的市场环境 vs 当前市场环境的相似度（0~1）。

        只用 mom/up/amt/above 四维，丢掉 disp（当期横截面收益标准差）。
        scripts/mkt_lab.py 逐维消融 + 换种子复验：disp 在两个种子上都是拖累
        （去掉它 MAE 19.76→19.54 / 20.57→20.34）。其他维度的组合在两个种子上
        最优不一致，属于拟合噪声，所以只做这一个最小改动。

        i_cut：标准化参数的时间边界（缺省用 i_now，即「当时能看到的历史」）。
        """
        if self.mkt is None:
            return np.full(len(idx_arr), np.nan, dtype=np.float32)
        D = MKT_DIMS
        mu, sg = self.mkt_norm(i_cut if i_cut is not None else i_now)
        a = (self.mkt[i_now][D] - mu[D]) / sg[D]
        B = (self.mkt[np.asarray(idx_arr)][:, D] - mu[D]) / sg[D]
        d2 = np.nansum((B - a) ** 2, axis=1)
        sim = np.exp(-np.sqrt(d2) / 2.0)
        bad = ~np.isfinite(B).all(axis=1) | ~np.isfinite(a).all()
        sim = np.asarray(sim, dtype=np.float32)
        sim[bad] = np.nan
        return sim

    def mkt_index(self):
        """等权全市场对数指数（与 base_at 同口径：全市场平均对数收益累加）。

        用来在图上画「大盘基准路径」——即"只按市场那一段走，价格会到哪"。
        """
        if hasattr(self, "_mi"):
            return self._mi
        r = np.full_like(self.Lg, np.nan)
        r[1:] = self.Lg[1:] - self.Lg[:-1]
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            mr = np.nanmean(r, axis=1)
        mr = np.nan_to_num(mr, nan=0.0)
        self._mi = np.cumsum(mr.astype(np.float64))
        return self._mi

    def sd(self, L):
        if L in self._sd:
            return self._sd[L]
        te = np.arange(L - 1, self.T)
        lo = te - L + 1
        S1 = self.C1[te + 1] - self.C1[lo]
        S2 = self.C2[te + 1] - self.C2[lo]
        SM = self.CM[te + 1] - self.CM[lo]
        with np.errstate(invalid="ignore", divide="ignore"):
            mu = S1 / SM
            var = np.maximum(S2 / SM - mu * mu, 0)
            sd = np.sqrt(var)
        valid = (SM >= L - 0.5) & (sd > 1e-5)
        self._sd[L] = (np.where(valid, sd, 1.0).astype(np.float32), valid)
        return self._sd[L]

    # ---------- 辅助通道 ----------
    def tmpl_z(self, j0, i0, i1, ci_):
        v = np.asarray(self.feat[j0, i0:i1 + 1, ci_], dtype=np.float32)
        if not np.isfinite(v).all():
            return None
        s = float(v.std())
        if s <= 1e-9:
            return None
        return ((v - v.mean()) / s).astype(np.float32)

    def ch_corr(self, ci_, ci, si, L, zt):
        out = np.full(len(ci), np.nan, dtype=np.float32)
        feat = self.feat
        Bq = 4000
        ar = np.arange(L)
        for s0 in range(0, len(ci), Bq):
            s1 = min(s0 + Bq, len(ci))
            j = np.asarray(ci[s0:s1])
            e = np.asarray(si[s0:s1])
            pos = e[:, None] - L + 1 + ar[None, :]
            win = np.asarray(feat[j[:, None], pos, ci_], dtype=np.float32)
            # 停牌/缺失会让某些窗口整行 nan，nanmean 会刷 RuntimeWarning，这里静音
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                mu = np.nanmean(win, axis=1, keepdims=True)
                sdv = np.nanstd(win, axis=1, keepdims=True)
            good = np.isfinite(sdv[:, 0]) & (sdv[:, 0] > 1e-9)
            if not good.any():
                continue
            zz = (win[good] - mu[good]) / sdv[good]
            zz = np.nan_to_num(zz)
            sub = out[s0:s1]
            sub[good] = (zz @ zt) / L
            out[s0:s1] = sub
        return out


class Engine:
    def __init__(self, period="w"):
        self.sets = {}
        self.cur = self.get(period)

    def get(self, period):
        if period not in self.sets:
            self.sets[period] = DataSet(period)
        self.cur = self.sets[period]
        return self.cur

    # ---------- 主分析 ----------
    def analog(self, period, code, i0, i1, thr=0.85, w=None, top_draw=200, multi=True,
               as_of=None, raw=0):
        """相似片段 + 后续收益统计。

        as_of：预测时点（时间边界的最终期）。None = 数据最后一期（线上实时预测）。
        给了 as_of 后，**所有候选片段的未来收益必须完整发生在 as_of 之前**
        （候选结束点 si + 最大档位 <= as_of），市场状态标准化也只用 as_of 之前的数据。
        这是 V2.0 修的 P0 泄漏：原来 keep 只按数据集总长截断，历史回测时会用到
        预测时点之后的走势（scripts/validate_oos.py 量化了它带来的虚高）。
        """
        w = w or DEFAULT_W
        d = self.get(period)
        if code not in d.idx:
            raise ValueError("该周期下没有这只股票的数据")
        j0 = d.idx[code]
        i0, i1 = int(i0), int(i1)
        if i0 < 0 or i1 >= d.T:
            raise ValueError("所选区间超出数据范围")
        if i1 <= i0:
            raise ValueError("模板区间不合法")
        L = i1 - i0 + 1
        if L < 3:
            raise ValueError("模板太短")
        # 时间边界：候选片段只能看到 as_of 及之前
        t_cut = d.T - 1 if as_of is None else min(int(as_of), d.T - 1)
        if t_cut < i1:
            t_cut = i1
        n_avail = t_cut + 1
        # 统计用的预测周期：固定档位，不跟着模板长度变（HZ_STD）。
        # 主结论档位取排序相关最高的那个（MAIN_H：日线 60 天 / 周线 26 周 / 月线 3 月）。
        avail = n_avail - L - 60
        ws = [h for h in HZ_STD[period] if h <= max(1, avail)]
        if not ws:
            ws = [max(1, min(HZ_STD[period][0], max(1, avail)))]
        # 主档位（页面「看未来 N 期」的默认值）**不该被"统计可用量"挤掉**：
        # `avail = n_avail − L − 60` 是给"三折评估/主结论统计"留未来样本用的约束，
        # 而紫线/波动带只需要**历史**。以前 main_w 落在 [1,2] 的股票（华利集团月线：
        # 有效 69 根、选了 68 根区间 → avail<0）会被挤成 1 期，紫线只剩 1 个月。
        # 现在：能凑出"主档位 + 20 根历史"就用主档位，否则退到它自己用得上的最大档位。
        _valid = int(np.isfinite(d.Lg[:i1 + 1, j0]).sum())
        _mw = MAIN_H[period]
        if _valid < _mw + 20:
            _mw = max(1, min(HZ_STD[period][0], _valid // 2))
        main_w = _mw if _mw in HZ_STD[period] else ws[-1]
        # 推演图长度 = 模板长度（1 倍），受可用历史限制
        dz = max(10, int(min(L, n_avail - L - 50)))
        t = d.Lg[i0:i1 + 1, j0].astype(np.float64)
        if not np.isfinite(t).all():
            raise ValueError("所选区间含停牌或数据缺失，换一段试试")
        sdv = t.std()
        if sdv <= 0:
            raise ValueError("所选区间价格没有波动")
        z = ((t - t.mean()) / sdv).astype(np.float32)

        sd, valid = d.sd(L)
        n_all = sd.shape[0]
        maxw = int(max(ws))
        # 候选窗口的结束点 si = b + L - 1，要求 si + maxw <= t_cut（后续收益完整落在 as_of 之前）；
        # b 从 0 开始，所以可用窗口数 = t_cut - maxw - L + 2。
        n_avail_win = t_cut - maxw - L + 2
        keep = min(n_avail_win, KEEP_MAX.get(period, n_all))
        if keep <= 5:
            raise ValueError("历史数据不足以观察后续走势")
        # KEEP_MAX 是"最多回溯多少期历史"，所以截断必须从**最近**往回切。
        # 旧实现用 Win[:keep]（从最早开始取），日线 1500 期一截，
        # 2025-09 之后的行情就再也进不了候选池——候选池永远缺最近一年。
        s0 = max(0, n_avail_win - keep)
        Win = sliding_window_view(d.x, L, axis=0)

        # ---------- 第一阶段：价格形态相关 ----------
        LOW = price_gate(thr)
        ci, si, cp = [], [], []
        B = 96
        for b0 in range(0, d.N, B):
            b1 = min(b0 + B, d.N)
            # einsum 直接在 stride 视图上求和，省掉 transpose+contiguous 的大块拷贝
            # （实测这一段原来占总耗时的 50%，换成 einsum 后快 9 倍）
            Wb = Win[s0:s0 + keep, b0:b1, :]
            dots = np.einsum("kbl,l->bk", Wb, z)
            with np.errstate(invalid="ignore", divide="ignore"):
                c = dots / (L * sd[s0:s0 + keep, b0:b1].T)
            c[~valid[s0:s0 + keep, b0:b1].T] = -2.0
            a, b = np.where(c >= LOW)
            if len(a):
                ci.append(a + b0)
                si.append(s0 + b + L - 1)
                cp.append(c[a, b])
        if not ci:
            return self._empty(d, code, j0, i0, i1, thr, dz, L, ws, main_w)
        ci = np.concatenate(ci)
        si = np.concatenate(si)
        cp = np.concatenate(cp)
        m = ci != j0
        ci, si, cp = ci[m], si[m], cp[m]
        if len(ci) == 0:
            return self._empty(d, code, j0, i0, i1, thr, dz, L, ws, main_w)

        KMAX = 60000
        if len(ci) > KMAX:
            kk = np.argpartition(-cp, KMAX)[:KMAX]
            ci, si, cp = ci[kk], si[kk], cp[kk]

        # ---------- 第二阶段：量能 / 振幅 / KDJ / MACD ----------
        parts = {"price": cp}
        used_ch = ["price"]
        if d.feat is not None:
            for chi, ch in enumerate(CHANNELS):
                if w.get(ch, 0.0) <= 0:
                    continue
                zt = d.tmpl_z(j0, i0, i1, chi)
                if zt is None:
                    continue
                parts[ch] = d.ch_corr(chi, ci, si, L, zt)
                used_ch.append(ch)
        if (not NO_MKT) and d.mkt is not None and w.get("mkt", 0.0) > 0:
            ms = d.mkt_sim(i1, si, i_cut=t_cut)
            if np.isfinite(ms).any():
                parts["mkt"] = ms
                used_ch.append("mkt")

        num = np.zeros(len(ci), dtype=np.float64)
        den = np.zeros(len(ci), dtype=np.float64)
        for ch in used_ch:
            wc = float(w.get(ch, 0.0))
            if wc <= 0:
                continue
            arr = parts[ch]
            ok = np.isfinite(arr)
            num[ok] += wc * arr[ok].astype(np.float64)
            den[ok] += wc
        score = np.where(den > 0, num / np.maximum(den, 1e-12), -2.0)

        # 早先用过「先按综合分保留前 30% 再取 top N」，实测这个比例完全无效
        # （0%/10%/30%/50%/100% 结果一模一样，因为 top N 远小于保留数），已删除。见 quick_lab.py。

        gap = max(4, L // 2)
        order = np.argsort(-score)
        cand = []
        for k in order:
            c = int(ci[k])
            st = int(si[k]) - L + 1
            if c == j0 and not (st + L - 1 < i0 - gap or st > i1 + gap):
                continue
            cand.append(int(k))

        # 选样：先取 TOP_N 段；独立情形不够就逐级扩样（门槛不变，只多取已过门槛的片段）
        ov = int(L * 0.90)

        def _uniq(arr):
            spans = []
            for s_ in arr:
                st = int(s_) - L + 1
                if any(min(st + L, s0 + L) - max(st, s0) > ov for s0 in spans):
                    continue
                spans.append(st)
                if len(spans) >= MIN_EFF:      # 够了就不用再数下去（扩样到 240 段时省不少）
                    return len(spans)
            return len(spans)

        sel, cap_used = None, TOP_N
        for cap in EXPAND_CAPS:
            if not cand:
                break
            take = cand[:cap]
            sel, cap_used = take, cap
            if len(cand) <= cap or _uniq([si[k] for k in take]) >= MIN_EFF:
                break
        sel = np.array(sel if sel else cand[:TOP_N])
        ci, si = ci[sel], si[sel]
        score = score[sel]
        parts = {k: v[sel] for k, v in parts.items()}
        co = score
        if len(ci) == 0:
            return self._empty(d, code, j0, i0, i1, thr, dz, L, ws, main_w)

        fwd = np.full((len(ci), len(ws)), np.nan)
        for k, W in enumerate(ws):
            ok = si + W <= t_cut
            lp = d.Lg[si[ok] + W, ci[ok]].astype(np.float64) - \
                 d.Lg[si[ok], ci[ok]].astype(np.float64)
            fwd[ok, k] = np.expm1(lp)
        base = np.stack([np.expm1(d.base_at(W)[si]) for W in ws], axis=1)

        # 展示去重：同一波行情只留一段。候选与已选片段的时间区间重叠超过 90% 就跳过，
        # 不管是同一只股票还是同期别的股票（2020 年下半年那种全市场同涨同跌，
        # 不处理的话「最相似的 6 段」会全落在同一段时间里）。
        # 只影响页面列出的片段、案例图与 effN；统计样本仍是 TOP_N 段（实测统计层去重会略差）。
        # ci 到这里已经按综合分降序，直接贪心扫一遍即可。
        show, spans = [], []
        for k in range(len(ci)):
            st = int(si[k]) - L + 1
            if any(min(st + L, s0 + L) - max(st, s0) > int(L * 0.90) for s0 in spans):
                continue
            spans.append(st)
            show.append(k)
            if len(show) >= top_draw:
                break
        draw = np.array(show, dtype=int)
        # 有效独立样本数：去掉「同一波行情」之后还剩几个不同情形。
        # 这个数才是统计可信度的关键——30 个片段全落在同一段历史里时，等于只有 1 个样本。
        eff_n = len(show)

        paths, cases = [], []
        for k in draw:
            e, j = int(si[k]), int(ci[k])
            seg = d.Lg[e - L + 1:e + 1 + min(dz, d.T - 1 - e), j].astype(np.float64)
            if not np.isfinite(seg).all():
                continue
            rec = {"code": d.codes[j], "name": d.names[j],
                   "start": d.dates[e - L + 1], "end": d.dates[e],
                   "corr": round(float(co[k]), 4),
                   "ch": {c: (round(float(parts[c][k]), 3)
                              if int(k) < len(parts[c]) and np.isfinite(parts[c][k]) else None)
                          for c in parts},
                   "r": {str(W): (round(float(np.expm1(d.Lg[e + W, j] - d.Lg[e, j])) * 100, 1)
                                  if e + W < d.T else None) for W in ws},
                   "path": [round(float(v - seg[L - 1]), 4) for v in seg]}
            paths.append(rec)
            if len(cases) < 6:
                cases.append({**rec, "split": L,
                              "ohlc": d.bars(j, e - L + 1, min(e + 1 + dz, d.T)),
                              "dates": d.dates[e - L + 1:min(e + 1 + dz, d.T)]})

        segs = []
        for k in range(len(ci)):
            e, j = int(si[k]), int(ci[k])
            seg = d.Lg[e - L + 1:e + 1 + dz, j].astype(np.float64)
            if np.isfinite(seg).all() and len(seg) == L + dz:
                segs.append(seg - seg[L - 1])
        Q = {}
        if segs:
            A = np.array(segs)[:, L - 1:]
            for q in (10, 25, 50, 75, 90):
                Q[str(q)] = [round(float(v), 4) for v in np.percentile(A, q, axis=0)]
            # 期望路径：所有相似片段在该时点的平均对数价格（右偏分布下会高于中位数）
            Q["mean"] = [round(float(v), 4) for v in np.log(np.mean(np.exp(A), axis=0))]

        # ---- 多条「可能走法」：未经去重的原始相似片段各自的后续路径 ----
        # 这些不是 AI 生成的可能性，是历史上真实发生过的走势，每条都能追溯到
        # 哪只股票、哪一年。前端叠画成淡线，让「可能的几种走法」直接可见。
        fan = []
        for k in range(min(len(ci), 80)):
            e, j = int(si[k]), int(ci[k])
            if e + dz >= d.T:
                continue
            seg = d.Lg[e:e + dz + 1, j].astype(np.float64)
            if not np.isfinite(seg).all():
                continue
            fan.append([round(float(v - seg[0]), 4) for v in seg])
            if len(fan) >= 12:
                break

        # ---- 预测路径：相似片段的「平均价格走势」（不是中位）----
        # 中位数在收益分布上天然贴着 0（涨跌各半），画出来几乎是一条平线；
        # 平均价格则由右尾的大涨拉动，能体现"这类形态之后通常会怎么走"。
        # 数学上 = log(mean(exp(每条片段的个股累计偏差路径)))
        stock_paths = []
        for k in range(len(ci)):
            e, j = int(si[k]), int(ci[k])
            if e + dz >= d.T:
                continue
            seg = d.Lg[e:e + dz + 1, j].astype(np.float64)
            if not np.isfinite(seg).all():
                continue
            stock_paths.append(seg - seg[0])
        predpath = []
        if stock_paths:
            A = np.exp(np.array(stock_paths))
            predpath = [round(float(v), 4) for v in np.log(A.mean(axis=0))]

        stats = []
        for k, W in enumerate(ws):
            r = fwd[:, k]
            b = base[:, k]
            ok = np.isfinite(r) & np.isfinite(b)
            if ok.sum() == 0:
                continue
            rv = np.sort(r[ok])
            kk = max(1, int(len(rv) * 0.05))
            tmean = rv[kk:-kk].mean() if len(rv) > 2 * kk + 5 else rv.mean()
            # ---- 拆成「大盘基准 + 个股超额」两个可加的部分 ----
            # b：候选片段之后全市场中位收益（历史信息，当期可算）
            # e：该片段个股相对大盘的超额
            bb, rr = b[ok], r[ok]
            ee = rr - bb
            q = lambda a, p: round(float(np.percentile(a, p)) * 100, 1)
            bm, em = float(np.median(bb)), float(np.median(ee))
            stats.append({"W": int(W), "n": int(ok.sum()),
                          "median": round(float(np.median(rr)) * 100, 1),
                          "mean": round(float(rv.mean()) * 100, 1),
                          "tmean": round(float(tmean) * 100, 1),
                          "win": round(float(np.mean(rr > 0)) * 100),
                          "p10": q(rr, 10), "p25": q(rr, 25),
                          "p75": q(rr, 75), "p90": q(rr, 90),
                          "base": round(bm * 100, 1),
                          "ex": round(em * 100, 1),
                          # 大盘基准的分布（历史上这类形态之后，全市场可能的走向）
                          "bmed": round(bm * 100, 1), "bp10": q(bb, 10),
                          "bp25": q(bb, 25), "bp75": q(bb, 75), "bp90": q(bb, 90),
                          # 个股超额的分布
                          "emed": round(em * 100, 1), "ep10": q(ee, 10),
                          "ep25": q(ee, 25), "ep75": q(ee, 75), "ep90": q(ee, 90),
                          # 合成的预测与区间（两块相加）
                          "fmed": round((bm + em) * 100, 1),
                          "fp10": round((float(np.percentile(bb, 10))
                                         + float(np.percentile(ee, 10))) * 100, 1),
                          "fp25": round((float(np.percentile(bb, 25))
                                         + float(np.percentile(ee, 25))) * 100, 1),
                          "fp75": round((float(np.percentile(bb, 75))
                                         + float(np.percentile(ee, 75))) * 100, 1),
                          "fp90": round((float(np.percentile(bb, 90))
                                         + float(np.percentile(ee, 90))) * 100, 1)})

        # ---- 多尺度一致性：换 ½ 倍和 2 倍模板，看方向是否一致 ----
        scales = {}
        vals = []
        cons = "unknown"
        if multi:
            cur_med = None
            for s_ in stats:
                if s_["W"] == main_w:
                    cur_med = s_.get("fmed", s_["median"])
            if cur_med is None and stats:
                cur_med = stats[-1].get("fmed", stats[-1]["median"])
            # 两个尺度互相独立，并行跑（einsum 会释放 GIL，线程有效）
            def _one(f):
                L2 = int(round(L * f))
                if L2 < 8 or L2 > 400:
                    return None
                i0b = i1 - L2 + 1
                if i0b < 0:
                    return None
                try:
                    return (L2, self.quick_median(period, code, i0b, i1, thr, w,
                                                  as_of=t_cut))
                except Exception:
                    return None

            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=2) as _ex:
                for res in _ex.map(_one, (0.5, 2.0)):
                    if res and res[1] is not None:
                        scales[str(res[0])] = round(res[1], 1)
            vals = ([cur_med] if cur_med is not None else []) + list(scales.values())
            # 至少拿到 2 个尺度才有得比；三个尺度全同向是最强的证据
            if len(vals) >= 2:
                pos = sum(1 for v in vals if v > 0)
                neg = sum(1 for v in vals if v < 0)
                cons = "bull" if pos == len(vals) else ("bear" if neg == len(vals) else "split")

        # ---- 原始候选列表（未做展示去重）：给 prediction_v2 做收益分解用 ----
        # 只在 raw>0 时返回，避免给前端增加体积。按综合相似度降序。
        cands = []
        if raw:
            for k in range(min(len(ci), int(raw))):
                cands.append({"code": d.codes[int(ci[k])],
                              "ci": int(ci[k]), "si": int(si[k]),
                              "end": d.dates[int(si[k])],
                              "corr": round(float(co[k]), 4)})

        px = float(np.exp(d.Lg[i1, j0]))
        QP = {k: [round(px * float(np.exp(v)), 2) for v in arr] for k, arr in Q.items()}
        # ---- 信号强度：只描述「多尺度是否同向」，**不再声称方向命中率** ----
        # 旧口径（含泄漏）下「同向 85~89%、背离 40~44%」是假的：
        # 严格口径 + 修好 quick_median 的时间边界之后（scripts/cond_lab.py）：
        #   周线 seed1234 同向 55.0% / 背离 50.0%；seed777 49.5% / 46.1%；
        #   日线 seed777 46.5% / 57.1% —— 全是抛硬币。
        # 「幅度 > MAE」这个条件也不再增加信息（周线 26 周最优收缩系数 k≈0）。
        sig = {"level": "unknown", "amp": 0.0, "thr": 0.0}
        st_main = next((s_ for s_ in stats if s_["W"] == main_w), None)
        if st_main is not None:
            amp = abs(float(st_main.get("fmed", st_main["median"])))
            thr = float(MAE_REF.get(period, {}).get(int(main_w), 15.0)) * 1.2
            if cons in ("bull", "bear"):
                lvl = "strong"      # 三个尺度同向（只是输入一致性，不是准确度承诺）
            elif cons == "split":
                lvl = "weak"        # 三个尺度互相矛盾
            else:
                lvl = "unknown"
            sig = {"level": lvl, "amp": round(amp, 1), "thr": round(thr, 1)}
        # ---- 区间校准：按 (周期, 档位, 质量组) 的扩张系数，把标称 80% 真正做成 80% ----
        # 不以中位为中心直接缩放，p25/p75 一起走，保证区间嵌套关系不乱
        calib_k = 1.0
        for s_ in stats:
            k = self._calib_k(period, s_["W"], cons)
            if abs(k - 1.0) < 1e-9:
                continue
            m_ = s_["median"]
            s_["p10"] = round(m_ - k * (m_ - s_["p10"]), 1)
            s_["p25"] = round(m_ - k * (m_ - s_["p25"]), 1)
            s_["p75"] = round(m_ + k * (s_["p75"] - m_), 1)
            s_["p90"] = round(m_ + k * (s_["p90"] - m_), 1)
            s_["calib"] = round(k, 2)
            if s_["W"] == main_w:
                calib_k = k
        # 模板之后的"真实走势"（若选的是历史段；以该股自身最后一根K线为界）
        cl = np.asarray(d.ohlc[j0, :, 3])
        own = np.where(np.isfinite(cl) & (cl > 0))[0]
        last_own = int(own[-1]) if len(own) else d.T - 1
        real = d.bars(j0, i1 + 1, min(i1 + 1 + dz, last_own + 1))
        real_dates = d.dates[i1 + 1:min(i1 + 1 + dz, last_own + 1)]

        return {
            "period": period, "unit": UNIT[period],
            "horizon": dz,            # 推演图长度（= 模板长度）
            "horizons": [int(x) for x in ws],   # 统计档位
            "mainW": int(main_w),     # 主结论档位
            "target": {"code": code, "name": d.names[j0],
                       "i0": i0, "i1": i1, "L": L,
                       "start": d.dates[i0], "end": d.dates[i1],
                       "price": round(px, 2),
                       "ohlc": d.bars(j0, i0, i1 + 1),
                       "dates": d.dates[i0:i1 + 1],
                       "later": i1 < last_own,
                       "gap": int(min(dz, max(0, last_own - i1))),
                       "real": real, "real_dates": real_dates},
            "total": int(len(ci)), "effN": int(eff_n), "capUsed": int(cap_used),
            "expanded": bool(cap_used > TOP_N), "matches": paths, "cases": cases,
            "percentiles": Q, "forecast": QP, "stats": stats,
            "predpath": predpath, "fan": fan,
            "cands": cands,
            "channels": used_ch,
            "weights": {k: round(float(v), 3) for k, v in w.items() if v > 0},
            "scales": scales,
            "scale_n": len(vals),
            "consensus": cons,
            "calib": round(calib_k, 2), "signal": sig,
            "quality": ("agree" if cons in ("bull", "bear") else
                        ("split" if cons == "split" else "unknown")),
        }

    def quick_median(self, period, code, i0, i1, thr=0.85, w=None, as_of=None):
        """轻量版：只算"之后中位涨幅"，用于多尺度一致性判断，不构造展示数据。

        必须与 analog 走同一套筛选口径（价格入池门槛 + 六维加权 + TOP_N），
        否则"换了尺度结论是否变化"就无从比较。as_of 与 analog 同义（时间边界）。
        """
        w = w or DEFAULT_W
        d = self.get(period)
        if code not in d.idx:
            return None
        j0 = d.idx[code]
        L = i1 - i0 + 1
        if L < 8:
            return None
        t_cut = d.T - 1 if as_of is None else min(int(as_of), d.T - 1)
        if t_cut < i1:
            t_cut = i1
        n_avail = t_cut + 1
        # 与主结论同档位，才谈得上"换个尺度看方向变不变"
        hz = max(1, min(MAIN_H[period], n_avail - L - 10))
        t = d.Lg[i0:i1 + 1, j0].astype(np.float64)
        if not np.isfinite(t).all():
            return None
        sdv = t.std()
        if sdv <= 0:
            return None
        z = ((t - t.mean()) / sdv).astype(np.float32)
        sd, valid = d.sd(L)
        n_win = t_cut - hz - L + 2
        keep = min(n_win, KEEP_MAX.get(period, sd.shape[0]))
        if keep <= 10:
            return None
        s0 = max(0, n_win - keep)          # 与 analog 一致：截断从最近往回切
        Win = sliding_window_view(d.x, L, axis=0)
        LOW = price_gate(thr)
        ci, si, cp = [], [], []
        B = 96
        for b0 in range(0, d.N, B):
            b1 = min(b0 + B, d.N)
            # einsum 直接在 stride 视图上求和，省掉 transpose+contiguous 的大块拷贝
            # （实测这一段原来占总耗时的 50%，换成 einsum 后快 9 倍）
            Wb = Win[s0:s0 + keep, b0:b1, :]
            dots = np.einsum("kbl,l->bk", Wb, z)
            with np.errstate(invalid="ignore", divide="ignore"):
                c = dots / (L * sd[s0:s0 + keep, b0:b1].T)
            c[~valid[s0:s0 + keep, b0:b1].T] = -2.0
            a, b = np.where(c >= LOW)
            if len(a):
                ci.append(a + b0); si.append(s0 + b + L - 1); cp.append(c[a, b])
        if not ci:
            return None
        ci = np.concatenate(ci); si = np.concatenate(si); cp = np.concatenate(cp)
        m = ci != j0
        ci, si, cp = ci[m], si[m], cp[m]
        if len(ci) < TOP_N * 2:      # 候选太少时中位数不稳，宁可不给结果
            return None
        if len(ci) > 20000:
            kk = np.argpartition(-cp, 20000)[:20000]
            ci, si, cp = ci[kk], si[kk], cp[kk]
        parts = {"price": cp}
        used = ["price"]
        if d.feat is not None:
            for chi, ch in enumerate(CHANNELS):
                if w.get(ch, 0.0) <= 0:
                    continue
                zt = d.tmpl_z(j0, i0, i1, chi)
                if zt is None:
                    continue
                parts[ch] = d.ch_corr(chi, ci, si, L, zt)
                used.append(ch)
        if (not NO_MKT) and d.mkt is not None and w.get("mkt", 0.0) > 0:
            ms = d.mkt_sim(i1, si, i_cut=t_cut)
            if np.isfinite(ms).any():
                parts["mkt"] = ms
                used.append("mkt")
        num = np.zeros(len(ci)); den = np.zeros(len(ci))
        for ch in used:
            wc = float(w.get(ch, 0.0))
            arr = parts[ch]
            ok = np.isfinite(arr)
            num[ok] += wc * arr[ok].astype(np.float64)
            den[ok] += wc
        score = np.where(den > 0, num / np.maximum(den, 1e-12), -2.0)
        ci2, si2, sc2 = ci, si, score
        sel = np.array(list(np.argsort(-sc2))[:TOP_N])
        e = si2[sel]; j = ci2[sel]
        ok = e + hz <= t_cut
        if ok.sum() < 10:
            return None
        fwd = np.expm1(d.Lg[e[ok] + hz, j[ok]] - d.Lg[e[ok], j[ok]])
        return float(np.median(fwd)) * 100

    def _calib_k(self, period, W, cons):
        """区间扩张系数（只用总体标定）。

        agree/split 的分组系数经样本外检验不稳定（300 模板标出 split 该放宽 30%，
        500 模板又变成该收窄 10%，覆盖率高低的排序在两个样本集之间直接翻转），
        所以只启用 all，分组只用于「方向可信度」的提示，不用来调区间宽度。
        """
        c = CALIB.get(period)
        if not c:
            return 1.0
        d = c.get(str(int(W))) or {}
        try:
            return float(d.get("all", 1.0))
        except Exception:
            return 1.0

    def _empty(self, d, code, j0, i0, i1, thr, dz, L, ws=None, main_w=None):
        px = float(np.exp(d.Lg[i1, j0]))
        cl = np.asarray(d.ohlc[j0, :, 3])
        own = np.where(np.isfinite(cl) & (cl > 0))[0]
        last_own = int(own[-1]) if len(own) else d.T - 1
        return {"period": d.period, "unit": UNIT[d.period],
                "horizon": dz,
                "horizons": [int(x) for x in (ws or [])],
                "mainW": int(main_w) if main_w else int(dz),
                "target": {"code": code, "name": d.names[j0], "i0": i0, "i1": i1,
                           "L": L, "start": d.dates[i0], "end": d.dates[i1],
                           "price": round(px, 2),
                           "ohlc": d.bars(j0, i0, i1 + 1),
                           "dates": d.dates[i0:i1 + 1],
                           "later": i1 < last_own,
                           "gap": int(min(dz, max(0, last_own - i1))),
                           "real": d.bars(j0, i1 + 1, min(i1 + 1 + dz, last_own + 1)),
                           "real_dates": d.dates[i1 + 1:min(i1 + 1 + dz, last_own + 1)]},
                "total": 0, "effN": 0, "matches": [], "cases": [], "percentiles": {},
                "forecast": {}, "stats": [], "predpath": [], "fan": [], "signal": {"level": "unknown", "amp": 0.0, "thr": 0.0}}





