# -*- coding: utf-8 -*-
"""Trend Path 推理：给一只股票在某个 as_of 时点，输出未来节点价格路径（紫色线的数据源）。

两个模型协同（都只用 <= as_of 的信息，训练集标签全部成熟）：

  · Trend Path Regressor：各节点累计收益 R_k 的中位预测 → 连成路径（紫色实线）
  · Trend Classifier     ：三分类趋势状态概率 → 报告里的"趋势状态"（辅助，不决定线形）

模型缓存：`data/trend/path_cache_{period}_{H}.pkl`（默认 7 天有效），
首次构建约 1~2 分钟，之后每次预测 < 1s。

用法：
    python -m trend.path_predict --code sz300979 --period w --H 13   # 命令行看一眼
"""
import os
import sys
import glob
import json
import time
import collections

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData, FEATURE_ORDER  # noqa: E402
from trend.path_model import nodes_for, dense_nodes, make_regressor, predict_path  # noqa: E402
from trend.model import make_model  # noqa: E402
from trend.calib import (fit_grouped, apply_grouped, regime_edges,  # noqa: E402
                         regime_of)
from trend.events import get_book  # noqa: E402
from trend.path_neutral import xsec_mean  # noqa: E402
from trend import ENGINE_VERSION  # noqa: E402

CACHE_DIR = os.path.join(ROOT, "data", "trend")

# 同一周期的面板号：面板里的 X 与 H 无关（Y 各模块自己按 Lg 造），
# 所以每个周期只需要一份面板文件，path_sim / path_band / path_quantile 共用。
PANEL_H = {"d": 60, "w": 52, "m": 12}

# walk-forward 的样本外折数（第 0 段只做初始训练）。
# path_sim 的模型折、path_predict 的分类器折都用这一份，保证"路径"和"状态"是同一个时点视角。
N_BLOCKS = {"d": 2, "w": 3, "m": 3}
# 折分类器的树数：只用于历史回放展示，降到 120 可以把每档重建时间压掉一半左右。
# 因果性由折边界保证，与超参无关；超参差异记录在缓存里（cls_blocks[*].trees）。
CLS_FOLD_TREES = 120

# ---------------- 大 pkl 的加载 ----------------
# 曾经试过"按 mtime 缓存已反序列化的对象"（每请求可省 190+176ms），但 xgboost 的
# Booster 不是线程安全的，threaded=True 下并发 predict 会让进程直接退出（无 traceback）。
# 所以默认关掉，想要就设 TREND_PKL_CACHE=1（只在单线程/离线场景用）。
_PKL_CACHE_ON = os.environ.get("TREND_PKL_CACHE", "0") == "1"
_PKL_KEEP = 4
_PKL_MEM = collections.OrderedDict()


def atomic_dump(obj, fp):
    """先写 .tmp 再 os.replace：重建缓存时，正在服务的进程不会读到写了一半的文件。"""
    import joblib
    tmp = fp + ".tmp"
    joblib.dump(obj, tmp)
    os.replace(tmp, fp)


def load_pkl_cached(fp):
    """带 mtime 失效的 joblib 加载（默认关闭，见 _PKL_CACHE_ON）。

    默认**不缓存**：xgboost 的 Booster 对象不是线程安全的，而 Flask 是 threaded=True，
    浏览器一次会并发好几个请求（stocks / overview / analog / v2 report / trend path …），
    共享同一个 Booster 做 predict 会偶发进程级崩溃（无 traceback）。
    以前每次请求各 joblib.load 一份，反而天然隔离。这里保留开关，想要就用
    TREND_PKL_CACHE=1 打开，并且只适合单线程场景。
    """
    import joblib
    if not _PKL_CACHE_ON:
        return joblib.load(fp)
    try:
        st = os.stat(fp)
    except OSError:
        return None
    key = (os.path.abspath(fp), int(st.st_mtime_ns), int(st.st_size))
    hit = _PKL_MEM.get(key)
    if hit is not None:
        _PKL_MEM.move_to_end(key)
        return hit
    obj = joblib.load(fp)
    _PKL_MEM[key] = obj
    while len(_PKL_MEM) > _PKL_KEEP:
        _PKL_MEM.popitem(last=False)
    return obj

# ---- 回滚开关（环境变量，默认全开；出问题逐项关掉即可）----
#   TREND_PATH_NEUTRAL=0  → 紫线改回"绝对收益"目标（旧版行为）
#   TREND_PATH_SIM=0      → 不生成逐期模拟路径（紫线退回节点中位数插值）
def _sw(name, default="1"):
    return os.environ.get(name, default) not in ("0", "false", "False", "off")
_VAL = {}


def intervals_summary(period, H):
    """读区间验收结果（P3）。没通过就明确返回 enabled=False，附覆盖率证据。"""
    import json as _json
    fp = os.path.join(CACHE_DIR, f"path_intervals_{period}_H{H}.json")
    if not os.path.exists(fp):
        return dict(enabled=False, status="该档位还没有区间验收记录")
    try:
        d = _json.load(open(fp, encoding="utf-8"))
    except Exception:
        return dict(enabled=False, status="区间验收文件损坏")
    v = d.get("verdict") or {}
    covs = v.get("coverages") or []
    ncovs = v.get("naive_coverages") or []
    method = v.get("method")
    if method == "conditional_cqr":
        status = "已通过独立验证（条件分位+CQR），覆盖率 %s" % "/".join("%.1f%%" % c for c in covs)
    elif method == "naive_normal":
        status = ("已通过独立验证（正态区间 ±1.2816·σ·√k），覆盖率 %s"
                  % "/".join("%.1f%%" % c for c in ncovs))
    else:
        status = ("未通过独立验证：条件区间覆盖率 %s、正态区间覆盖率 %s（要求 72~88%%）"
                  % ("/".join("%.1f%%" % c for c in covs), "/".join("%.1f%%" % c for c in ncovs)))
    return dict(enabled=bool(v.get("enabled")), method=method, status=status,
                coverages=covs, naive_coverages=ncovs, final_node=v.get("final_node"))


def market_status(period, H):
    """市场项是否被允许进入紫线（path_market 的判定）。"""
    import json as _json
    fp = os.path.join(CACHE_DIR, f"path_market_{period}_H{H}.json")
    if not os.path.exists(fp):
        return dict(enabled=False, method="A_zero", note="市场项尚未验证 → 按 0 处理")
    try:
        v = _json.load(open(fp, encoding="utf-8")).get("verdict") or {}
        return dict(enabled=bool(v.get("enabled")), method=v.get("method", "A_zero"),
                    note=v.get("note", ""))
    except Exception:
        return dict(enabled=False, method="A_zero", note="市场项读取失败 → 按 0 处理")


_XSEC = {}          # (周期,档位,节点,模型,日期) → 全市场各节点分数矩阵，供"相对强弱分位"用
_XSEC_MAX = 24      # 上限（每条约 1.4MB），避免长期运行无限涨内存


def _xsec_scores(td, i, b, nodes, verbose=False):
    """给定日期，算出**全市场**每只股票在每个节点的模型分数（截面分位要用到）。"""
    # 键必须覆盖"决定输出的全部输入"：档位 H、节点清单、以及模型缓存签名。
    # 原来只有 (period, b.get("H"), 日期)，而调用处传的 b 没有 "H"（恒为 None），
    # 于是 dense_nodes(13) 与 dense_nodes(26) 都是 13 个节点、长度相同节点不同 →
    # 命中缓存后按新顺序读旧模型的分数，整体错位一行（实测 13 个节点里 12 个不同）。
    reg_b = b.get("reg") if isinstance(b, dict) else None
    key = (td.period, b.get("H") if isinstance(b, dict) else None,
           tuple(int(k) for k in nodes), id(reg_b) if reg_b else 0, str(td.d.dates[i]))
    if key in _XSEC:
        return _XSEC[key]
    d = td.d
    N = td.N
    k_of = td.p2.k_of
    mf = td.market_feats(i)
    inf = td.industry_feats(i, k_of)
    sf = td.stock_feats(i, k_of)
    book = get_book()
    Xall = np.full((N, len(FEATURE_ORDER)), np.nan, dtype=np.float32)
    for c_, name in enumerate(FEATURE_ORDER):
        if name in mf:
            Xall[:, c_] = mf[name]
        elif name in inf:
            Xall[:, c_] = inf[name]
        elif name.startswith("ev_"):
            continue          # 事件特征下面单独按股票填
        else:
            v = sf.get(name)
            if v is not None:
                Xall[:, c_] = v
    if book.ok:
        ev_cols = {n: c_ for c_, n in enumerate(FEATURE_ORDER) if n.startswith("ev_")}
        asof = d.dates[i]
        for j_, code_ in enumerate(d.codes):
            f = book.features(code_, asof)
            for nm, val in f.items():
                col = ev_cols.get(nm)
                if col is not None:
                    Xall[j_, col] = val
    scores = np.full((len(nodes), N), np.nan, dtype=np.float32)
    from trend.path_sim import sim_predict          # Booster 走 inplace_predict，sklearn 走 predict
    for ci_, k in enumerate(nodes):
        mdl = b["reg"].get(int(k)) if isinstance(b, dict) else None
        if mdl is not None:
            scores[ci_] = sim_predict(mdl, Xall)
    _XSEC[key] = (scores, Xall)
    # 上限：每个键约 1.4MB（nodes×N + N×42），长期开着的服务需要淘汰机制
    if len(_XSEC) > _XSEC_MAX:
        for k in list(_XSEC)[:len(_XSEC) - _XSEC_MAX]:
            _XSEC.pop(k, None)
    return _XSEC[key]


def rank_percentile(td, i, b, nodes, code):
    """目标股票在每个节点的**截面分位**（0~100，越高=预计相对越强）。

    b：传的是 `path_sim` 的因果模型（`{k: 模型}` 包装成 {"reg": ...}），
    这样"相对强弱分位"与紫线用的是同一套模型；传 None 时返回 None。
    """
    if not b or not b.get("reg"):
        return None
    nodes = sorted(b["reg"].keys())        # 用缓存里真实存在的节点，避免出现 None
    try:
        scores, _ = _xsec_scores(td, i, b, nodes)
        j = int(td.d.idx[code])
        out = []                      # 不塞 step0：当前时点没有预测分位，硬写 50 会误导
        for ci_, k in enumerate(nodes):
            row = scores[ci_]
            ok = np.isfinite(row)
            if ok.sum() < 50:
                out.append({"step": int(k), "pct": None})
                continue
            v = row[j]
            pct = float(np.mean(row[ok] < v) * 100) if np.isfinite(v) else None
            out.append({"step": int(k), "pct": round(pct, 1) if pct is not None else None})
        return out
    except Exception:
        return None


def cond_scenarios(td, i, nodes, p0, rs, sig_m=None):
    """已删除（2026-12，V3.5）：原来给「市场偏强/中性/偏弱」三条假设价格线。

    去掉的理由：
      1. 它只是"假设大盘按 ±1σ·√k 漂移会怎样"，不是预测；而 `trend/path_market.py`
         已经在三个周期上都否决了市场漂移的可预测性；
      2. 画在图上会被当成目标价，与"不提供目标价"的产品立场冲突；
      3. 页面没有为它做图例，用户会把那条深绿虚线误认成"昨天的路径"。
    保留函数只为让外部调用方不至于 ImportError，永远返回空。
    """
    return None, None


def scenarios(period, H, code, as_of, nodes, p0, n_show=6):
    """已废弃：残差情景线改由 `trend/path_sim.py` 统一产出（那套按 as_of 隔离残差）。

    旧实现读 `data/trend/path_scen_*.json`（固定 75/25 切分造的残差），有两个毛病：
      1. 残差不按 as_of 隔离，历史回放会用到未来样本；
      2. 画线时只叠残差、不加中位路径（`exp(0.0+dv)`），画出来的是一堆围绕当前价的
         噪声线，与"叠加在预测路径上"的说明不符。
    保留这个函数只为让老的调用方不至于 ImportError，永远返回空。
    """
    return None, None


def _cls_summary(period, H):
    """三分类状态模型的样本外记录（trend.validate 落盘）。"""
    import json as _json
    fp = os.path.join(CACHE_DIR, f"validate_{period}_H{H}_lgbm.json")
    if not os.path.exists(fp):
        return {}
    try:
        d = _json.load(open(fp, encoding="utf-8"))
        f1, mcc = [], []
        for f in d.get("folds", []):
            a = (f.get("ablations") or {}).get("ABCD") or (f.get("ablations") or {}).get("ABC")
            if a:
                f1.append(round(float(a["macro_f1"]), 3))
                mcc.append(round(float(a["mcc"]), 3))
        if not f1:
            return {}
        return dict(macro_f1=f1, macro_f1_mean=round(float(sum(f1) / len(f1)), 3),
                    mcc=mcc, mcc_min=min(mcc), mcc_max=max(mcc))
    except Exception:
        return {}


def validation_summary(period, H):
    """读路径模型的样本外验收结果，给页面用的摘要。

    优先用「截面超额口径」的验收（`path_neutral_*`，就是现在模型实际在学的目标）；
    没有再退回老的绝对收益口径（`path_validate_*`）。
    """
    key = (period, H)
    if key in _VAL:
        return _VAL[key]
    import json as _json
    fp0 = os.path.join(CACHE_DIR, f"path_neutral_{period}_H{H}_raw.json")
    try:
        _st = os.stat(fp0 if os.path.exists(fp0)
                      else os.path.join(CACHE_DIR, f"path_validate_{period}_H{H}.json"))
        _mk = (int(_st.st_mtime), int(_st.st_size))
    except OSError:
        _mk = (0, 0)
    # 用文件指纹做键：原来只按 (period,H) 缓存，跑完新的验收脚本后进程里读到的还是旧值
    # （页面上的"检验"标签会一直停在上一版结论，直到重启服务）。
    key = (period, H, _mk)
    neutral_file = os.path.exists(fp0)
    fp = fp0 if neutral_file else os.path.join(CACHE_DIR, f"path_validate_{period}_H{H}.json")
    out = {}
    if os.path.exists(fp):
        try:
            d = _json.load(open(fp, encoding="utf-8"))
            try:                                  # 旧验收文件里的周标签统一成普通日期
                from web.engine import iso_from_week as _iso
                import re as _re
                def _fix(v):
                    if isinstance(v, str):
                        return _iso(v) if _re.match(r"^\d{4}W\d+$", v) else v
                    if isinstance(v, list):
                        return [_fix(x) for x in v]
                    if isinstance(v, dict):
                        return {k: _fix(x) for k, x in v.items()}
                    return v
                d = _fix(d)
            except Exception:
                pass
            nodes = d.get("nodes") or []
            kmax = max(nodes) if nodes else None
            ics, ts, sk = [], [], []
            for f in d.get("folds", []):
                rows = f.get("rows")
                if rows is not None:                     # 截面超额口径：rows 是列表
                    v = next((r for r in rows if int(r.get("node", -1)) == int(kmax)), None)
                    if v:
                        ics.append(v.get("ic")); ts.append(v.get("t")); sk.append(v.get("skill"))
                    continue
                v = (f.get("nodes") or {}).get(str(kmax)) or (f.get("nodes") or {}).get(kmax)
                if not v:
                    continue
                ics.append(v.get("xic")); ts.append(v.get("t")); sk.append(v.get("skill"))
            ics = [x for x in ics if x is not None]
            ts = [x for x in ts if x is not None]
            sk = [x for x in sk if x is not None]
            if ics:
                out = dict(final_node=int(kmax), n_folds=len(ics), cls=_cls_summary(period, H),
                           ic_mean=round(float(sum(ics) / len(ics)), 3),
                           t_min=round(float(min(ts)), 2) if ts else None,
                           skill_min=round(float(min(sk)) * 100, 1) if sk else None,
                           skill_max=round(float(max(sk)) * 100, 1) if sk else None,
                           ic_by_fold=[round(float(x), 3) for x in ics if x is not None],
                           status=("可用" if ics and min(ics) > 0.05 else "谨慎（最近一折偏弱）"),
                           span=[d["folds"][0]["test_dates"], d["folds"][-1]["test_dates"]])
        except Exception:
            out = {}
    _VAL[key] = out
    return out
CLS_NAMES = {0: "下跌", 1: "震荡", 2: "上涨"}


def cache_path(period, H):
    return os.path.join(CACHE_DIR, f"path_cache_{period}_{H}.pkl")


def data_sig(td):
    """数据指纹：底层缓存文件的大小+修改时间 + **特征定义版本**。

    早期版本用"末日期"当指纹，导致周线标签从 2026W49 改成 2026-12-04 时全量缓存误判过期。
    V3.6 又把 `FEATURE_VERSION` 并进来：这份指纹同时喂给 `cache_freshness`、
    `_panel_sig`、`path_sim.cache_payload`、`path_band.band_payload` 四处——
    只改特征**算法**（比如把 `dd_from_high` 从 250 根改成按周期、把行业 breadth 的
    分母从"全部成员"改成"有数据的成员"）而行情文件没变时，旧面板/旧模型会被静默复用，
    推理却用新特征（train/serve skew）。放进这一个入口就全覆盖了。
    """
    from trend.data import FEATURE_VERSION
    d = td.d
    fp = os.path.join(ROOT, "data", f"cache_{td.period}.npz")
    try:
        st = os.stat(fp)
        return (f"npz:{st.st_size}:{int(st.st_mtime)}:{int(d.T)}x{int(d.N)}"
                f"|feat:{FEATURE_VERSION}")
    except OSError:
        return (f"?|{int(d.T)}x{int(d.N)}|{len(FEATURE_ORDER)}|feat:{FEATURE_VERSION}")


def events_sig():
    """事件文件指纹（业绩预告/增减持/公告等 jsonl 的大小与时间）。"""
    parts = []
    for fp in sorted(glob.glob(os.path.join(ROOT, "data", "events", "*.jsonl"))):
        try:
            st = os.stat(fp)
            parts.append(f"{os.path.basename(fp)}:{st.st_size}:{int(st.st_mtime)}")
        except OSError:
            pass
    return ";".join(parts)


def _panel_sig(period, H, stride, min_hist, dsig="", require_label=True):
    """面板缓存的指纹：周期/目标/步长/**特征定义版本**/特征集/事件文件大小与时间。"""
    import hashlib
    from trend.data import FEATURE_VERSION
    ev = []
    for fp in sorted(glob.glob(os.path.join(ROOT, "data", "events", "*.jsonl"))):
        try:
            st = os.stat(fp)
            ev.append(f"{os.path.basename(fp)}:{st.st_size}:{int(st.st_mtime)}")
        except OSError:
            pass
    key = "|".join([period, str(H), str(stride), str(min_hist), dsig,
                    FEATURE_VERSION,            # 特征算法变了 → 面板必须重建（原来只比名字）
                    ",".join(FEATURE_ORDER), ";".join(ev),
                    "lab=%d" % int(bool(require_label))])
    return hashlib.md5(key.encode("utf-8")).hexdigest()[:12]


def load_or_build_panel(td, H, stride, min_hist, verbose=False, require_label=True):
    """面板落盘缓存：特征工程要 18s 左右，重复构建没必要。"""
    sig = _panel_sig(td.period, H, stride, min_hist, data_sig(td), require_label)
    fp = os.path.join(CACHE_DIR, f"panel_{td.period}_{H}_{stride}_{sig}.npz")
    if os.path.exists(fp):
        try:
            z = np.load(fp, allow_pickle=True)
            if verbose:
                print(f"  面板缓存命中 {os.path.basename(fp)}", flush=True)
            return dict(X=z["X"], y=z["y"], dates=z["dates"], didx=z["didx"],
                        jidx=z["jidx"], codes=z["codes"], features=list(z["features"]),
                        groups=z["groups"].item())
        except Exception:
            pass
    P = td.panel(H=H, stride=stride, min_hist=min_hist, require_label=require_label)
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        # 原子写：面板有 100~170MB，直接 np.savez(fp) 中途崩溃会留下半截文件，
        # 而上面的读取分支用 try/except 把它当成"没有缓存" → 每个请求都重建
        # （表现出来就是"随机卡死几十秒"）。
        tmp = fp + ".tmp.npz"
        np.savez(tmp, X=P["X"], y=P["y"], dates=P["dates"], didx=P["didx"], jidx=P["jidx"],
                 codes=P["codes"], features=np.array(P["features"]),
                 groups=np.array(P["groups"], dtype=object))
        os.replace(tmp, fp)
        if verbose:
            print(f"  面板已缓存 {os.path.basename(fp)}", flush=True)
    except Exception as e:
        if verbose:
            print("  面板缓存写入失败：", e)
    return P


def _future_dates(td, i, H):
    """未来 H 期各自对应的日期，用于横轴标注。

    数据里已经有的那几期用真实日期（est=0），越界的按周期外推（est=1，
    前端加「≈」前缀，不假装是真实交易日）。
    """
    import re as _re2
    dates = [str(v) for v in td.d.dates]
    T = len(dates)
    out = []
    for k in range(1, int(H) + 1):
        if i + k < T:
            v = dates[i + k]
            if _re2.match(r"^\d{4}W\d+$", v):
                try:
                    from web.engine import iso_from_week as _iso2
                    v = _iso2(v)
                except Exception:
                    pass
            out.append([v, 0])
        else:
            out.append([_future_label(dates[i], k, td.period), 1])
    return out


def _future_label(last_label, k, period):
    """把"最后一根 K 线的标签"往后推 k 期，得到预测节点的日期（未来没有真实 K 线）。

    月线先按**月份**算：`cache_m` 的标签是 `"2026-12-01"`（10 位 ISO，不是 `"2026-12"`），
    以前靠 `len(lab)==7` 识别月线，那个分支永远进不去，于是月线落到日线分支、
    按 `round(1.45*k)` 天外推——12 个月的节点全挤在 2026-12-02 ~ 12-18。
    """
    import datetime
    import re as _re
    lab = str(last_label)
    try:
        if period == "m":                                  # 月线：按月份进位，保留 -01 标签格式
            m = _re.match(r"^(\d{4})-(\d{1,2})", lab)
            if m:
                tot = int(m.group(1)) * 12 + (int(m.group(2)) - 1) + int(k)
                return "%04d-%02d-01" % (tot // 12, tot % 12 + 1)
        if "W" in lab:                                    # 旧缓存里的周标签 2026W49
            y, w = lab.split("W")
            d0 = datetime.date.fromisocalendar(int(y), int(w), 5)
            return (d0 + datetime.timedelta(days=7 * int(k))).isoformat()
        if len(lab) >= 10 and lab[4] == "-" and lab[7] == "-":   # 周线/日线都是 ISO 日期
            d0 = datetime.date.fromisoformat(lab[:10])
            days = 7 * int(k) if period == "w" else round(1.45 * int(k))
            return (d0 + datetime.timedelta(days=days)).isoformat()
        d0 = datetime.date.fromisoformat(lab[:10])        # 日线：按自然日 ≈1.45 倍（含周末）
        return (d0 + datetime.timedelta(days=round(1.45 * int(k)))).isoformat()
    except Exception:
        return lab


def features_row(td, i, code):
    """按面板相同的特征顺序，组装单只股票在 i 时点的特征向量。"""
    d = td.d
    j = int(d.idx[code])
    k_of = td.p2.k_of
    mf = td.market_feats(i)
    inf = td.industry_feats(i, k_of)
    sf = td.stock_feats(i, k_of)
    book = get_book()
    ev = book.features(code, d.dates[i]) if book.ok else {}
    x = np.full(len(FEATURE_ORDER), np.nan, dtype=np.float32)
    for c, name in enumerate(FEATURE_ORDER):
        if name in mf:
            x[c] = mf[name]
        elif name in ev:
            x[c] = ev[name]
        elif name in inf:
            v = inf[name]
            x[c] = v[j] if j < len(v) else np.nan
        else:
            v = sf[name]
            x[c] = v[j] if v is not None and j < len(v) else np.nan
    return x


def _panel_labels(td, P, H, c=0.5):
    """按面板行现算 H 期的三分类标签（0/1/2，无效 -1）。

    为什么不在面板里存：面板的 X（42 个特征）与 H 无关，只有这份分类标签依赖 H。
    原来为了拿标签，每个档位都重建一份面板——日线 4 个档位 = 4 次全市场特征工程，
    每次约 50 秒，纯浪费。现在面板每周期只建一份，标签在这里按需算（0.5 秒级）。
    """
    y = np.full(len(P["didx"]), -1, dtype=np.int8)
    cache = {}
    for i in np.unique(P["didx"]):
        yi, _, _, _ = td.labels(int(i), H, c=c)
        cache[int(i)] = yi
    for k in range(len(P["didx"])):
        y[k] = cache[int(P["didx"][k])][P["jidx"][k]]
    return y


def _fit_cls(X, YCLS, didx, ok_mask, col_mom, seed=0, n_jobs=6, trees=None):
    """在 ok_mask 内按时间 80/20 切分，训三分类器并标定。返回 dict 或 None。

    80/20 的切点取该 mask 内时点的 80% 分位；校准段对分类器是纯样本外。
    trees：树数（折模型用 120，省重建时间；因果性靠折边界，不靠超参）。
    """
    sel = ok_mask & (YCLS >= 0)
    if int(sel.sum()) < 5000:
        return None
    thr = float(np.quantile(didx[sel], 0.8))
    fit_m = sel & (didx < thr)
    cal_m = sel & (didx >= thr)
    if int(fit_m.sum()) < 3000 or int(cal_m.sum()) < 200:
        return None
    prior = np.bincount(YCLS[fit_m], minlength=3) / max(1, int(fit_m.sum()))
    edges = regime_edges(X[fit_m][:, col_mom])
    cal = {"global": [1.0, 0.5], "groups": {}}
    cls = make_model("lgbm", seed=seed, n_jobs=n_jobs, n_estimators=trees)
    cls.fit(X[fit_m], YCLS[fit_m])
    try:
        p_cal = cls.predict_proba(X[cal_m])
        g_cal = regime_of(X[cal_m][:, col_mom], edges)
        cal = fit_grouped(p_cal, YCLS[cal_m], g_cal, prior)
    except Exception:
        pass
    return dict(cls=cls, prior=prior, cal=cal, cal_edges=[float(v) for v in edges],
                cal_col=int(col_mom), thr=thr, n_train=int(fit_m.sum()),
                trees=(int(trees) if trees else None))


def _cls_for(b, i):
    """按 as_of 选分类器：折内用折模型，实盘用全量模型，太早返回 (None, 原因)。

    返回的是一**整个 dict**（含 cls/prior/cal/cal_edges/cal_col），调用方直接取字段。
    与 `path_sim._models_for` 同一套折边界，保证"路径模型"和"状态分类"是同一个时点视角。
    """
    blocks = b.get("cls_blocks") or []
    if not blocks:
        # 旧缓存没有折分类器：仍然给结果，但调用方要标注它非因果
        return None, "该缓存没有折分类器（旧格式），趋势概率来自全量模型、非因果"
    live_from = int(b.get("cls_causal_from") or 0)
    if live_from and i >= live_from:
        return b.get("cls_final") or None, "最终分类器（全部成熟数据）"
    for sg in blocks:
        if sg["start"] <= i < sg["end"]:
            return sg, "折分类器（训练截至 %s）" % sg.get("first_date")
    return None, "as_of 早于第一个样本外折，当时没有可用的因果分类器"


def build_cache(td, H=13, seed=0, n_jobs=6, verbose=True, stride=None, dense=True,
                neutral=None):
    """训练路径回归 + 状态分类，并固化分组概率标定，存盘。

    stride 默认按周期取：周线 3、日线 10、月线 1（日线按 3 会生成 300 万行，没必要）。
    面板按"每周期一份"共用（`require_label=False`），分类标签用 `_panel_labels` 现算。
    """
    if neutral is None:
        neutral = _sw("TREND_PATH_NEUTRAL")
    d = td.d
    if stride is None:
        stride = {"d": 10, "w": 3, "m": 1}.get(td.period, 3)
    mh = min(80, max(40, H))
    P = load_or_build_panel(td, PANEL_H.get(td.period, H), stride, mh, verbose=verbose,
                            require_label=False)
    X, didx, jidx = P["X"], P["didx"], P["jidx"]
    YCLS = _panel_labels(td, P, H)          # 分类标签随 H 变，不存面板里
    ok_tr = (didx + H <= td.T - 1) & (YCLS >= 0)
    tr_i = didx[ok_tr]
    thr = float(np.quantile(tr_i, 0.8))
    fit_mask = ok_tr & (didx < thr)
    cal_mask = ok_tr & (didx >= thr)
    Xtr = X[ok_tr]
    reg = {}
    node_list = dense_nodes(H) if dense else nodes_for(H)
    for k in node_list:
        y = np.full(len(didx), np.nan)
        ok = didx + k < td.T
        idx = didx[ok] + k
        y[ok] = d.Lg[idx, jidx[ok]] - d.Lg[didx[ok], jidx[ok]]
        if neutral:
            # 只学"当日截面超额"：水平交给随机游走（实测水平不可预测、超额排序有信息）
            y = y - xsec_mean(y, didx)
        sel = ok_tr & np.isfinite(y)
        if sel.sum() < 5000:
            continue
        m = make_regressor(seed=seed, n_jobs=n_jobs)
        m.fit(X[sel], y[sel])
        reg[int(k)] = m
        if verbose:
            print(f"  节点 {k}: {int(sel.sum())} 行", flush=True)
    ycls = YCLS[ok_tr]
    col_mom = FEATURE_ORDER.index("mkt_mom20")
    # ---- 全量分类器（实盘用）：训练段末尾 20% 时点做概率校准 ----
    final_cls = _fit_cls(X, YCLS, didx, ok_tr, col_mom, seed=seed, n_jobs=n_jobs)
    if final_cls is None:
        raise RuntimeError("分类器训练样本不足")
    prior = final_cls["prior"]
    cal_params = final_cls["cal"]
    edges = final_cls["cal_edges"]
    cls = final_cls["cls"]
    if verbose:
        print(f"  标定：全局 T={cal_params['global'][0]:.2f} λ={cal_params['global'][1]:.2f}，"
              f"分组 {len(cal_params['groups'])} 个", flush=True)
    # ---- 折分类器（历史 as_of 用）：折边界与 path_sim 完全一致 ----
    nb = N_BLOCKS.get(td.period, 3)
    uidx = np.unique(didx)
    cuts = np.array_split(uidx, nb + 1)
    cls_blocks = []
    for bi in range(1, nb + 1):
        lo = int(cuts[bi][0])
        hi = int(cuts[bi + 1][0]) if bi < nb else int(td.T)
        m = (didx + H <= lo) & (YCLS >= 0)
        r = _fit_cls(X, YCLS, didx, m, col_mom, seed=seed, n_jobs=n_jobs,
                     trees=CLS_FOLD_TREES)
        if r:
            r.update(start=lo, end=hi, idx=bi, first_date=str(d.dates[min(lo, td.T - 1)]))
            cls_blocks.append(r)
            if verbose:
                print(f"  折 {bi} 分类器：训练 {r['n_train']:,} 行（截至 {r['first_date']}）", flush=True)
    # 折分类器的因果边界：全量分类器的训练标签最晚落在这一期（与 path_sim 的 reg_causal_from 同义）
    _tr_idx = didx[ok_tr]
    cls_causal_from = int(_tr_idx.max() + H) if _tr_idx.size else 0
    os.makedirs(CACHE_DIR, exist_ok=True)
    atomic_dump(dict(reg=reg, cls=cls, prior=prior, H=H, period=td.period,
                     features=list(FEATURE_ORDER), dense=bool(dense), neutral=bool(neutral),
                     cal=cal_params, cal_edges=[float(v) for v in edges],
                     cal_col=int(col_mom),
                     n_train=len(Xtr),
                     # 因果：分类器也按折给，历史 as_of 不再用全量模型
                     cls_final=dict(cls=cls, prior=prior, cal=cal_params,
                                    cal_edges=[float(v) for v in edges], cal_col=int(col_mom)),
                     cls_blocks=cls_blocks,
                     cls_causal_from=cls_causal_from,
                     cls_causal_at=(str(d.dates[min(cls_causal_from, td.T - 1)])
                                    if cls_causal_from else ""),
                     n_blocks=nb,
                     trained_at=time.time(),
                     sig=data_sig(td), esig=events_sig(),
                     version=ENGINE_VERSION), cache_path(td.period, H))
    return dict(reg=reg, cls=cls, prior=prior, cls_blocks=cls_blocks,
                cls_final=dict(cls=cls, prior=prior, cal=cal_params,
                               cal_edges=[float(v) for v in edges], cal_col=int(col_mom)),
                cls_causal_from=cls_causal_from, n_blocks=nb)


def cache_freshness(b, td, dense=True, neutral=None, max_age_days=7):
    """模型缓存能不能复用。返回 (ok, 原因)。唯一判断入口，测试直接调它。

    检查项（任何一项不满足都要重建）：
      有效期 / 行情签名 / 事件签名 / 引擎版本 / 特征清单 / 列数 / 节点密度 / 训练口径
    """
    if not b:
        return False, "缓存为空"
    if neutral is None:
        neutral = _sw("TREND_PATH_NEUTRAL")
    if time.time() - b.get("trained_at", 0) >= max_age_days * 86400:
        return False, "缓存过期（超过 %d 天）" % max_age_days
    if b.get("sig") != data_sig(td):
        return False, "行情更新过"
    if b.get("esig") != events_sig():
        return False, "事件文件更新过"
    if str(b.get("version") or "") != str(ENGINE_VERSION):
        return False, "引擎版本变了（缓存 %s / 当前 %s）" % (b.get("version"), ENGINE_VERSION)
    if list(b.get("features") or []) != list(FEATURE_ORDER):
        return False, "特征集变了"
    ncol_ok = all(getattr(m, "n_features_in_", len(FEATURE_ORDER)) == len(FEATURE_ORDER)
                  for m in (b.get("reg") or {}).values())
    if not ncol_ok:
        return False, "特征列数不一致"
    if bool(b.get("dense", False)) != bool(dense):
        return False, "节点密度变了"
    if bool(b.get("neutral", False)) != bool(neutral):
        return False, "训练口径变了"
    # V3.4：分类器也必须是 walk-forward 的折模型，否则历史 as_of 会拿到"见过未来"的概率
    if not b.get("cls_blocks"):
        return False, "没有折分类器（历史时点会用全量模型，非因果）"
    return True, ""


def get_cache(td, H=13, max_age_days=7, verbose=False, dense=True, neutral=None):
    """取模型缓存；版本/签名/特征/密度/口径任何一项不一致，或过期，就重建。"""
    if neutral is None:
        neutral = _sw("TREND_PATH_NEUTRAL")
    fp = cache_path(td.period, H)
    if os.path.exists(fp):
        try:
            b = load_pkl_cached(fp)
            ok, why = cache_freshness(b, td, dense=dense, neutral=neutral,
                                      max_age_days=max_age_days)
            if ok:
                return b
            if verbose:
                print(f"缓存 {os.path.basename(fp)} {why}，重建", flush=True)
        except Exception:
            pass
    if verbose:
        print("构建路径模型缓存…", flush=True)
    return build_cache(td, H=H, verbose=verbose, dense=dense, neutral=neutral)


def _sim_version_of(sim):
    """紫线的算法版本号：**统一从 path_sim 取**，不要在别处硬编码字符串。

    以前这里写死了 `"sim-v3.4-2026-12"` —— 之后 SIM_VERSION 一路升到 v3.7，
    这个回退值却没跟着改，写进日志的"模型版本"就可能是错的（复盘时无法确定是哪一版画的线）。
    """
    try:
        from trend.path_sim import SIM_VERSION
        return SIM_VERSION
    except Exception:
        return str((sim or {}).get("sim_version") or "")


def snap_index(d, j, as_of_index=None):
    """把请求的 `as_of_index` 吸附到"≤ 它"的最后一根**有价格的** K 线。

    旧写法是 `i = min(as_of_index, last_valid)`——只夹了上界，于是：
      · 用户在**停牌**那几根上松手 → `Lg[i]` 是 NaN，`p0 = exp(NaN)` 一路传到页面
        （价格全变 null、`isFinite(null)` 还是 true，整张图纵轴被拉到 0）；
      · `as_of_index` 传负数/超过末根 → 静默滑到别的日期，还会被当成 live 预测记进结算。
    `j` 是股票列下标。返回 None 表示这只股票在该时点之前完全没有价格（次新股上市前）。
    """
    ok = np.where(np.isfinite(d.Lg[:, j]))[0]
    if ok.size == 0:
        return None
    if as_of_index is None:
        return int(ok[-1])
    i = max(0, min(int(as_of_index), int(d.T) - 1))
    pos = int(np.searchsorted(ok, i, side="right")) - 1
    return int(ok[pos]) if pos >= 0 else None


def predict(td, code, as_of_index=None, H=13, cal=None, verbose=False):
    """返回报告用的路径结构（价格 + 节点 + 趋势状态 + 概率）。

    **因果性（V3.4 起）**：所有输出都按 as_of 选模型，不再有"特征截到历史、模型却见过未来"的旧路径：
      · 路径节点 → `path_sim` 的折模型（与紫线同一套，`_models_for`）
      · 趋势概率 → `path_cache` 的折分类器（`_cls_for`）
      · 波动带   → `path_band` 的分版本标定（`z_for`）
    拿不到因果版本时对应字段留空并带 `*_basis` 说明，**不拿全量模型顶替**。
    """
    d = td.d
    j = int(d.idx[code])
    i = snap_index(d, j, as_of_index)
    if i is None:
        raise ValueError("该股在所选时点之前没有价格数据（次新股/长期停牌），换个时点或股票")
    b = get_cache(td, H=H, verbose=verbose, dense=True)
    x = features_row(td, i, code)

    # ---- 路径节点：只用 path_sim 的因果模型（与紫线同源）----
    from trend.path_sim import (_load_cache as _load_sim, _models_for as _models_for_sim,
                                cache_ok as _sim_cache_ok, sim_predict)
    sim_b = _load_sim(td, H)
    sim_ok, sim_why = _sim_cache_ok(sim_b, td, H)
    reg_causal, path_basis = None, (sim_why or "没有 path_sim 缓存")
    if sim_ok:
        reg_causal, path_basis = _models_for_sim(sim_b, i)
    want_nodes = dense_nodes(H) if b.get("dense", True) else nodes_for(H)
    nodes, rs = [], {}
    if reg_causal:
        nodes = [int(k) for k in want_nodes if int(k) in reg_causal]
        for k in nodes:
            rs[int(k)] = float(sim_predict(reg_causal[int(k)], x.reshape(1, -1))[0])
    p0 = float(np.exp(d.Lg[i, j]))
    path = [{"step": 0, "price": round(p0, 2), "ret": 0.0, "excess": 0.0,
             "date": str(d.dates[i])}]
    for k in nodes:
        path.append({"step": int(k), "price": round(p0 * float(np.exp(rs[k])), 2),
                     "ret": round(float(np.expm1(rs[k])) * 100, 2),
                     "excess": round(float(np.expm1(rs[k])) * 100, 2),
                     "date": _future_label(d.dates[i], k, td.period), "future": True})
    band_info = intervals_summary(td.period, H)
    band = None
    band_basis = None
    if band_info.get("enabled"):
        # 只在这档的区间**已通过验收**、且 z 已经离线标定时才下发浅紫带。
        # 口径统一到 path_band.ewma_band（与页面上「看波动带」那个开关同一套数字）。
        # 因果性：ewma_band 内部用 z_for(as_of) 取"当时能看到的那一版标定"，
        # 拿不到就返回 None（历史太早的时点没有可用标定，不许拿全量 z 顶替）。
        try:
            from trend.path_band import ewma_band
            eb = ewma_band(td, code, H=H, as_of_index=i)
            if eb is not None:
                band = [{"step": 0, "lo": eb["price"], "hi": eb["price"]}]
                band += [{"step": int(p["step"]), "lo": p["lo"], "hi": p["hi"]}
                         for p in eb["points"]]
                band_basis = ("path_band:EwmaBand（口径统一，σ=%.2f%%，z 版本 %s）"
                              % (eb["sigma_pct"], eb.get("z_version_date") or "最新"))
        except Exception:
            band = None
            band_basis = None
    neutral = bool(b.get("neutral", False))
    mkt_stat = market_status(td.period, H)
    stage = None
    try:
        from trend.structure import struct_feats, stage_of, STRUCT_NAMES
        j0 = int(d.idx[code])
        sel = np.array([j0])
        sfeat = struct_feats(td.d, i, sel)          # 只算一次，阶段判定复用
        sf = sfeat[0]
        lab = stage_of(td.d, i, sel, feats=sfeat)[0]
        fx = dict(zip(STRUCT_NAMES, [round(float(v), 4) for v in sf]))
        stage = dict(label=str(lab),
                     hh=bool(fx["st_hh"] > 0.5), hl=bool(fx["st_hl"] > 0.5),
                     lh=bool(fx["st_lh"] > 0.5), ll=bool(fx["st_ll"] > 0.5),
                     pullback_pct=round(float(np.expm1(fx["st_pb_depth"])) * 100, 1),
                     pullback_len=int(round(fx["st_pb_len"] * 120)),
                     retrace=round(float(fx["st_retr"]) * 100, 0),
                     pos120=round(float(fx["st_pos120"]) * 100, 0),
                     atr_pct=round(float(fx["st_atr_pct"]), 2),
                     atr_rank=round(float(fx["st_atr_rank"]) * 100, 0),
                     vol_exp=round(float(fx["st_vol_exp"]), 2),
                     vol_asym=round(float(fx["st_vol_asym"]), 2),
                     upvol=round(float(fx["st_upvol"]), 2),
                     stall=round(float(fx["st_stall"]), 1),
                     false_break=bool(fx["st_fbrk"] > 0.5))
    except Exception:
        stage = None
    mtf = None
    try:
        from trend.structure import mtf_states
        mtf = mtf_states(td.d, i, code)
    except Exception:
        mtf = None
    rank_pct = rank_percentile(td, i, {"reg": reg_causal, "H": H} if reg_causal else None,
                               nodes, code)
    sim = None
    if _sw("TREND_PATH_SIM"):
        try:
            from trend.path_sim import simulate as sim_run
            sim = sim_run(td, code, as_of_index=i, H=H)
        except Exception as e:
            sim = None
    roll = None
    if sim:
        try:
            from trend.path_roll import roll_forward, record as roll_record
            roll = roll_forward(td, code, H, sim, as_of_index=i)
            roll_record(td.period, code, dict(
                # H 必须写进记录：`record()` 用它决定文件名（`{period}_{code}_H{H}.jsonl`）。
                # 不传就会写回迁移前的旧名，于是 `load_snapshots(period, code, H)` 永远读不到
                # 新记录 —— 表现是"继承量一直是 0"，看起来像没有昨天的快照。
                H=int(H),
                as_of=roll["as_of"], p0=roll["p0"], w=roll["w"], bucket=roll["bucket"],
                dev_pct=roll["dev_pct"], prev_as_of=roll["prev_as_of"],
                # `live`：这一次是不是"预测时点就是当时最后一根 K 线"（线上预测）。
                # 历史回放的快照也写进同一个文件，但它们的 as_of 在模型训练集里，
                # 误差偏乐观 —— 事后统计必须能把两类分开（pred_log 早就有这个字段，
                # 快照侧原来没有，等于没法清洗）。
                live=bool(int(i) == int(snap_index(td.d, j, None) or -1)),
                as_of_index=int(i),
                prev_new=[{"step": int(q["step"]), "price": float(q["price"])} for q in roll["fresh"]],
                inherited=[{"step": int(q["step"]), "price": float(q["price"])} for q in roll["inherited"]],
                final=[{"step": int(q["step"]), "price": float(q["price"])} for q in roll["final"]],
                n_final=len(roll["final"]),
                # 版本溯源：复盘时要知道这条紫线是哪一版 path_sim / 特征 / 残差池 / 折长 / 种子
                # 生成的（原来只存 path_cache 的 sig，与画紫线的模型不是一回事）。
                prov=dict(sim_sig=str(sim.get("sig") or ""),
                          sim_version=str(sim.get("sim_version") or ""),
                          model_used=str(sim.get("model_used") or ""),
                          bias_scope=str(sim.get("bias_scope") or ""),
                          pool_matured=int(sim.get("pool_matured") or 0),
                          pool_total=int(sim.get("pool_total") or 0),
                          pool_span=list(sim.get("pool_span") or []),
                          block=int(sim.get("block") or 0),
                          seed=int(sim.get("seed") or 0),
                          feat_version=str(sim.get("feat_version") or ""),
                          data_cutoff=str(sim.get("data_cutoff") or ""),
                          return_basis=str(sim.get("return_basis") or "")), model_trained=str(b.get("sig") or ""),
                ts=time.strftime("%Y-%m-%d %H:%M")))
        except Exception:
            roll = None
    try:
        from trend.pred_track import log_prediction
        if sim:
            # live：只有"预测的就是这只股票最后一根 K 线"才算线上预测；
            # 用户在历史区间上看到的紫线属于回放，模型训练时已经见过那段行情，
            # 记进结算样本会把"模型是不是在失效"这套判断污染掉。
            is_live = (i == int(snap_index(d, j, None)))
            log_prediction(dict(
                ts=time.strftime("%Y-%m-%d %H:%M"), period=td.period, code=code,
                as_of=str(d.dates[i]), as_of_index=int(i), H=int(H),
                live=bool(is_live),
                p0=float(sim.get("p0") or 0),
                path=[round(float(q["price"]), 2) for q in (sim.get("medoid") or [])],
                # 骨架（模型逐期增量的累加）也存一份：结算时用它判"模型看涨还是看跌"，
                # medoid 的终点还含随机残差，符号近随机，不能当模型方向。
                skel=[round(float(q["price"]), 2) for q in (sim.get("trend_path") or [])],
                stage=(stage or {}).get("label") if isinstance(stage, dict) else None,
                block=sim.get("block"), pool_cond=bool(sim.get("pool_cond")),
                # ---- 版本溯源（P1：原来只存了 path_cache 的 sig，与画紫线的 path_sim 不是一回事）----
                prov=dict(
                    sim_sig=str(sim.get("sig") or ""),          # 画这条紫线的 path_sim 缓存
                    sim_version=str(sim.get("sim_version") or _sim_version_of(sim)),
                    model_used=str(sim.get("model_used") or ""),  # 折模型 / 最终模型
                    bias_scope=str(sim.get("bias_scope") or ""),  # per_asof = 去偏只用当时成熟残差
                    pool_matured=int(sim.get("pool_matured") or 0),
                    pool_total=int(sim.get("pool_total") or 0),
                    pool_span=list(sim.get("pool_span") or []),
                    block=int(sim.get("block") or 0),
                    seed=int(sim.get("seed") or 0),
                    feat_version=str(sim.get("feat_version") or FEATURE_VERSION),
                    data_cutoff=str(sim.get("data_cutoff") or ""),  # 建缓存时的最后一根 K 线
                    return_basis="excess_over_market",             # 标签是超额，不是绝对涨跌
                    cls_sig=str(b.get("sig") or ""),               # 概率/分类那套模型
                )))
    except Exception:
        pass
    # 「市场偏强/偏弱」条件情景已删除（V3.5）：它只是假设，不是预测，见 cond_scenarios 的说明
    cond_scen, cond_meta = None, None
    # ---- 趋势概率：按 as_of 选分类器（折内用折模型）----
    entry, cls_basis = _cls_for(b, i)
    if entry is None and b.get("cls_blocks") is None:
        # 旧缓存没有折分类器：仍然给结果，但明确标注非因果
        entry = b
        cls_basis = cls_basis or "旧缓存：全量分类器（非因果）"
    if entry:
        probs = entry["cls"].predict_proba(x.reshape(1, -1))[0]
        pr = entry.get("prior")
        prior = np.asarray(pr if pr is not None else [1 / 3, 1 / 3, 1 / 3], dtype=float)
        cal_all = entry.get("cal") or {"global": [1.0, 0.5], "groups": {}}
        # 分组标定经验证不稳定（V2.6 验收：三折里两折比全局差），所以**只用全局 temp+prior**
        cal_params = {"global": cal_all.get("global", [1.0, 0.5]), "groups": {}}
        edges = entry.get("cal_edges") or []
        ci = int(entry.get("cal_col", FEATURE_ORDER.index("mkt_mom20")))
        g = regime_of(np.array([x[ci]]), edges)
        probs_cal = apply_grouped(probs.reshape(1, -1), g, cal_params, prior)[0]
        cls_i = int(np.argmax(probs_cal))
    else:
        probs = probs_cal = None
        cls_i = None
        g = np.array([0])
    return {
        "status": "experimental",
        "path_basis": ("截面超额（水平按随机游走）" if neutral else "绝对收益（未扣市场）"),
        "path_basis_note": ("紫线 = 当前价 × exp(模型预测的截面超额)：水平不假装可预测，"
                            "只表达个股相对全市场的强弱路径" if neutral else
                            "紫线 = 当前价 × exp(预测的绝对累计收益)"),
        "engine": ENGINE_VERSION,
        "period": td.period,
        "horizon": int(H),
        "as_of": d.dates[i],
        "as_of_index": i,
        "future_dates": _future_dates(td, i, H),
        "symbol": code,
        "name": d.names[j],
        "current_price": round(p0, 2),
        # 趋势状态：cls_i 为 None 时表示"该时点没有可用的因果分类器"，不编造
        "trend_state": CLS_NAMES[cls_i] if cls_i is not None else None,
        "state_proba": ({CLS_NAMES[k]: round(float(probs_cal[k]), 3) for k in (0, 1, 2)}
                        if probs_cal is not None else None),
        "state_proba_raw": ({CLS_NAMES[k]: round(float(probs[k]), 3) for k in (0, 1, 2)}
                            if probs is not None else None),
        "cls_basis": cls_basis,            # 这次用的是折分类器还是全量（因果性一眼可见）
        "path_basis_source": path_basis,   # 路径节点用的是哪套模型
        "primary_path": "sim",             # 页面主路径一律是 sim.medoid（继承已退出生成）
        "calibration": ({"method": "temp+prior（全局；分组标定经验证不稳定，未启用）",
                         "regime": int(g[0]),
                         "groups_fitted": len(cal_all.get("groups") or {}),
                         "T": cal_params["global"][0], "lam": cal_params["global"][1]}
                        if probs_cal is not None else None),
        "path": path,
        "nodes": [int(k) for k in nodes],
        "validation": validation_summary(td.period, H),
        "stage": stage,
        "mtf": mtf,
        "roll": roll,                 # 滚动继承：继承路径 + 新预测 + 融合结果 + 权重来源
                   # 多周期联动：短/中/长三个回看窗口的状态与一致性
               # 趋势阶段（规则判定）+ 结构摘要
        "sim": sim,                    # 逐期模拟：medoid 代表性情景 + 6 条情景 + 纯骨架
        "rank_pct": rank_pct,                 # 模式 A：相对强弱分位（0~100，右轴）
        "cond_scenarios": cond_scen,          # 模式 B：市场强/中/弱 三种条件价格情景
        "cond_note": (cond_meta or {}).get("note"),
        "market": mkt_stat,
        "band": band,                      # 只有通过验收的档位才下发浅紫带
        "band_basis": band_basis,          # 浅紫带的计算口径（统一走 path_band）
        "band_status": band_info,
        "trained_at": time.strftime("%Y-%m-%d", time.localtime(b.get("trained_at", 0))),
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default="sz300979")
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=13)
    ap.add_argument("--build", action="store_true", help="只为这个档位构建模型缓存（不预测）")
    a = ap.parse_args()
    if a.build:
        import time as _t
        td = TrendData(a.period)
        t0 = _t.time()
        b = build_cache(td, H=a.H, verbose=True)
        print(f"{a.period} H={a.H} 缓存完成：{len(b['reg'])} 个节点，{_t.time()-t0:.0f}s -> {cache_path(a.period, a.H)}")
        raise SystemExit(0)
    t0 = time.time()
    td = TrendData(a.period)
    r = predict(td, a.code, H=a.H, verbose=True)
    print(json.dumps(r, ensure_ascii=False, indent=1)[:1200])
    print(f"用时 {time.time()-t0:.0f}s")
