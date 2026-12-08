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

# ---- 回滚开关（环境变量，默认全开；出问题逐项关掉即可）----
#   TREND_PATH_NEUTRAL=0  → 紫线改回"绝对收益"目标（旧版行为）
#   TREND_PATH_SCEN=0     → 不画残差情景轨迹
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


_SCEN = {}
_XSEC = {}          # (period,H,date) → 全市场各节点分数矩阵，供"相对强弱分位"用


def _xsec_scores(td, i, b, nodes, verbose=False):
    """给定日期，算出**全市场**每只股票在每个节点的模型分数（截面分位要用到）。"""
    key = (td.period, b.get("H"), str(td.d.dates[i]))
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
    for ci_, k in enumerate(nodes):
        mdl = b["reg"].get(int(k))
        if mdl is not None:
            scores[ci_] = mdl.predict(Xall)
    _XSEC[key] = (scores, Xall)
    return _XSEC[key]


def rank_percentile(td, i, b, nodes, code):
    """目标股票在每个节点的**截面分位**（0~100，越高=预计相对越强）。"""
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
    """条件价格情景：给定三种大盘假设（强/中/弱），个股超额叠加假设的市场漂移。

    市场漂移 = ±1σ_m·√k（σ_m 用 as_of 之前 20 期市场波动），**这是假设，不是预测**。
    """
    try:
        m = np.asarray(td.p2.mkt_lg, dtype=float)
        lo = max(0, i - 20)
        sig = float(np.nanstd(np.diff(m[lo:i + 1]))) if i - lo > 5 else 0.0
    except Exception:
        sig = 0.0
    out = []
    for name, mult in (("市场偏强", 1.0), ("市场中性", 0.0), ("市场偏弱", -1.0)):
        path = [{"step": 0, "price": round(p0, 2)}]
        for k in nodes:
            drift = mult * sig * np.sqrt(int(k))
            path.append({"step": int(k), "price": round(p0 * float(np.exp(rs[k] + drift)), 2)})
        out.append({"name": name, "sigma_mult": mult,
                    "market_drift_pct": round(float(np.expm1(mult * sig * np.sqrt(max(nodes)))) * 100, 1),
                    "path": path})
    return out, dict(sigma_per_period=round(sig * 100, 2),
                     note="三条线是「假设大盘强/中/弱」下的条件情景，不是模型对大盘的预测，也不是概率")


def scenarios(period, H, code, as_of, nodes, p0, n_show=6):
    """从残差块重抽样里抽若干条情景，叠到中位路径上（条件情景，不是概率区间）。"""
    import json as _json
    import hashlib
    key = (period, H)
    if key not in _SCEN:
        fp = os.path.join(CACHE_DIR, f"path_scen_{period}_H{H}.json")
        try:
            _SCEN[key] = _json.load(open(fp, encoding="utf-8")) if os.path.exists(fp) else None
        except Exception:
            _SCEN[key] = None
    obj = _SCEN[key]
    if not obj:
        return None, None
    devs = obj.get("deviations") or []
    if not devs:
        return None, None
    seed = int(hashlib.md5(f"{code}|{as_of}".encode()).hexdigest()[:8], 16)
    rng = np.random.default_rng(seed)
    pick = rng.choice(len(devs), size=min(n_show, len(devs)), replace=False)
    out = []
    for pi in pick:
        drow = devs[int(pi)]
        path = [{"step": 0, "price": round(p0, 2)}]
        for i, k in enumerate(nodes):
            dv = float(drow[i]) if i < len(drow) else 0.0
            path.append({"step": int(k), "price": round(p0 * float(np.exp(0.0 + dv)), 2)})
        out.append(path)
    return out, dict(n_scen=obj.get("n_scen"), block=obj.get("block"),
                     span=obj.get("span"),
                     note="残差连续时间块重抽样得到的情景，不是概率区间、不是模型对未来的预测")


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
    fp = os.path.join(CACHE_DIR, f"path_neutral_{period}_H{H}_raw.json")
    neutral_file = os.path.exists(fp)
    if not neutral_file:
        fp = os.path.join(CACHE_DIR, f"path_validate_{period}_H{H}.json")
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
    """行情数据指纹：用底层缓存文件的大小+修改时间（与日期显示格式无关）。

    早期版本用"末日期"当指纹，导致周线标签从 2026W49 改成 2026-12-04 时全量缓存误判过期。
    """
    d = td.d
    fp = os.path.join(ROOT, "data", f"cache_{td.period}.npz")
    try:
        st = os.stat(fp)
        return f"npz:{st.st_size}:{int(st.st_mtime)}:{int(d.T)}x{int(d.N)}"
    except OSError:
        return f"?|{int(d.T)}x{int(d.N)}|{len(FEATURE_ORDER)}"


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


def _panel_sig(period, H, stride, min_hist, dsig=""):
    """面板缓存的指纹：周期/目标/步长/特征集/事件文件大小与时间。"""
    import hashlib
    ev = []
    for fp in sorted(glob.glob(os.path.join(ROOT, "data", "events", "*.jsonl"))):
        try:
            st = os.stat(fp)
            ev.append(f"{os.path.basename(fp)}:{st.st_size}:{int(st.st_mtime)}")
        except OSError:
            pass
    key = "|".join([period, str(H), str(stride), str(min_hist), dsig,
                    ",".join(FEATURE_ORDER), ";".join(ev)])
    return hashlib.md5(key.encode("utf-8")).hexdigest()[:12]


def load_or_build_panel(td, H, stride, min_hist, verbose=False):
    """面板落盘缓存：特征工程要 18s 左右，重复构建没必要。"""
    sig = _panel_sig(td.period, H, stride, min_hist, data_sig(td))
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
    P = td.panel(H=H, stride=stride, min_hist=min_hist)
    try:
        os.makedirs(CACHE_DIR, exist_ok=True)
        np.savez(fp, X=P["X"], y=P["y"], dates=P["dates"], didx=P["didx"], jidx=P["jidx"],
                 codes=P["codes"], features=np.array(P["features"]),
                 groups=np.array(P["groups"], dtype=object))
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
    """把"最后一根 K 线的标签"往后推 k 期，得到预测节点的日期（未来没有真实 K 线）。"""
    import datetime
    lab = str(last_label)
    try:
        if "W" in lab:                                    # 旧缓存里的周标签 2026W49
            y, w = lab.split("W")
            d0 = datetime.date.fromisocalendar(int(y), int(w), 5)
            return (d0 + datetime.timedelta(days=7 * int(k))).isoformat()
        if len(lab) >= 10 and lab[4] == "-" and lab[7] == "-":   # 周线/日线都是 ISO 日期
            d0 = datetime.date.fromisoformat(lab[:10])
            step = 7 if period == "w" else None
            days = 7 * int(k) if step else round(1.45 * int(k))
            return (d0 + datetime.timedelta(days=days)).isoformat()
        if len(lab) == 7:                                 # 月线 2026-12
            y, m = int(lab[:4]), int(lab[5:7])
            m2 = m + int(k)
            y += (m2 - 1) // 12
            m2 = (m2 - 1) % 12 + 1
            return f"{y}-{m2:02d}"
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


def build_cache(td, H=13, seed=0, n_jobs=6, verbose=True, stride=None, dense=True,
                neutral=None):
    """stride 默认按周期取：周线 3、日线 10、月线 1（日线按 3 会生成 300 万行，没必要）。"""
    """用全部"标签已成熟"的样本训练路径回归 + 状态分类，并固化分组概率标定，存盘。"""
    if neutral is None:
        neutral = _sw("TREND_PATH_NEUTRAL")
    d = td.d
    if stride is None:
        stride = {"d": 10, "w": 3, "m": 1}.get(td.period, 3)
    mh = min(80, max(40, H))
    P = load_or_build_panel(td, H, stride, mh, verbose=verbose)
    X, didx, jidx = P["X"], P["didx"], P["jidx"]
    ok_tr = didx + H <= td.T - 1
    # 训练段内部切出末尾 20% 时点做概率校准（标签同样成熟）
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
    ycls = P["y"][ok_tr]
    # ---- 分组概率标定（temp+prior，按市场 20 期动量分 5 档）----
    col_mom = FEATURE_ORDER.index("mkt_mom20")
    prior = np.bincount(P["y"][fit_mask], minlength=3) / max(1, fit_mask.sum())
    edges = regime_edges(X[fit_mask][:, col_mom])
    cal_params = {"global": [1.0, 0.5], "groups": {}}
    try:
        cls_fit = make_model("lgbm", seed=seed, n_jobs=n_jobs)
        cls_fit.fit(X[fit_mask], P["y"][fit_mask])
        p_cal = cls_fit.predict_proba(X[cal_mask])
        g_cal = regime_of(X[cal_mask][:, col_mom], edges)
        cal_params = fit_grouped(p_cal, P["y"][cal_mask], g_cal, prior)
        if verbose:
            print(f"  标定：全局 T={cal_params['global'][0]:.2f} λ={cal_params['global'][1]:.2f}，"
                  f"分组 {len(cal_params['groups'])} 个", flush=True)
    except Exception as e:
        if verbose:
            print("  标定失败，退回默认 λ=0.5：", e)
    # 直接用拟合段上的那个分类器：cal 段对它是纯样本外，标定不脏；省掉一次全量训练
    cls = locals().get("cls_fit")
    if cls is None:
        cls = make_model("lgbm", seed=seed, n_jobs=n_jobs)
        cls.fit(Xtr, ycls)
    os.makedirs(CACHE_DIR, exist_ok=True)
    import joblib
    joblib.dump(dict(reg=reg, cls=cls, prior=prior, H=H, period=td.period,
                     features=list(FEATURE_ORDER), dense=bool(dense), neutral=bool(neutral),
                     cal=cal_params, cal_edges=[float(v) for v in edges],
                     cal_col=int(col_mom),
                     n_train=len(Xtr),
                     trained_at=time.time(),
                     sig=data_sig(td), esig=events_sig(),
                     version=ENGINE_VERSION), cache_path(td.period, H))
    return dict(reg=reg, cls=cls, prior=prior)


def get_cache(td, H=13, max_age_days=7, verbose=False, dense=True, neutral=None):
    if neutral is None:
        neutral = _sw("TREND_PATH_NEUTRAL")
    """取模型缓存；特征清单/列数不一致（代码改过特征集）或过期就重建。"""
    fp = cache_path(td.period, H)
    if os.path.exists(fp):
        try:
            import joblib
            b = joblib.load(fp)
            fresh = time.time() - b.get("trained_at", 0) < max_age_days * 86400
            same_data = b.get("sig") == data_sig(td)          # 行情更新过 → 过期
            same_ev = b.get("esig") == events_sig()           # 事件文件更新过 → 过期
            same_feats = list(b.get("features") or []) == list(FEATURE_ORDER)
            same_mode = bool(b.get("dense", False)) == bool(dense)
            same_basis = bool(b.get("neutral", False)) == bool(neutral)
            ncol_ok = all(getattr(m, "n_features_in_", len(FEATURE_ORDER)) == len(FEATURE_ORDER)
                          for m in (b.get("reg") or {}).values())
            if fresh and same_data and same_ev and same_feats and ncol_ok and same_mode and same_basis:
                return b
            if verbose:
                why = ("特征集变了" if not same_feats or not ncol_ok
                       else "节点密度变了" if not same_mode
                       else "训练口径变了" if not same_basis else "缓存过期")
                print(f"缓存 {os.path.basename(fp)} {why}，重建", flush=True)
        except Exception:
            pass
    if verbose:
        print("构建路径模型缓存…", flush=True)
    return build_cache(td, H=H, verbose=verbose, dense=dense, neutral=neutral)


def predict(td, code, as_of_index=None, H=13, cal=None, verbose=False):
    """返回报告用的路径结构（价格 + 节点 + 趋势状态 + 概率）。"""
    d = td.d
    j = int(d.idx[code])
    ok = np.where(np.isfinite(d.Lg[:, j]))[0]
    i = int(ok[-1] if as_of_index is None else min(int(as_of_index), ok[-1]))
    b = get_cache(td, H=H, verbose=verbose, dense=True)
    x = features_row(td, i, code)
    nodes = sorted(b["reg"].keys())
    rs = predict_path(b["reg"], x)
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
    if band_info.get("enabled") and band_info.get("method") == "naive_normal":
        # 已验证的正态区间：R_k ± 1.2816·σ_t·√k，σ_t 用 as_of 之前估的单期波动
        sig = float(x[FEATURE_ORDER.index("vol_state")])
        if np.isfinite(sig) and sig > 0:
            band = [{"step": 0, "lo": round(p0, 2), "hi": round(p0, 2)}]
            for k in nodes:
                half = 1.2816 * sig * np.sqrt(k)
                band.append({"step": int(k),
                             "lo": round(p0 * float(np.exp(rs[k] - half)), 2),
                             "hi": round(p0 * float(np.exp(rs[k] + half)), 2)})
    neutral = bool(b.get("neutral", False))
    mkt_stat = market_status(td.period, H)
    scen_paths, scen_meta = ((None, None) if not _sw("TREND_PATH_SCEN")
                            else scenarios(td.period, H, code, str(d.dates[i]), nodes, p0))
    stage = None
    try:
        from trend.structure import struct_feats, stage_of, STRUCT_NAMES
        j0 = int(d.idx[code])
        sel = np.array([j0])
        sf = struct_feats(td.d, i, sel)[0]
        lab = stage_of(td.d, i, sel)[0]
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
    rank_pct = rank_percentile(td, i, b, nodes, code)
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
                as_of=roll["as_of"], p0=roll["p0"], w=roll["w"], bucket=roll["bucket"],
                dev_pct=roll["dev_pct"], prev_as_of=roll["prev_as_of"],
                prev_new=[{"step": int(q["step"]), "price": float(q["price"])} for q in roll["fresh"]],
                inherited=[{"step": int(q["step"]), "price": float(q["price"])} for q in roll["inherited"]],
                final=[{"step": int(q["step"]), "price": float(q["price"])} for q in roll["final"]],
                n_final=len(roll["final"]), model_trained=str(b.get("sig") or ""),
                ts=time.strftime("%Y-%m-%d %H:%M")))
        except Exception:
            roll = None
    try:
        from trend.pred_track import log_prediction
        if sim:
            log_prediction(dict(
                ts=time.strftime("%Y-%m-%d %H:%M"), period=td.period, code=code,
                as_of=str(d.dates[i]), as_of_index=int(i), H=int(H),
                p0=float(sim.get("p0") or 0),
                path=[round(float(q["price"]), 2) for q in (sim.get("medoid") or [])],
                stage=(stage or {}).get("label") if isinstance(stage, dict) else None,
                block=sim.get("block"), pool_cond=bool(sim.get("pool_cond"))))
    except Exception:
        pass
    cond_scen, cond_meta = cond_scenarios(td, i, nodes, p0, rs)
    probs = b["cls"].predict_proba(x.reshape(1, -1))[0]
    # 概率标定：训练时固化的 temp+prior（按市场状态分组），不再用写死的 λ
    pr = b.get("prior")
    prior = np.asarray(pr if pr is not None else [1 / 3, 1 / 3, 1 / 3], dtype=float)
    cal_all = b.get("cal") or {"global": [1.0, 0.5], "groups": {}}
    # 分组标定经验证不稳定（V2.6 验收：三折里两折比全局差），所以**只用全局 temp+prior**
    cal_params = {"global": cal_all["global"], "groups": {}}
    edges = b.get("cal_edges") or []
    ci = int(b.get("cal_col", FEATURE_ORDER.index("mkt_mom20")))
    g = regime_of(np.array([x[ci]]), edges)
    probs_cal = apply_grouped(probs.reshape(1, -1), g, cal_params, prior)[0]
    cls_i = int(np.argmax(probs_cal))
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
        "trend_state": CLS_NAMES[cls_i],
        "state_proba": {CLS_NAMES[k]: round(float(probs_cal[k]), 3) for k in (0, 1, 2)},
        "state_proba_raw": {CLS_NAMES[k]: round(float(probs[k]), 3) for k in (0, 1, 2)},
        "calibration": {"method": "temp+prior（全局；分组标定经验证不稳定，未启用）",
                        "regime": int(g[0]),
                        "groups_fitted": len(cal_all.get("groups") or {}),
                        "T": cal_params["global"][0], "lam": cal_params["global"][1]},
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
        "scenarios": scen_paths,
        "scenario_note": (scen_meta or {}).get("note"),
        "band": band,                      # 只有通过验收的档位才下发浅紫带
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
