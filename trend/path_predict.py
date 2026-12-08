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
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData, FEATURE_ORDER  # noqa: E402
from trend.path_model import nodes_for, make_regressor, predict_path  # noqa: E402
from trend.model import make_model  # noqa: E402
from trend.events import get_book  # noqa: E402
from trend import ENGINE_VERSION  # noqa: E402

CACHE_DIR = os.path.join(ROOT, "data", "trend")
_VAL = {}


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
    """读路径模型的样本外验收结果（path_validate 落盘的 JSON），给页面用的摘要。"""
    key = (period, H)
    if key in _VAL:
        return _VAL[key]
    import json as _json
    fp = os.path.join(CACHE_DIR, f"path_validate_{period}_H{H}.json")
    out = {}
    if os.path.exists(fp):
        try:
            d = _json.load(open(fp, encoding="utf-8"))
            nodes = d.get("nodes") or []
            kmax = max(nodes) if nodes else None
            ics, ts, sk = [], [], []
            for f in d.get("folds", []):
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
                           span=[d["folds"][0]["test_dates"], d["folds"][-1]["test_dates"]])
        except Exception:
            out = {}
    _VAL[key] = out
    return out
CLS_NAMES = {0: "下跌", 1: "震荡", 2: "上涨"}


def cache_path(period, H):
    return os.path.join(CACHE_DIR, f"path_cache_{period}_{H}.pkl")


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


def build_cache(td, H=13, seed=0, n_jobs=6, verbose=True):
    """用全部"标签已成熟"的样本训练路径回归 + 状态分类，存盘。"""
    d = td.d
    P = td.panel(H=H, stride=3)
    X, didx, jidx = P["X"], P["didx"], P["jidx"]
    ok_tr = didx + H <= td.T - 1
    Xtr = X[ok_tr]
    reg = {}
    for k in nodes_for(H):
        y = np.full(len(didx), np.nan)
        ok = didx + k < td.T
        idx = didx[ok] + k
        y[ok] = d.Lg[idx, jidx[ok]] - d.Lg[didx[ok], jidx[ok]]
        sel = ok_tr & np.isfinite(y)
        if sel.sum() < 5000:
            continue
        m = make_regressor(seed=seed, n_jobs=n_jobs)
        m.fit(X[sel], y[sel])
        reg[int(k)] = m
        if verbose:
            print(f"  节点 {k}: {int(sel.sum())} 行", flush=True)
    ycls = P["y"][ok_tr]
    cls = make_model("lgbm", seed=seed, n_jobs=n_jobs)
    cls.fit(Xtr, ycls)
    prior = np.bincount(ycls, minlength=3) / max(1, len(ycls))
    os.makedirs(CACHE_DIR, exist_ok=True)
    import joblib
    joblib.dump(dict(reg=reg, cls=cls, prior=prior, H=H, period=td.period,
                     n_train=len(Xtr),
                     trained_at=time.time(),
                     version=ENGINE_VERSION), cache_path(td.period, H))
    return dict(reg=reg, cls=cls, prior=prior)


def get_cache(td, H=13, max_age_days=7, verbose=False):
    fp = cache_path(td.period, H)
    if os.path.exists(fp):
        try:
            import joblib
            b = joblib.load(fp)
            if time.time() - b.get("trained_at", 0) < max_age_days * 86400:
                return b
        except Exception:
            pass
    if verbose:
        print("构建路径模型缓存…", flush=True)
    return build_cache(td, H=H, verbose=verbose)


def predict(td, code, as_of_index=None, H=13, cal=None, verbose=False):
    """返回报告用的路径结构（价格 + 节点 + 趋势状态 + 概率）。"""
    d = td.d
    j = int(d.idx[code])
    ok = np.where(np.isfinite(d.Lg[:, j]))[0]
    i = int(ok[-1] if as_of_index is None else min(int(as_of_index), ok[-1]))
    b = get_cache(td, H=H, verbose=verbose)
    x = features_row(td, i, code)
    nodes = sorted(b["reg"].keys())
    rs = predict_path(b["reg"], x)
    p0 = float(np.exp(d.Lg[i, j]))
    path = [{"step": 0, "price": round(p0, 2), "ret": 0.0}]
    for k in nodes:
        path.append({"step": int(k), "price": round(p0 * float(np.exp(rs[k])), 2),
                     "ret": round(float(np.expm1(rs[k]) * 100), 2)})
    probs = b["cls"].predict_proba(x.reshape(1, -1))[0]
    # 概率校准（V2.5.1：向训练先验收缩 + 温度），参数取自 calib 的默认经验值
    pr = b.get("prior")
    prior = np.asarray(pr if pr is not None else [1 / 3, 1 / 3, 1 / 3], dtype=float)
    probs_cal = 0.5 * probs + 0.5 * prior        # λ=0.5 保守收缩（未逐段标定时不放大自信）
    cls_i = int(np.argmax(probs_cal))
    return {
        "status": "experimental",
        "engine": ENGINE_VERSION,
        "period": td.period,
        "horizon": int(H),
        "as_of": d.dates[i],
        "as_of_index": i,
        "symbol": code,
        "name": d.names[j],
        "current_price": round(p0, 2),
        "trend_state": CLS_NAMES[cls_i],
        "state_proba": {CLS_NAMES[k]: round(float(probs_cal[k]), 3) for k in (0, 1, 2)},
        "state_proba_raw": {CLS_NAMES[k]: round(float(probs[k]), 3) for k in (0, 1, 2)},
        "path": path,
        "nodes": [int(k) for k in nodes],
        "validation": validation_summary(td.period, H),
        "trained_at": time.strftime("%Y-%m-%d", time.localtime(b.get("trained_at", 0))),
    }


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--code", default="sz300979")
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=13)
    a = ap.parse_args()
    t0 = time.time()
    td = TrendData(a.period)
    r = predict(td, a.code, H=a.H, verbose=True)
    print(json.dumps(r, ensure_ascii=False, indent=1)[:1200])
    print(f"用时 {time.time()-t0:.0f}s")
