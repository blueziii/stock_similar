# -*- coding: utf-8 -*-
"""模型对抗实验：同一份数据/特征/标签/时间切分下，比较 XGBoost / CatBoost / TCN / 集成。

**不改生产链路**：本目录只做实验，输出写 `data/trend/model_bench/`。
生产紫线仍然走 `trend/path_sim.py`；要切换必须先把本目录的结论按
`docs/dir-research-protocol.md` 的协议验收通过。

指标（每个折、每个档位都算）：
    · 方向准确率（全样本 / 高置信度+覆盖率）
    · Balanced Accuracy、Macro-F1（防止类别比例影响）
    · RankIC（同日截面预测值与真实收益的秩相关，衡量"相对强弱"能力）
    · 分市场环境准确率（牛/熊/震荡 × 高/低波动）

切分：按唯一交易日扩展窗口，训练只用 `didx + H <= 折起点`（H 期 purge），
第 1 段标定（选置信度阈值/集成权重），其后各段测试。

用法：
    python -m prediction_v2.experiments.model_benchmark --period w --H 13 \
        --models xgb,cat --folds 3 --stride 4
"""
import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData  # noqa: E402
from trend.path_predict import load_or_build_panel  # noqa: E402
from trend.dir_research import build_labels, rank_transform  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend", "model_bench")
COVS = (0.05, 0.10, 0.20, 0.30, 0.50, 0.70, 1.00)


def _predict_more(mdl, Xte, n_class):
    """用已训练的模型再预测另一批（避免为了拿标定段预测而重复训练一次）。"""
    pr = np.asarray(mdl.predict_proba(Xte), dtype=float)
    if pr.shape[1] != n_class:
        full = np.zeros((len(Xte), n_class))
        for ci, cls in enumerate(np.asarray(getattr(mdl, "classes_", [])).astype(int)):
            if 0 <= cls < n_class:
                full[:, cls] = pr[:, ci]
        pr = full
    return pr


def _simplex(k, grid):
    """k 个权重、和为 1、步长 grid 的全部组合（k<=3 时组合数很小）。"""
    if k == 1:
        yield (1.0,)
        return
    for ws in __import__("itertools").product(grid, repeat=k - 1):
        rest = 1.0 - sum(ws)
        if rest < -1e-9:
            continue
        if abs(round(rest / grid[1]) * grid[1] - rest) > 1e-6:
            continue
        yield tuple(round(x, 3) for x in ws) + (round(max(rest, 0.0), 3),)


def _folds(td, H, folds=3, stride=4, min_hist=80):
    ud = np.unique(np.arange(min_hist, td.T - H - 1))[::stride]
    if len(ud) < (folds + 2) * 5:
        return []
    cuts = np.array_split(ud, folds + 2)
    return [dict(idx=b - 1, cal_start=int(cuts[1][0]), start=int(cuts[b][0]),
                 end=int(cuts[b + 1][0]) if b < folds + 1 else int(td.T))
            for b in range(2, folds + 2)]


def _rank_ic(pred, y, didx):
    """同日截面 RankIC：预测值与该折真实收益的 Spearman 相关，按日算再平均。"""
    vals = []
    for dt in np.unique(didx):
        m = (didx == dt) & np.isfinite(pred) & np.isfinite(y)
        if m.sum() < 50:
            continue
        a, b = pred[m], y[m]
        ra = np.argsort(np.argsort(a)).astype(float)
        rb = np.argsort(np.argsort(b)).astype(float)
        sa, sb = ra.std(), rb.std()
        if sa <= 0 or sb <= 0:
            continue
        vals.append(float(np.mean((ra - ra.mean()) * (rb - rb.mean())) / (sa * sb)))
    return float(np.mean(vals)) if vals else None


def _regime(td, didx):
    mkt = getattr(td.p2, "mkt_lg", None)
    if mkt is None:
        return {}
    uniq = np.unique(didx)
    r = np.diff(mkt)
    mom = {int(dt): (float(mkt[int(dt)] - mkt[max(0, int(dt) - 20)]) if int(dt) >= 60 else np.nan)
           for dt in uniq}
    vol = {int(dt): (float(np.nanstd(r[max(0, int(dt) - 60):int(dt)])) if int(dt) >= 60 else np.nan)
           for dt in uniq}
    mv = np.array([v for v in mom.values() if np.isfinite(v)])
    vv = np.array([v for v in vol.values() if np.isfinite(v)])
    if mv.size < 6 or vv.size < 6:
        return {}
    t1, t2 = np.quantile(mv, [1 / 3, 2 / 3])
    vmed = float(np.median(vv))
    out = {}
    for dt in uniq:
        i = int(dt)
        m, v = mom[i], vol[i]
        tm = "震荡" if not np.isfinite(m) else ("牛" if m > t2 else ("熊" if m < t1 else "震荡"))
        tv = "未知" if not np.isfinite(v) else ("高波动" if v > vmed else "低波动")
        out[i] = (tm, tv)
    return out


def _metrics(p, y, didx, up, extra_pred=None):
    """p: (n,k) 概率；返回一组验收指标。"""
    pred = p.argmax(axis=1)
    conf = p.max(axis=1)
    ok = np.isfinite(conf) & (y >= 0)
    if ok.sum() < 500:
        return None
    correct = pred == y
    acc = float(np.mean(correct[ok]))
    cls, cnt = np.unique(y[ok], return_counts=True)
    base = float(np.max(cnt) / cnt.sum())
    # Balanced accuracy / Macro-F1
    recs, f1s = [], []
    for c in cls:
        m = ok & (y == c)
        if m.sum() == 0:
            continue
        recs.append(float(np.mean(pred[m] == c)))
        tp = float(np.sum((pred[m] == c)))
        prec = tp / max(1, np.sum(pred[ok] == c))
        f1s.append(0.0 if tp == 0 else 2 * prec * recs[-1] / max(1e-9, prec + recs[-1]))
    bal = float(np.mean(recs)) if recs else None
    f1 = float(np.mean(f1s)) if f1s else None
    curve = {}
    order = np.argsort(-np.where(ok, conf, -np.inf))
    for c in COVS:
        k = max(1, int(round(ok.sum() * c)))
        curve[f"{int(round(c * 100))}%"] = round(float(np.mean(correct[order[:k]])) * 100, 1)
    ic = _rank_ic(extra_pred if extra_pred is not None else (p[:, up] - p[:, 0]), y, didx)
    return dict(acc=round(acc * 100, 1), base=round(base * 100, 1),
                edge=round((acc - base) * 100, 1),
                bal_acc=None if bal is None else round(bal * 100, 1),
                macro_f1=None if f1 is None else round(f1, 3),
                rank_ic=None if ic is None else round(ic, 4),
                curve=curve, n=int(ok.sum()))


def get_model(name, kind="clf", n_class=2, seed=0, epochs=6, L=12):
    name = name.lower()
    if name == "xgb":
        from prediction_v2.models.xgb_model import make_xgb
        return _wrap(lambda: make_xgb(seed, kind), "xgb", kind)
    if name == "lgbm":
        from prediction_v2.models.xgb_model import make_lgbm
        return _wrap(lambda: make_lgbm(seed, kind), "lgbm", kind)
    if name == "cat":
        from prediction_v2.models.catboost_model import CatBoostWrap
        return CatBoostWrap(kind, seed, n_class)
    if name == "tcn":
        from prediction_v2.models.tcn_model import TCNWrap
        return TCNWrap(kind, n_class, seed, L=int(L), epochs=int(epochs), ch=64, batch=2048)
    raise ValueError(f"未知模型 {name}")


def _wrap(maker, name, kind):
    from prediction_v2.models.base import SkModel
    return SkModel(lambda s=0: maker(), name, kind)


def run(period="w", H=13, models=("xgb", "cat"), folds=3, stride=4, label="L_q2",
        feat="F42r", seed=0, save=True, epochs=6, L=12):
    t0 = time.time()
    td = TrendData(period)
    P = load_or_build_panel(td, H, stride, 80, verbose=False, require_label=False)
    X, didx, jidx = P["X"], P["didx"], P["jidx"]
    if feat == "F42r":
        X = rank_transform(X, didx)
    labs = build_labels(td, didx, jidx, H)
    y = labs[label]
    up = 1 if label == "L_q2" else 2
    n_class = 2 if label == "L_q2" else 3
    ret = labs["_R_ex"]
    reg = _regime(td, didx)
    print(f"[对抗实验] {period} H={H} 标签={label} 特征={feat} 模型={','.join(models)} "
          f"折={folds} stride={stride} 面板 {len(didx):,} 行", flush=True)

    rows = []
    for fd in _folds(td, H, folds=folds, stride=stride):
        tr = (didx + H <= fd["cal_start"]) & (y >= 0)
        cal = (didx >= fd["cal_start"]) & (didx < fd["start"]) & (y >= 0)
        te = (didx >= fd["start"]) & (didx < fd["end"]) & (y >= 0)
        # 阈值放宽到 1.2 万行：L_q2 丢掉中间 40% 的样本后，H=26 的长档位训练集只剩 ~1.9 万，
        # 原来卡 2 万会把**整个 H=26 静默跳过**（日志里只剩"没有可用结果"，很容易误读成"没效果"）。
        if tr.sum() < 12000 or te.sum() < 3000:
            continue
        preds, cal_preds = {}, {}
        for name in models:
            m = get_model(name, "clf", n_class, seed, epochs=epochs, L=L)
            try:
                if hasattr(m, "set_index"):          # TCN 这类需要因果序列的模型
                    m.set_index(didx, jidx)
                    _, p = m.fit_rows(X, y, np.flatnonzero(tr), np.flatnonzero(cal),
                                      np.flatnonzero(te))
                    pc = m.predict_rows(np.flatnonzero(cal))
                else:
                    mdl, pc = m.fit_predict(X[tr], y[tr], X[cal])
                    p = _predict_more(mdl, X[te], n_class)
            except Exception as e:
                print(f"  {name} 拟合失败：{e!r}")
                continue
            preds[name] = np.asarray(p, dtype=float)
            cal_preds[name] = np.asarray(pc, dtype=float)

        # ---- 集成：权重**只在标定段上选**，测试段不参与（用户明确要求）----
        if len(preds) >= 2 and len(cal) > 500:
            keys = list(preds.keys())
            yc = y[cal]
            best_w, best_acc = None, -1.0
            grid = np.arange(0, 1.01, 0.1)
            for ws in _simplex(len(keys), grid):
                pcm = sum(w * cal_preds[k] for w, k in zip(ws, keys))
                aa = float(np.mean(pcm.argmax(1) == yc))
                if aa > best_acc + 1e-12:
                    best_acc, best_w = aa, ws
            preds["ens_eq"] = np.mean([preds[k] for k in keys], axis=0)
            cal_preds["ens_eq"] = np.mean([cal_preds[k] for k in keys], axis=0)
            if best_w is not None:
                preds["ens_w"] = sum(w * preds[k] for w, k in zip(best_w, keys))
                cal_preds["ens_w"] = sum(w * cal_preds[k] for w, k in zip(best_w, keys))
                print(f"   集成权重（标定段 acc {best_acc*100:.1f}%）："
                      + "  ".join(f"{k}={w:.1f}" for k, w in zip(keys, best_w)), flush=True)
        for name, p in preds.items():
            mt = _metrics(p, y[te], didx[te], up, extra_pred=p[:, up] - p[:, 0])
            if mt is None:
                continue
            by = {}
            for dt in np.unique(didx[te]):
                mm = (didx[te] == dt) & np.isfinite(y[te])
                if mm.sum() < 100:
                    continue
                for tg in reg.get(int(dt), ("未知", "未知")):
                    d = by.setdefault(tg, [0, 0])
                    d[0] += int((p.argmax(1)[mm] == y[te][mm]).sum())
                    d[1] += int(mm.sum())
            by = {k: round(v[0] / v[1] * 100, 1) for k, v in by.items() if v[1] >= 2000}
            rows.append(dict(model=name, fold=fd["idx"], **mt, by_regime=by, n_train=int(tr.sum())))
            print(f"  折{fd['idx']} {name:<5} acc {mt['acc']:>5.1f}% (基线 {mt['base']:.1f}, "
                  f"净增 {mt['edge']:+.1f}pp) balAcc {mt['bal_acc']} macroF1 {mt['macro_f1']} "
                  f"RankIC {mt['rank_ic']}  30%@{mt['curve']['30%']}%", flush=True)
    if not rows:
        print("没有可用结果")
        return None
    print(f"\n{'='*18} 汇总 {'='*18}")
    print(f"  {'模型':<8}{'折数':>4}{'acc均值':>9}{'净增':>8}{'balAcc':>8}{'macroF1':>9}{'RankIC':>9}")
    summ = {}
    for name in list(models) + ["ens_eq", "ens_w"]:
        rs = [r for r in rows if r["model"] == name]
        if not rs:
            continue
        s = dict(n_folds=len(rs),
                 acc=round(float(np.mean([r["acc"] for r in rs])), 1),
                 edge=round(float(np.mean([r["edge"] for r in rs])), 1),
                 bal_acc=round(float(np.mean([r["bal_acc"] for r in rs])), 1),
                 macro_f1=round(float(np.mean([r["macro_f1"] for r in rs])), 3),
                 rank_ic=round(float(np.mean([r["rank_ic"] for r in rs if r["rank_ic"] is not None])), 4)
                 if any(r["rank_ic"] is not None for r in rs) else None,
                 folds=rs)
        summ[name] = s
        print(f"  {name:<8}{s['n_folds']:>4}{s['acc']:>8.1f}%{s['edge']:>+7.1f}pp"
              f"{s['bal_acc']:>8.1f}{s['macro_f1']:>9.3f}{str(s['rank_ic']):>9}")
    res = dict(period=period, H=H, label=label, features=feat, stride=stride, folds=folds,
               seed=seed, summary=summ, rows=rows,
               produced_at=time.strftime("%Y-%m-%d %H:%M"))
    if save:
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, f"bench_{period}_H{H}_{'_'.join(models)}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"\n已写入 {fp}")
    print(f"用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=13)
    ap.add_argument("--models", default="xgb,cat")
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--label", default="L_q2")
    ap.add_argument("--feat", default="F42r")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--L", type=int, default=12)
    a = ap.parse_args()
    run(a.period, a.H, tuple(x.strip() for x in a.models.split(",")), a.folds, a.stride,
        a.label, a.feat, epochs=a.epochs, L=a.L)
