# -*- coding: utf-8 -*-
"""V5.1：把**已通过三折验证的三个信号合成一个横截面分数**，看排序强度能不能真的变强。

动机（用户："我想要加强预测能力"）：
价格水平不可预测已被七次复现；再换模型/加数据源不会有跃变。但项目里已经攒下三块
**各自通过三折验收**的信息：
  · RS  横截面相对强弱（`L_q2` 分类概率，行业/市值中性化后更稳）
  · DUR 趋势剩余时长（S2：面板+结构 LightGBM 预测"20 期动量还能撑几期"）
  · RNG 震荡上沿拓展强度（ER 越低越"磨"，日线幅度可估）
本脚本把三者**按当日截面标准化后等权合成**，检验排序强度是否真的提升：

主判据（**预测强度**，不是产品口径）：
  1. **RankIC**（分数与未来 H 期超额收益的截面秩相关）：合成 > 最好的单一分量的 **最大值**；
  2. **多空价差**（最强 10% − 最弱 10%）：合成 > 最好单一分量；
  3. **分组单调性**（10 档的超额收益秩相关）：合成 ≥ 各分量；
  4. 以上三条**三折都要成立**，且日期块 bootstrap 的配对差 CI 上界<0 / 下界>0（按方向）。

次判据（产品口径，供参考）：逐期路径 MAE 是否仍优于零漂移（沿用 P0/P1 口径）。

符号纪律：分量的方向**只用训练段**确定（训练段 RankIC 的符号），测试段不碰。
"""
import argparse
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "web")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import warnings  # noqa: E402
warnings.filterwarnings("ignore")

from trend.data import TrendData  # noqa: E402
from trend.path_predict import load_or_build_panel, PANEL_H  # noqa: E402
from trend.dir_research import build_labels, rank_transform  # noqa: E402
from trend.upside import struct_features  # noqa: E402
from trend.validate import fit_predict  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from prediction_v2.experiments.model_benchmark import _rank_ic  # noqa: E402
from eval_xs_path_v42 import (_ranks_by_date, _deciles, _fit_map, _apply_map,  # noqa: E402
                              _boot_diff, _holm, _load_size, _load_industry,
                              _mkt_index, _excess_labels, _neutral_signal)
from eval_structure_v50 import build as build_struct, _lgbm_reg  # noqa: E402

CFG = [("w", 26, 3), ("d", 20, 10)]
ANCHORS = [1, 2, 3, 5, 8, 13, 20, 26]
NDEC = 10


def _zscore_by_date(v, didx):
    out = np.full(len(v), np.nan)
    for dt in np.unique(didx):
        m = didx == dt
        x = v[m]
        ok = np.isfinite(x)
        if ok.sum() >= 5:
            mu, sd = np.nanmean(x[ok]), np.nanstd(x[ok])
            if sd > 1e-9:
                out[np.flatnonzero(m)[ok]] = (x[ok] - mu) / sd
    return out


def _ic_sign(score, ret, didx):
    ic = _rank_ic(score, ret, didx)
    return (1.0 if (ic is None or ic >= 0) else -1.0), ic


def run(period="w", H=26, stride=3, seed=0, verbose=True, pg=None):
    td = TrendData(period)
    d = td.d
    P = load_or_build_panel(td, PANEL_H.get(period, H), stride, 80, verbose=False,
                            require_label=False)
    X, didx, jidx = P["X"], np.asarray(P["didx"]), np.asarray(P["jidx"])
    Xr = rank_transform(X, didx)
    y_cls = build_labels(td, didx, jidx, H)["L_q2"]
    S, _ = struct_features(d, didx, jidx, H)
    XS = np.clip(np.nan_to_num(np.column_stack([X, S]), nan=0.0, posinf=0.0, neginf=0.0),
                 -1e6, 1e6)
    Lg = np.asarray(d.Lg, dtype=np.float64)
    mkt = _mkt_index(Lg)
    anchors = [k for k in ANCHORS if k <= H]
    labs = _excess_labels(Lg, mkt, didx, jidx, anchors)
    lab_h = labs[anchors[-1]]
    size = _load_size(td, didx, jidx)
    ind = _load_industry(td)
    ind_row = ind[jidx] if ind is not None else np.zeros(len(jidx), dtype=np.int16)
    sz_row = size[didx, jidx] if size is not None else np.full(len(jidx), np.nan)
    # S2 的标签（剩余趋势时长）——就地算，避免与 `build_struct` 的面板口径/行数错位
    T = int(d.T)
    mom = np.full_like(Lg, np.nan)
    mom[20:] = Lg[20:] - Lg[:-20]
    sgn = np.sign(mom[didx, jidx])
    dur = np.full(didx.size, np.nan)
    for s in range(1, H + 1):
        idx = didx + s
        ok = (idx <= T - 1) & np.isfinite(sgn)
        v = mom[np.clip(idx, 0, T - 1), jidx]
        flip = np.abs(np.sign(v) - sgn) > 1e-9
        upd = np.isnan(dur) & (sgn != 0) & ok
        dur[upd & flip] = s
    dur[np.isnan(dur) & (sgn != 0)] = H
    dur[sgn == 0] = np.nan
    rng_strength = -S[:, 4]                                # S[:,4] = eff（效率比），越"磨"越大
    valid = (y_cls >= 0) & np.isfinite(lab_h)

    res = dict(period=period, H=H, stride=stride, folds=[], comps=None)
    for fd in _folds(td, H, folds=3, stride=stride, min_hist=max(80, 2 * H)):
        tr = (didx + H <= fd["cal_start"]) & valid
        cal = (didx >= fd["cal_start"]) & (didx < fd["start"]) & valid
        te = (didx >= fd["start"]) & (didx < fd["end"]) & valid
        if tr.sum() < 12000 or cal.sum() < 3000 or te.sum() < 2000:
            continue
        # ---- 分量 1：横截面相对强弱（三种中性化口径）----
        col = lambda p: (np.asarray(p, float)[:, 1] if np.asarray(p).ndim == 2
                         and np.asarray(p).shape[1] > 1 else np.ravel(np.asarray(p, float)))
        # 单种子
        _, p_cal = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[cal], seed=seed)
        _, p_te = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[te], seed=seed)
        pr_cal = _ranks_by_date(col(p_cal), didx[cal])
        pr_te = _ranks_by_date(col(p_te), didx[te])
        # 多种子平均（降低模型噪声；每折多用 2 个种子）
        acc_c, acc_t = pr_cal.copy(), pr_te.copy()
        for s2 in (seed + 1, seed + 2):
            _, q_cal = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[cal], seed=s2)
            _, q_te = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[te], seed=s2)
            acc_c = acc_c + _ranks_by_date(col(q_cal), didx[cal])
            acc_t = acc_t + _ranks_by_date(col(q_te), didx[te])
        pr_cal_m, pr_te_m = acc_c / 3.0, acc_t / 3.0
        n_ind_cal = _neutral_signal(pr_cal.copy(), didx[cal], ind_row[cal], sz_row[cal], "ind")
        n_ind_te = _neutral_signal(pr_te.copy(), didx[te], ind_row[te], sz_row[te], "ind")
        # ---- 分量 2：趋势剩余时长（S2 模型，只用训练段拟合）----
        p_dur_cal = np.full(int(cal.sum()), np.nan)
        p_dur_te = np.full(int(te.sum()), np.nan)
        tr_d = tr & np.isfinite(dur)
        if tr_d.sum() >= 5000:
            p_dur_cal = np.asarray(_lgbm_reg(XS[tr_d], dur[tr_d], XS[cal], seed=seed))
            p_dur_te = np.asarray(_lgbm_reg(XS[tr_d], dur[tr_d], XS[te], seed=seed))
        # ---- 分量 3：震荡强度（ER 越低越磨）----
        rng_cal = rng_strength[cal]
        rng_te = rng_strength[te]
        # ---- 组装 ----
        comps_cal = {
            "RS_raw": pr_cal,
            "RS_ind": n_ind_cal,
            "DUR": _zscore_by_date(p_dur_cal, didx[cal]),
            "RNG": _zscore_by_date(rng_cal, didx[cal]),
        }
        comps_te = {
            "RS_raw": pr_te,
            "RS_ind": n_ind_te,
            "DUR": _zscore_by_date(p_dur_te, didx[te]),
            "RNG": _zscore_by_date(rng_te, didx[te]),
        }
        # 多种子平均版（只对主线信号做；中性化同样只在测试段前定口径）
        n_ind_cal_m = _neutral_signal(pr_cal_m.copy(), didx[cal], ind_row[cal], sz_row[cal], "ind")
        n_ind_te_m = _neutral_signal(pr_te_m.copy(), didx[te], ind_row[te], sz_row[te], "ind")
        comps_cal["RS_ind_m"] = n_ind_cal_m
        comps_te["RS_ind_m"] = n_ind_te_m
        # 方向只用训练段 RankIC 定（这里用 cal 段，仍然在测试段之前）
        signs = {}
        for k in comps_te:
            s, ic = _ic_sign(comps_cal[k], lab_h[cal], didx[cal])
            signs[k] = (float(s), float(ic) if ic is not None else float("nan"))

        # 合成：秩平均（先各自转当日百分位，再按符号取均值）
        def _combo(store, keys):
            acc, cnt = None, 0
            for k in keys:
                v = store[k]
                if not np.isfinite(v).any():
                    continue
                r = _ranks_by_date(np.where(np.isfinite(v), signs[k][0] * v, np.nan),
                                   didx[cal] if store is comps_cal else didx[te])
                r = np.where(np.isfinite(r), r, np.nan)
                acc = r if acc is None else np.nansum(np.vstack([acc, r]), axis=0)
                cnt += 1
            return acc / max(1, cnt) if acc is not None else np.full(len(next(iter(store.values()))),
                                                                    np.nan)

        keys_all = ("RS_ind", "DUR", "RNG")
        combos_cal = {"C_all": _combo(comps_cal, keys_all),
                      "C_rs_dur": _combo(comps_cal, ("RS_ind", "DUR")),
                      "C_rs_rng": _combo(comps_cal, ("RS_ind", "RNG")),
                      "C_dur_rng": _combo(comps_cal, ("DUR", "RNG"))}
        combos_te = {"C_all": _combo(comps_te, keys_all),
                     "C_rs_dur": _combo(comps_te, ("RS_ind", "DUR")),
                     "C_rs_rng": _combo(comps_te, ("RS_ind", "RNG")),
                     "C_dur_rng": _combo(comps_te, ("DUR", "RNG"))}
        # IC 加权版：权重 = 训练段 RankIC 的正部（只用测试段之前的信息）
        def _combo_ic(store, cal_store, keys):
            ws = {}
            for k in keys:
                _s, ic = signs[k]
                ws[k] = max(0.0, (ic if np.isfinite(ic) else 0.0)) if _s > 0 else 0.0
            tot = sum(ws.values())
            if tot <= 1e-9:
                return _combo(store, keys)
            acc = None
            for k in keys:
                if ws[k] <= 0:
                    continue
                v = store[k]
                r = _ranks_by_date(np.where(np.isfinite(v), v, np.nan),
                                   didx[cal] if store is cal_store else didx[te])
                r = np.where(np.isfinite(r), r * (ws[k] / tot), np.nan)
                acc = r if acc is None else np.nansum(np.vstack([acc, r]), axis=0)
            return acc
        combos_cal["C_ic"] = _combo_ic(comps_cal, comps_cal, ("RS_ind_m", "DUR", "RNG"))
        combos_te["C_ic"] = _combo_ic(comps_te, comps_cal, ("RS_ind_m", "DUR", "RNG"))

        # ---- 评估：RankIC / 多空价差 / 分组单调性 / 路径 MAE ----
        def evaluate(sc_cal, sc_te):
            ic = _rank_ic(sc_te, lab_h[te], didx[te])
            dec_cal, dec_te = _deciles(_ranks_by_date(sc_cal, didx[cal])), \
                _deciles(_ranks_by_date(sc_te, didx[te]))
            by = {}
            for g in range(NDEC):
                m = (dec_te == g) & np.isfinite(lab_h[te])
                if m.sum() >= 100:
                    by[g] = float(np.nanmean(lab_h[te][m]) * 100)
            gs = sorted(by)
            mono = None
            if len(gs) >= 5:
                mono = float(np.corrcoef(gs, [by[g] for g in gs])[0, 1])
            ls = None
            if 0 in by and 9 in by:
                ls = float(by[9] - by[0])
            # 路径 MAE（用 decile→超额均值映射，与 P0 同口径）
            mu = _fit_map(dec_cal, labs[anchors[-1]][cal])
            pred = _apply_map(dec_te, mu)
            d0 = np.abs(pred - lab_h[te]) - np.abs(lab_h[te])
            ok = np.isfinite(d0)
            lo, hi, pv = _boot_diff(didx[te][ok], d0[ok], seed=seed)
            return dict(rank_ic=(float(ic) if ic is not None else None),
                        long_short=ls, mono=mono, by_decile=by,
                        path_delta=float(np.mean(d0[ok]) * 100),
                        ci=[lo * 100, hi * 100], p=pv)

        payload = {}
        for name in comps_te:
            payload[name] = evaluate(comps_cal[name], comps_te[name])
        for name in combos_te:
            payload[name] = evaluate(combos_cal[name], combos_te[name])
        res["folds"].append(dict(idx=int(fd["idx"]), n_te=int(te.sum()),
                                 test=(str(d.dates[int(fd["start"])]),
                                       str(d.dates[int(fd["end"]) - 1])),
                                 signs={k: v for k, v in signs.items()}, res=payload))
        res["comps"] = list(comps_te)
        if verbose:
            print("\n  ── %s H=%d 折 %d（%s~%s）测试 %d"
                  % (period, H, fd["idx"], d.dates[int(fd["start"])],
                     d.dates[int(fd["end"]) - 1], te.sum()), flush=True)
            print("     方向（训练段 IC）：" + "  ".join(
                "%s %+.0f(ic %+.3f)" % (k, v[0], v[1]) for k, v in signs.items()), flush=True)
            print("     %-9s %8s %9s %8s %9s  %s"
                  % ("分数", "RankIC", "多空价差", "单调性", "路径ΔMAE", "CI"))
            for name in list(comps_te) + list(combos_te):
                v = payload[name]
                print("     %-9s %8s %9s %8s %+9.2f  [%+.2f,%+.2f] p=%.3f"
                      % (name,
                         ("%.3f" % v["rank_ic"]) if v["rank_ic"] is not None else "—",
                         ("%+.2f" % v["long_short"]) if v["long_short"] is not None else "—",
                         ("%.2f" % v["mono"]) if v["mono"] is not None else "—",
                         v["path_delta"], v["ci"][0], v["ci"][1], v["p"]), flush=True)
        if pg is not None:
            pg.tick(extra="（%s H=%d 折%d）" % (period, H, fd["idx"]))
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="")
    ap.add_argument("--H", type=int, default=0)
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfgs = [(a.period, a.H, 3 if a.period != "d" else 10)] if (a.period and a.H) else CFG
    pg = Progress(total=len(cfgs) * 3, label="进度")
    t0 = time.time()
    out = []
    for p, h, st in cfgs:
        r = run(p, h, st, pg=pg)
        if r["folds"]:
            out.append(r)
    fp = a.out or os.path.join(ROOT, "data", "trend", "combo_v51.json")
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pg.finish("合成信号跑完")

    print("\n" + "=" * 104)
    print("  V5.1 判据：合成分数的 RankIC / 多空价差 / 单调性 要**三折都不低于最好的单一分量**")
    print("=" * 104)
    for r in out:
        comp = ("RS_raw", "RS_ind", "DUR", "RNG")
        comb = ("C_all", "C_rs_dur", "C_rs_rng", "C_dur_rng")
        for c in comb:
            for metric, better in (("rank_ic", "high"), ("long_short", "high"), ("mono", "high")):
                wins, tot = 0, 0
                for f in r["folds"]:
                    best_single = max([f["res"][k][metric] for k in comp
                                       if f["res"][k][metric] is not None], default=None)
                    v = f["res"][c][metric]
                    if best_single is None or v is None:
                        continue
                    tot += 1
                    wins += 1 if v >= best_single - 1e-12 else 0
                if tot:
                    print("  %s H=%-3d %-9s %-10s 三折不低于最好单一: %d/%d"
                          % (r["period"], r["H"], c, metric, wins, tot))
        # 路径 MAE 汇总
        for name in comp + comb:
            ds = [f["res"][name]["path_delta"] for f in r["folds"]]
            print("  %s H=%-3d %-9s 路径ΔMAE 三折 %s" % (r["period"], r["H"], name,
                                                        " ".join("%+.2f" % x for x in ds)))
    print("\n结果写入 %s（用时 %s）" % (fp, fmt_sec(time.time() - t0)))


if __name__ == "__main__":
    main()
