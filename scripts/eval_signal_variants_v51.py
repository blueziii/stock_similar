# -*- coding: utf-8 -*-
"""V5.1b：把"横截面信号"本身做得更强——三种定义对比。

背景：V5.1 显示**等权/IC 加权合成都不会超过单一信号**（RS_ind 最强：RankIC 0.10~0.13、
多空价差 10~12.5pp）。所以"加强预测力"只能从信号定义本身入手。这里比三种：

  A. `cls`   ：`L_q2` 分类器（最强 30% vs 最弱 30%）的概率 —— 现状基线
  B. `reg_s` ：**风险调整标签**回归：目标 = 未来 H 期超额收益 / (σ·√H)，LGBM(L2)
  C. `multi` ：**多期限集成**：H=13 / 26 / 52 三个分类器概率各自转当日百分位后取平均

三者都做**行业中性化**（已验证更稳），在同一折切分下比 RankIC / 多空价差 / 分组单调性 / 路径 ΔMAE。

预注册判据：谁要"加强"，必须**三折 RankIC 和多空价差都不低于基线 A**（不是平均更好）。

用法：
    python scripts/eval_signal_variants_v51.py
"""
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
from prediction_v2.experiments.model_benchmark import _folds, _rank_ic  # noqa: E402
from eval_xs_path_v42 import (_ranks_by_date, _deciles, _fit_map, _apply_map,  # noqa: E402
                              _boot_diff, _load_size, _load_industry, _mkt_index,
                              _excess_labels, _neutral_signal)

H = 26
STRIDE = 3
NDEC = 10
HS = (13, 26, 52)          # multi 用的三个期限


def _lgbm_reg(Xtr, ytr, Xte, seed=0):
    import lightgbm as lgb
    m = lgb.LGBMRegressor(objective="l2", n_estimators=400, learning_rate=0.05,
                          num_leaves=63, min_child_samples=500, subsample=0.8,
                          subsample_freq=1, colsample_bytree=0.8, n_jobs=6,
                          random_state=seed, deterministic=True, force_row_wise=True,
                          verbose=-1)
    m.fit(Xtr, ytr)
    return m.predict(Xte)


def main():
    td = TrendData("w")
    d = td.d
    T = int(d.T)
    Lg = np.asarray(d.Lg, dtype=np.float64)
    mkt = _mkt_index(Lg)
    size = _load_size(td, 0, 0) if False else None
    ind = _load_industry(td)

    # 面板（按各自期限）
    panels = {}
    for h in HS:
        P = load_or_build_panel(td, PANEL_H.get("w", h), STRIDE, 80, verbose=False,
                                require_label=False)
        panels[h] = dict(X=np.asarray(P["X"], dtype=np.float32),
                         didx=np.asarray(P["didx"]), jidx=np.asarray(P["jidx"]))
    P0 = panels[H]
    Xr = rank_transform(P0["X"], P0["didx"])
    y_cls = build_labels(td, P0["didx"], P0["jidx"], H)["L_q2"]
    lab = _excess_labels(Lg, mkt, P0["didx"], P0["jidx"], [H])[H]
    sig = 1.0
    # σ：用行内波动（结构里的 rv5 作代理即可，只需量级）
    S0, _ = struct_features(d, P0["didx"], P0["jidx"], H)
    rv = np.maximum(S0[:, 1], 1e-6)
    y_ris = lab / (rv * np.sqrt(H))
    size = _load_size(td, P0["didx"], P0["jidx"])
    sz_row = size[P0["didx"], P0["jidx"]] if size is not None else np.full(P0["didx"].size, np.nan)
    ind_row = ind[P0["jidx"]] if ind is not None else np.zeros(P0["jidx"].size, dtype=np.int16)
    valid = (y_cls >= 0) & np.isfinite(lab)

    out = dict(H=H, folds=[], variants=("cls", "reg_s", "multi"))
    pg = Progress(total=3, label="进度")
    for fd in _folds(td, H, folds=3, stride=STRIDE, min_hist=max(80, 2 * H)):
        tr = (P0["didx"] + H <= fd["cal_start"]) & valid
        cal = (P0["didx"] >= fd["cal_start"]) & (P0["didx"] < fd["start"]) & valid
        te = (P0["didx"] >= fd["start"]) & (P0["didx"] < fd["end"]) & valid
        if tr.sum() < 12000 or cal.sum() < 3000 or te.sum() < 2000:
            continue
        col = lambda p: (np.asarray(p, float)[:, 1] if np.asarray(p).ndim == 2
                         and np.asarray(p).shape[1] > 1 else np.ravel(np.asarray(p, float)))
        # A. 分类器
        _, pc = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[cal], seed=0)
        _, pt = fit_predict("lgbm", Xr[tr], y_cls[tr], Xr[te], seed=0)
        a_cal, a_te = _ranks_by_date(col(pc), P0["didx"][cal]), _ranks_by_date(col(pt), P0["didx"][te])
        # B. 风险调整回归
        ok_tr = tr & np.isfinite(y_ris) & (y_ris < 50) & (y_ris > -50)
        b_cal = b_te = None
        if ok_tr.sum() >= 12000:
            b_cal = _ranks_by_date(_lgbm_reg(Xr[ok_tr], y_ris[ok_tr], Xr[cal]), P0["didx"][cal])
            b_te = _ranks_by_date(_lgbm_reg(Xr[ok_tr], y_ris[ok_tr], Xr[te]), P0["didx"][te])
        # C. 多期限集成（三个期限各自的分类器，概率转当日百分位后平均）
        acc_c = acc_t = None
        for h in HS:
            Q = panels[h]
            # 把 H 期的 tr/cal/te 掩码映射到该期限的面板行上（同 (didx,jidx) 键）
            key0 = P0["didx"].astype(np.int64) * 100000 + P0["jidx"]
            keyq = Q["didx"].astype(np.int64) * 100000 + Q["jidx"]
            pos = {k: i for i, k in enumerate(keyq)}
            sel = np.array([pos.get(k, -1) for k in key0])
            has = sel >= 0
            yq = build_labels(td, Q["didx"], Q["jidx"], h)["L_q2"]
            Xq = rank_transform(Q["X"], Q["didx"])
            m_tr = np.zeros(Q["didx"].size, dtype=bool)
            m_cal = np.zeros(Q["didx"].size, dtype=bool)
            m_te = np.zeros(Q["didx"].size, dtype=bool)
            m_tr[sel[has & tr]] = True
            m_cal[sel[has & cal]] = True
            m_te[sel[has & te]] = True
            m_tr &= (yq >= 0)
            if m_tr.sum() < 8000 or m_cal.sum() < 2000 or m_te.sum() < 1500:
                continue
            _, q1 = fit_predict("lgbm", Xq[m_tr], yq[m_tr], Xq[m_cal], seed=0)
            _, q2 = fit_predict("lgbm", Xq[m_tr], yq[m_tr], Xq[m_te], seed=0)
            rc = np.full(cal.sum(), np.nan)
            rt = np.full(te.sum(), np.nan)
            idx_c = np.flatnonzero(has & cal)
            idx_t = np.flatnonzero(has & te)
            rc_map = _ranks_by_date(col(q1), Q["didx"][m_cal])
            rt_map = _ranks_by_date(col(q2), Q["didx"][m_te])
            vc = {k: rc_map[i] for i, k in enumerate(Q["didx"][m_cal])}
            # 用 key 精确对齐更稳
            kc = Q["didx"][m_cal].astype(np.int64) * 100000 + Q["jidx"][m_cal]
            kt = Q["didx"][m_te].astype(np.int64) * 100000 + Q["jidx"][m_te]
            dc = dict(zip(kc.tolist(), rc_map.tolist()))
            dt_ = dict(zip(kt.tolist(), rt_map.tolist()))
            rc = np.array([dc.get(int(k), np.nan) for k in key0[cal]])
            rt = np.array([dt_.get(int(k), np.nan) for k in key0[te]])
            acc_c = rc if acc_c is None else np.nansum(np.vstack([acc_c, rc]), axis=0)
            acc_t = rt if acc_t is None else np.nansum(np.vstack([acc_t, rt]), axis=0)

        def ev(score_cal, score_te, name):
            if score_cal is None or score_te is None:
                return None
            n_cal = _neutral_signal(score_cal.copy(), P0["didx"][cal], ind_row[cal], sz_row[cal], "ind")
            n_te = _neutral_signal(score_te.copy(), P0["didx"][te], ind_row[te], sz_row[te], "ind")
            ic = _rank_ic(n_te, lab[te], P0["didx"][te])
            dec_c, dec_t = _deciles(_ranks_by_date(n_cal, P0["didx"][cal])), \
                _deciles(_ranks_by_date(n_te, P0["didx"][te]))
            by = {}
            for g in range(NDEC):
                m = (dec_t == g) & np.isfinite(lab[te])
                if m.sum() >= 100:
                    by[g] = float(np.mean(lab[te][m]) * 100)
            ls = (by[9] - by[0]) if (0 in by and 9 in by) else None
            mono = None
            if len(by) >= 5:
                gs = sorted(by)
                mono = float(np.corrcoef(gs, [by[g] for g in gs])[0, 1])
            mu = _fit_map(dec_c, lab[cal])
            pred = _apply_map(dec_t, mu)
            d0 = np.abs(pred - lab[te]) - np.abs(lab[te])
            ok = np.isfinite(d0)
            lo, hi, p = _boot_diff(P0["didx"][te][ok], d0[ok], seed=0)
            return dict(rank_ic=(float(ic) if ic is not None else None), long_short=ls, mono=mono,
                        path_delta=float(np.mean(d0[ok]) * 100), ci=[lo * 100, hi * 100], p=p)

        rec = dict(idx=int(fd["idx"]), test=(str(d.dates[int(fd["start"])]),
                                             str(d.dates[int(fd["end"]) - 1])), res={})
        rec["res"]["cls"] = ev(a_cal, a_te, "cls")
        rec["res"]["reg_s"] = ev(b_cal, b_te, "reg_s")
        if acc_c is not None:
            rec["res"]["multi"] = ev(acc_c, acc_t, "multi")
        out["folds"].append(rec)
        print("\n  ── 折 %d（%s~%s）" % (rec["idx"], rec["test"][0], rec["test"][1]), flush=True)
        print("     %-8s %8s %10s %8s %10s" % ("口径", "RankIC", "多空价差", "单调", "路径ΔMAE"))
        for k, v in rec["res"].items():
            if not v:
                continue
            print("     %-8s %8s %10s %8s %+10.2f"
                  % (k, ("%.3f" % v["rank_ic"]) if v["rank_ic"] is not None else "—",
                     ("%+.2f" % v["long_short"]) if v["long_short"] is not None else "—",
                     ("%.2f" % v["mono"]) if v["mono"] is not None else "—", v["path_delta"]),
                  flush=True)
        pg.tick(extra="（折%d）" % rec["idx"])
    fp = os.path.join(ROOT, "data", "trend", "signal_variants_v51.json")
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pg.finish("信号定义对比跑完")

    print("\n" + "=" * 88)
    print("  V5.1b 判据：要「加强」必须三折 RankIC 与多空价差都不低于基线 cls")
    print("=" * 88)
    for name in ("reg_s", "multi"):
        oki = oks = tot = 0
        for f in out["folds"]:
            b, v = f["res"].get("cls"), f["res"].get(name)
            if not b or not v:
                continue
            tot += 1
            oki += 1 if (v["rank_ic"] is not None and b["rank_ic"] is not None
                         and v["rank_ic"] >= b["rank_ic"]) else 0
            oks += 1 if (v["long_short"] is not None and b["long_short"] is not None
                         and v["long_short"] >= b["long_short"]) else 0
        print("  %-8s RankIC 不低于基线 %d/%d；多空价差不低于基线 %d/%d → %s"
              % (name, oki, tot, oks, tot, "✔ 更强" if (tot and oki == tot and oks == tot)
                 else "✗ 没更强"))
    print("\n结果写入 %s" % fp)


if __name__ == "__main__":
    main()
