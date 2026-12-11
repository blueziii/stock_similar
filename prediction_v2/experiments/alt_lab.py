# -*- coding: utf-8 -*-
"""第二层新信息（事件/行为）能不能把信号做大？（V3.41，"追 3 倍"第一枪）

背景
----
V3.40 的算术：要让价格路径质变，需要 IC≈0.5（可解释方差 25%），现在 0.16（2.6%）。
唯一出路是**把可解释方差做大**——也就是堆新的、独立的信息。
V3.39 基本面把 RankIC 从 0.107 推到 0.159，说明"新信息确实能加"。
这一节加第二批：**业绩预告 / 业绩快报 / 股东增减持 / 限售解禁**（都自带公告日，可 PIT）。

特征（全部只用 `日期 <= as_of` 的事件）
--------------------------------------
    预告  pre_days       距最近一次业绩预告的交易日数（截断 250）
          pre_type       预告类型（预增/扭亏 +2、略增/续盈 +1、不确定 0、略减 −1、预减/首亏/续亏 −2）
          pre_mid        预告同比增幅中值（%）
    快报  exp_days / exp_np_yoy / exp_rev_yoy（相对去年同期）
    增减  ins_net_180    过去 180 天净增持金额 ÷ 市值（增持 +，减持 −）
          ins_cnt_180    过去 180 天公告次数
          ins_last_dir   最近一次的方向（+1/−1）
    解禁  ulk_days       距下一次解禁的交易日数（无未来解禁 → NaN）
          ulk_ratio      该批解禁市值 ÷ 当前市值

验收
----
与 V3.39 完全同口径：同日 rank 归一化 + 行业去均值、purged 3 折、按日期配对 bootstrap。
对照链：P（42 维量价）→ F（22 维基本面）→ A（约 9 维事件）→ F+P+A，
看每一步的增量是否显著、逐折是否一致。

用法：
    python -m prediction_v2.experiments.alt_lab --period w --H 52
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

from prediction_v2.experiments.fund_lab import (  # noqa: E402
    build as fund_build, prep, rank01, FUND_FIELDS, folds_by_date, fit_eval, boot_diff)

ALT_DIR = os.path.join(ROOT, "data", "alt")
ALT_FIELDS = ["pre_days", "pre_type", "pre_mid",
              "exp_days", "exp_np_yoy", "exp_rev_yoy",
              "ins_net_180", "ins_cnt_180", "ins_last_dir",
              "ulk_days", "ulk_ratio",
              "lhb_net_20", "lhb_net_60", "lhb_cnt_60",
              "svy_cnt_90", "svy_days",
              "blk_prem_60", "blk_amt_60", "blk_cnt_60"]

PRE_TYPE = {"预增": 2.0, "扭亏": 2.0, "略增": 1.0, "续盈": 1.0, "不确定": 0.0,
            "略减": -1.0, "预减": -2.0, "首亏": -2.0, "续亏": -2.0, "减亏": 0.5}


def _num(x):
    try:
        if x in (None, "", "-"):
            return np.nan
        return float(x)
    except Exception:                                     # noqa: BLE001
        return np.nan


def load_alt():
    out = {}
    for name in os.listdir(ALT_DIR) if os.path.isdir(ALT_DIR) else []:
        if not name.endswith(".json"):
            continue
        j = json.load(open(os.path.join(ALT_DIR, name), encoding="utf-8"))
        if "fields" not in j or "rows" not in j:      # 半截的 .part 文件跳过
            continue
        fields = j["fields"]
        recs = []
        for row in j["rows"]:
            recs.append(dict(zip(fields, row)))
        out[name[:-5]] = recs
    return out


def index_by_code(recs, date_key):
    out = {}
    for r in recs:
        code = str(r.get("SECURITY_CODE") or "").strip().zfill(6)
        dt = str(r.get(date_key) or "")[:10]
        if not code or not dt or dt < "2015":
            continue
        out.setdefault(code, []).append((dt, r))
    for c in out:
        out[c].sort(key=lambda x: x[0])
    return out


def build_alt(d, rows, alt, fund):
    """为每个 (i,j) 行算事件特征。"""
    pre = index_by_code(alt.get("preann", []), "NOTICE_DATE")
    exp = index_by_code(alt.get("express", []), "NOTICE_DATE")
    ins = index_by_code(alt.get("insider", []), "NOTICE_DATE")
    ulk = index_by_code(alt.get("unlock", []), "FREE_DATE")
    lhb = index_by_code(alt.get("lhb", []), "TRADE_DATE")
    blk = index_by_code(alt.get("block", []), "TRADE_DATE")
    svy = index_by_code(alt.get("survey", []), "NOTICE_DATE")
    dates = list(d.dates)
    pos = {dt: k for k, dt in enumerate(dates)}
    n_days = len(dates)

    # 每只股票的市值分母：用最新一期的总股本 × 当日价
    shares = {}
    for code, fd in fund.items():
        s = fd["shares"][np.isfinite(fd["shares"])]
        if s.size:
            shares[str(code)[2:].zfill(6)] = float(s[-1])   # 与东财的纯数字代码对齐

    feats = np.full((len(rows), len(ALT_FIELDS)), np.nan)
    for n, r in enumerate(rows):
        i, j = int(r["i"]), int(r["j"])
        code = str(r["code"])[2:].zfill(6)      # 东财给的是纯数字，本地是 sz300979 这种带前缀的
        as_of = dates[i]
        p = float(np.exp(d.Lg[i, j]))
        # 预告
        lst = pre.get(code) or []
        past = [(dt, x) for dt, x in lst if dt <= as_of]
        if past:
            dt, x = past[-1]
            feats[n, 0] = min(250.0, i - pos.get(dt, i))
            feats[n, 1] = PRE_TYPE.get(str(x.get("PREDICT_TYPE") or "").strip(), np.nan)
            lo, hi = _num(x.get("ADD_AMP_LOWER")), _num(x.get("ADD_AMP_UPPER"))
            feats[n, 2] = np.nanmean([v for v in (lo, hi) if np.isfinite(v)]) \
                if (np.isfinite(lo) or np.isfinite(hi)) else np.nan
        # 快报
        lst = exp.get(code) or []
        past = [(dt, x) for dt, x in lst if dt <= as_of]
        if past:
            dt, x = past[-1]
            feats[n, 3] = min(250.0, i - pos.get(dt, i))
            np_, sq = _num(x.get("PARENT_NETPROFIT")), _num(x.get("PARENT_NETPROFIT_SQ"))
            rv, rvq = _num(x.get("TOTAL_OPERATE_INCOME")), _num(x.get("TOTAL_OPERATE_INCOME_SQ"))
            if np.isfinite(np_) and np.isfinite(sq) and abs(sq) > 1e-6:
                feats[n, 4] = (np_ / sq - 1.0) * 100
            if np.isfinite(rv) and np.isfinite(rvq) and abs(rvq) > 1e-6:
                feats[n, 5] = (rv / rvq - 1.0) * 100
        # 增减持（过去 180 个交易日）
        lst = ins.get(code) or []
        lo_pos = max(0, i - 180)
        win = [(dt, x) for dt, x in lst if as_of >= dt >= dates[lo_pos]]
        if win:
            amt, cnt, last = 0.0, 0, 0.0
            mcap = (p * shares[code]) if (code in shares and np.isfinite(p)) else np.nan
            for dt, x in win:
                ch = _num(x.get("CHANGE_NUM"))
                px = _num(x.get("TRADE_AVERAGE_PRICE"))
                if not np.isfinite(ch):
                    continue
                cnt += 1
                last = 1.0 if ch > 0 else (-1.0 if ch < 0 else 0.0)
                if np.isfinite(px) and np.isfinite(mcap) and mcap > 0:
                    amt += ch * px / mcap
            feats[n, 6] = amt
            feats[n, 7] = float(cnt)
            feats[n, 8] = last
        # 解禁（下一次未来解禁）
        lst = ulk.get(code) or []
        fut = [(dt, x) for dt, x in lst if dt >= as_of]
        if fut:
            dt, x = fut[0]
            feats[n, 9] = min(500.0, pos.get(dt, i) - i if dt in pos else 250.0)
            cap = _num(x.get("LIFT_MARKET_CAP"))
            mcap = (p * shares[code]) if (code in shares and np.isfinite(p)) else np.nan
            if np.isfinite(cap) and np.isfinite(mcap) and mcap > 0:
                feats[n, 10] = cap / mcap
        # 龙虎榜机构席位（过去 20 / 60 个交易日）
        lst = lhb.get(code) or []
        mcap = (p * shares[code]) if (code in shares and np.isfinite(p)) else np.nan
        for span, c_net, c_cnt in ((20, 11, None), (60, 12, 13)):
            lo2 = max(0, i - span)
            win = [(dt, x) for dt, x in lst if as_of >= dt >= dates[lo2]]
            if not win:
                continue
            net = 0.0
            ok_any = False
            for dt, x in win:
                v = _num(x.get("NET_BUY_AMT"))
                if not np.isfinite(v):
                    continue
                ok_any = True
                net += v
            if ok_any and np.isfinite(mcap) and mcap > 0:
                feats[n, c_net] = net / mcap
            if c_cnt is not None:
                feats[n, c_cnt] = float(len(win))
        # 机构调研（过去 90 个交易日）
        lst = svy.get(code) or []
        lo3 = max(0, i - 90)
        win = [(dt, x) for dt, x in lst if as_of >= dt >= dates[lo3]]
        if win:
            feats[n, 14] = float(len(win))
            feats[n, 15] = min(250.0, i - pos.get(win[-1][0], i))
        # 大宗交易（过去 60 个交易日）：折价率、成交额/市值、次数
        lst = blk.get(code) or []
        lo4 = max(0, i - 60)
        win = [(dt, x) for dt, x in lst if as_of >= dt >= dates[lo4]]
        if win:
            prem, amt, cnt = [], 0.0, 0
            mcap = (p * shares[code]) if (code in shares and np.isfinite(p)) else np.nan
            for dt, x in win:
                cnt += 1
                pv = _num(x.get("PREMIUM_RATIO"))
                if np.isfinite(pv):
                    prem.append(pv)
                av = _num(x.get("DEAL_AMT"))
                if np.isfinite(av):
                    amt += av
            if prem:
                feats[n, 16] = float(np.mean(prem))
            if np.isfinite(mcap) and mcap > 0:
                feats[n, 17] = amt / mcap
            feats[n, 18] = float(cnt)
    return feats


def run(period="w", H=52, lag=1, folds=3):
    d, rows = fund_build(period, H, lag=lag)
    if len(rows) < 5000:
        print("样本不足 %d" % len(rows))
        return None
    alt = load_alt()
    if not alt:
        print("没有事件数据，先跑 scripts/fetch_alt.py")
        return None
    print("[事件] 已装载 %s" % {k: len(v) for k, v in alt.items()}, flush=True)
    Xf, y, i, ind = prep(rows, FUND_FIELDS)
    Xp = np.vstack([r["_xp"] for r in rows])
    fund = None
    from prediction_v2.experiments.fund_lab import load_fund
    fund = load_fund()
    Xa_raw = build_alt(d, rows, alt, fund)
    # 事件特征自己也要 rank + 行业去均值
    Xa = np.full_like(Xa_raw, np.nan)
    uniq = np.unique(i)
    for dt in uniq:
        m = i == dt
        for c in range(Xa_raw.shape[1]):
            r0 = rank01(Xa_raw[m, c])
            ii = ind[m]
            for g in np.unique(ii):
                mg = ii == g
                if mg.sum() >= 5:
                    r0[mg] = r0[mg] - np.nanmean(r0[mg])
                else:
                    r0[mg] = 0.0
            Xa[m, c] = r0 + 0.5
    cov = float(np.mean(np.isfinite(Xa_raw[:, 0])) * 100)
    print("  事件特征覆盖率：预告 %.1f%%，解禁 %.1f%%，增减持 %.1f%%" % (
        cov, float(np.mean(np.isfinite(Xa_raw[:, 9])) * 100),
        float(np.mean(np.isfinite(Xa_raw[:, 6])) * 100)), flush=True)

    # 精选：只留单变量 IC 稳定为正的那几个（见 alt_diag 输出），避免 11 个噪声特征稀释模型
    pick = [ALT_FIELDS.index(k) for k in ("ulk_ratio", "ins_net_180", "pre_type")]
    Xas = Xa[:, pick]
    sets = {"P 价格": Xp, "F 基本面": Xf, "A 事件(全)": Xa, "A 事件(精选)": Xas,
            "F+P": np.hstack([Xf, Xp]),
            "F+P+A(全)": np.hstack([Xf, Xp, Xa]),
            "F+P+A(精选)": np.hstack([Xf, Xp, Xas])}
    res, per_date = {}, {}
    for name, X in sets.items():
        per, pd_all = [], {}
        for (lo, hi) in folds_by_date(i, folds, H):
            tr = i < lo - H
            te = (i >= lo) & (i < hi)
            if tr.sum() < 3000 or te.sum() < 500:
                continue
            r = fit_eval(X[tr], y[tr], X[te], y[te], i[tr], i[te])
            if r:
                per.append(r)
                pd_all.update(r["per_date"])
        if not per:
            continue
        per_date[name] = pd_all
        res[name] = dict(ic=round(float(np.nanmean([x["ic"] for x in per])), 4),
                         hit=round(float(np.nanmean([x["hit"] for x in per])) * 100, 2),
                         folds=[round(float(x["ic"]), 4) for x in per])
        print("  %-8s RankIC %.4f　命中率 %.1f%%　逐折 %s" % (
            name, res[name]["ic"], res[name]["hit"], res[name]["folds"]), flush=True)
    boots = {}
    for a, b in (("P 价格", "F+P"), ("F+P", "F+P+A(全)"), ("F+P", "F+P+A(精选)"),
                 ("P 价格", "F+P+A(全)"), ("P 价格", "F+P+A(精选)"), ("P 价格", "A 事件(精选)")):
        if a in per_date and b in per_date:
            bt = boot_diff(per_date[a], per_date[b])
            if bt:
                boots["%s→%s" % (b, a)] = bt
                print("  %s 减 %s：%+.4f  CI [%+.4f, %+.4f] p=%.3f" % (
                    b, a, bt["mean"], bt["lo"], bt["hi"], bt["p"]), flush=True)
    out = dict(period=period, H=H, lag=lag, n=len(rows), result=res, boot=boots,
               produced_at=time.strftime("%Y-%m-%d %H:%M"))
    fp = os.path.join(ROOT, "data", "trend", "market_state",
                      "alt_lab_%s_H%d.json" % (period, H))
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    print("  写入 %s" % fp)
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=52)
    ap.add_argument("--lag", type=int, default=1)
    a = ap.parse_args()
    run(a.period, a.H, a.lag)







