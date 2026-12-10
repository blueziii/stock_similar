# -*- coding: utf-8 -*-
"""点时资金面特征（龙虎榜 / 融资融券）。

**PIT 规则（写死在代码里，任何一处放松都会让回测造假）**

| 数据 | 可用时点 | 本模块的做法 |
|---|---|---|
| 龙虎榜 | 当日 `TRADE_DATE` 盘后公布 → **T+1 才能用** | 只取 `TRADE_DATE < 该面板行的日历日期`（严格早于，等于 T+1 及以后） |
| 融资融券 | 交易所 T 日数据 T+1 早间公布 → **T+1 才能用** | 只取 `DATE < 该面板行的日历日期` |

**不使用的字段**：龙虎榜的 `D1/D2/D5/D10/D20/D30_CLOSE_ADJCHRATE`、融资融券的
`RCHANGE3D/5D/10DCP` —— 这些都是**未来涨跌幅**，等于标签本身。
抓取脚本已把它们从落盘字段里剔掉，这里也不再引用。

特征（全部按"过去 N 个自然日"聚合，跨股票可比靠调用方做截面分位）：

| 名字 | 含义 |
|---|---|
| `bb_n30` / `bb_n90` | 近 30 / 90 天上榜次数（资金关注度） |
| `bb_net30` / `bb_net90` | 近 30 / 90 天龙虎榜净买入 ÷ 流通市值 |
| `bb_ratio30` | 近 30 天净买入 ÷ 同期龙虎榜成交额（净买入占比） |
| `bb_gap` | 距最近一次上榜的自然日数（没上过 = 999） |
| `mg_chg20` | 融资余额 20 个交易日变化率 |
| `mg_zb` | 融资余额 ÷ 流通市值（%） |
| `mg_net5` | 近 5 日融资净买入 ÷ 流通市值 |

用法：
    from trend.capital_feats import capital_features
    M, names = capital_features(td, didx, jidx)
"""
import os
import json
from datetime import datetime

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CAP_DIR = os.path.join(ROOT, "data", "capital")

NAMES = ["bb_n30", "bb_n90", "bb_net30", "bb_net90", "bb_ratio30", "bb_gap",
         "mg_chg20", "mg_zb", "mg_net5"]


def _load_jsonl(fp):
    if not os.path.exists(fp):
        return []
    out = []
    with open(fp, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def _d(x):
    """'2026-12-09 00:00:00' → datetime.date 的 ordinal（便于 searchsorted）。"""
    if not x:
        return None
    s = str(x)[:10]
    try:
        return datetime.strptime(s, "%Y-%m-%d").date().toordinal()
    except Exception:
        return None


def _code6(c):
    """面板里的 'sz300979' / 'sh600519' → '300979' / '600519'（与东财 6 位代码对齐）。"""
    s = str(c).lower()
    for p in ("sz", "sh", "bj"):
        if s.startswith(p):
            return s[len(p):]
    return s


def build_billboard():
    """{6位代码: dict(dates=升序 ordinal 数组, net=净买入, deal=成交额, accum=总成交, mcap=流通市值)}"""
    rows = _load_jsonl(os.path.join(CAP_DIR, "billboard.jsonl"))
    by = {}
    for r in rows:
        code = str(r.get("SECURITY_CODE") or "").zfill(6)
        d = _d(r.get("TRADE_DATE"))
        if not code or d is None:
            continue
        by.setdefault(code, []).append((
            d, float(r.get("BILLBOARD_NET_AMT") or 0.0),
            float(r.get("BILLBOARD_DEAL_AMT") or 0.0),
            float(r.get("ACCUM_AMOUNT") or 0.0),
            float(r.get("FREE_MARKET_CAP") or 0.0)))
    out = {}
    for code, items in by.items():
        items.sort(key=lambda x: x[0])
        out[code] = dict(
            dates=np.array([x[0] for x in items], dtype=np.int64),
            net=np.array([x[1] for x in items], dtype=np.float64),
            deal=np.array([x[2] for x in items], dtype=np.float64),
            accum=np.array([x[3] for x in items], dtype=np.float64),
            mcap=np.array([x[4] for x in items], dtype=np.float64))
    return out


def build_margin():
    """{6位代码: dict(dates=升序 ordinal, rz=融资余额, zb=占流通市值%, net=净买入)}"""
    rows = _load_jsonl(os.path.join(CAP_DIR, "margin.jsonl"))
    by = {}
    for r in rows:
        code = str(r.get("SCODE") or "").zfill(6)
        d = _d(r.get("DATE"))
        if not code or d is None:
            continue
        by.setdefault(code, []).append((d, float(r.get("RZYE") or 0.0),
                                        float(r.get("RZYEZB") or 0.0),
                                        float(r.get("RZJME") or 0.0)))
    out = {}
    for code, items in by.items():
        if len(items) < 25:
            continue
        items.sort(key=lambda x: x[0])
        out[code] = dict(dates=np.array([x[0] for x in items], dtype=np.int64),
                         rz=np.array([x[1] for x in items], dtype=np.float64),
                         zb=np.array([x[2] for x in items], dtype=np.float64),
                         net=np.array([x[3] for x in items], dtype=np.float64))
    return out


def capital_features(td, didx, jidx, verbose=True):
    """对面板每一行算资金面特征。返回 (M, names)。

    行 (didx[i], jidx[i]) 的日历日期 = td.d.dates[didx[i]]（K 线自带日期），
    取其**严格之前**的龙虎榜/融资融券记录 → T+1 口径，不会用到未来。
    """
    d = td.d
    bb = build_billboard()
    mg = build_margin()
    n = len(didx)
    M = np.full((n, len(NAMES)), np.nan)
    codes = list(d.codes)
    # 面板日期 → ordinal（一次算好，逐行查表）
    panel_ord = np.array([_d(d.dates[int(i)]) or 0 for i in didx], dtype=np.int64)
    if verbose:
        print(f"[资金面] 龙虎榜覆盖 {len(bb)} 只 / 融资融券覆盖 {len(mg)} 只；"
              f"面板 {n:,} 行", flush=True)
    n_bb = 0
    for i in range(n):
        c6 = _code6(codes[jidx[i]])
        cur = int(panel_ord[i])
        if cur <= 0:
            continue
        b = bb.get(c6)
        if b is not None:
            k = int(np.searchsorted(b["dates"], cur, side="left"))   # < cur（T+1）
            if k > 0:
                n_bb += 1
                w30 = b["dates"][:k] >= cur - 30
                w90 = b["dates"][:k] >= cur - 90
                M[i, 0] = float(np.sum(w30))
                M[i, 1] = float(np.sum(w90))
                mcap = float(np.nanmax(b["mcap"][:k])) if k else 0.0
                if mcap > 0:
                    M[i, 2] = float(np.sum(b["net"][:k][w30])) / mcap * 100.0
                    M[i, 3] = float(np.sum(b["net"][:k][w90])) / mcap * 100.0
                deal = float(np.sum(b["deal"][:k][w30]))
                if deal > 0:
                    M[i, 4] = float(np.sum(b["net"][:k][w30])) / deal
                M[i, 5] = float(cur - int(b["dates"][k - 1]))
        g = mg.get(c6)
        if g is not None:
            k2 = int(np.searchsorted(g["dates"], cur, side="left"))
            if k2 >= 21:
                prev = g["rz"][k2 - 21]
                if prev > 0:
                    M[i, 6] = (g["rz"][k2 - 1] / prev - 1.0) * 100.0
                M[i, 7] = g["zb"][k2 - 1]
                M[i, 8] = float(np.nansum(g["net"][max(0, k2 - 5):k2])) / 1e8
    if verbose:
        frac = np.isfinite(M[:, 0]).mean() * 100
        print(f"  龙虎榜特征有值行占比 {frac:.1f}%，融资融券特征有值 "
              f"{np.isfinite(M[:, 6]).mean()*100:.1f}%", flush=True)
    return M, NAMES
