# -*- coding: utf-8 -*-
"""点时（point-in-time）资金面数据抓取：龙虎榜 / 融资融券 / 股东户数。

**点时纪律（最重要的一条）**
每张表都写清"什么时候才能用"，抓取时**主动丢掉未来收益字段**：

| 数据 | 原始字段 | 可用时点 | 必须丢弃（未来信息） |
|---|---|---|---|
| 龙虎榜 | `TRADE_DATE` | **T+1**（当日盘后公布，次日才可能用到） | `D1/D2/D5/D10/D20/D30_CLOSE_ADJCHRATE`（未来涨跌幅，直接是标签） |
| 融资融券 | `DATE` | **T+1**（交易所 T 日数据 T+1 早间公布） | `RCHANGE3D/5D/10DCP`（未来涨跌幅） |
| 股东户数 | `HOLD_NOTICE_DATE`（公告日，**不是** `END_DATE` 统计截止日） | 公告日当天收盘后 | `CLOSE_PRICE`（公告日收盘价，若在盘中用会带入当日信息）；只保留 `END_DATE`+`HOLD_NOTICE_DATE`+户数 |

已核实的接口限制（2026-12 实测）：
  · `RPT_DAILYBILLBOARD_DETAILS`（龙虎榜）pageSize 支持 5000 → 2019+ 共 29 页，几分钟能拉完；
  · `RPTA_WEB_RZRQ_GGMX`（融资融券）**pageSize 上限 500** → 2019+ 约 570 万行、11,500 页，
    全量要一两个小时；本脚本可选 `--start` 分段，带断点续抓；
  · **股东户数没有批量历史接口**：`RPT_HOLDERNUMLATEST` 只有每只股票的**最新一期**
    （5,585 行），`RPT_HOLDERNUM_DETAILS` 等名字都"报表配置不存在"。
    → 历史序列拿不到，**不能拿快照冒充历史**，本脚本只落最新快照并明确标注不可回测。

用法：
    python scripts/fetch_capital_flow.py --only billboard
    python scripts/fetch_capital_flow.py --only margin --start 2023-01-01
    python scripts/fetch_capital_flow.py --only holder
"""
import os
import sys
import json
import time
import argparse
import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "data", "capital")
BASE = "https://datacenter-web.eastmoney.com/api/data/v1/get"
HEAD = {"User-Agent": "Mozilla/5.0", "Referer": "https://data.eastmoney.com/"}

# 龙虎榜：只保留"可交易事实"，未来收益字段一律不取
BILLBOARD_COLS = ["TRADE_DATE", "SECURITY_CODE", "SECUCODE", "SECURITY_NAME_ABBR",
                  "CHANGE_RATE", "BILLBOARD_NET_AMT", "BILLBOARD_DEAL_AMT",
                  "ACCUM_AMOUNT", "TURNOVERRATE", "EXPLAIN", "FREE_MARKET_CAP"]
# 融资融券：保留余额/买入/卖出/占流通市值比，丢掉 RCHANGE*DCP（未来涨跌幅）
MARGIN_COLS = ["DATE", "SCODE", "SECNAME", "RZYE", "RZYEZB", "RZMRE", "RZCHE",
               "RZJME", "RQYE", "RQYL"]


def _get(report, page=1, page_size=500, flt=None, sort=None, sort_types="-1", timeout=40):
    p = dict(reportName=report, columns="ALL", pageNumber=int(page),
             pageSize=int(page_size), source="WEB", client="WEB")
    if flt:
        p["filter"] = flt
    if sort:
        p["sortColumns"] = sort
        p["sortTypes"] = sort_types
    url = BASE + "?" + urllib.parse.urlencode(p)
    req = urllib.request.Request(url, headers=HEAD)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    if not d.get("success", True) and not d.get("result"):
        raise RuntimeError(d.get("message") or "接口返回失败")
    res = d.get("result") or {}
    return res.get("data") or [], int(res.get("pages") or 0), int(res.get("count") or 0)


def _write_jsonl(fp, rows):
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    tmp = fp + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, fp)


def fetch_billboard(start="2019-01-01", page_size=5000):
    """龙虎榜。T+1 可用。"""
    flt = f"(TRADE_DATE>='{start}')"
    rows, page, pages = [], 1, None
    t0 = time.time()
    while True:
        data, pages, count = _get("RPT_DAILYBILLBOARD_DETAILS", page, page_size, flt,
                                  sort="TRADE_DATE")
        if page == 1:
            print(f"  龙虎榜 {start}+ 共 {count:,} 行 / {pages} 页", flush=True)
        for r in data:
            rows.append({k: r.get(k) for k in BILLBOARD_COLS
                         if k in r or k == "TRADE_DATE"})
        if page >= pages:
            break
        page += 1
        if page % 10 == 0:
            print(f"    第 {page}/{pages} 页，累计 {len(rows):,} 行 "
                  f"({time.time()-t0:.0f}s)", flush=True)
        time.sleep(0.05)
    fp = os.path.join(OUT_DIR, "billboard.jsonl")
    _write_jsonl(fp, rows)
    print(f"  龙虎榜已写入 {fp}（{len(rows):,} 行，{time.time()-t0:.0f}s）")
    return len(rows)


def fetch_margin(start="2023-01-01", end=None, page_size=500, resume=True):
    """融资融券（个股明细）。T+1 可用。

    接口 pageSize 上限 500、全量上万页，所以：**按月切窗口 + 断点续抓**，
    已抓过的月份跳过（落盘 `_progress.json`）。
    """
    fp = os.path.join(OUT_DIR, "margin.jsonl")
    prog_fp = os.path.join(OUT_DIR, "margin_progress.json")
    prog = {}
    if resume and os.path.exists(prog_fp):
        try:
            prog = json.load(open(prog_fp, encoding="utf-8"))
        except Exception:
            prog = {}
    months = _month_windows(start, end)
    all_rows = []
    if resume and os.path.exists(fp):
        with open(fp, encoding="utf-8") as fh:      # 续抓：先读回已有数据
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        all_rows.append(json.loads(line))
                    except Exception:
                        pass
    t0 = time.time()
    for (m0, m1) in months:
        if prog.get(f"{m0}_{m1}"):
            continue
        flt = f"(DATE>='{m0}')(DATE<'{m1}')"
        page, pages, got = 1, None, 0
        while True:
            data, pages, count = _get("RPTA_WEB_RZRQ_GGMX", page, page_size, flt,
                                      sort="DATE")
            for r in data:
                all_rows.append({k: r.get(k) for k in MARGIN_COLS})
                got += 1
            if pages is None or page >= pages:
                break
            page += 1
            time.sleep(0.02)
        prog[f"{m0}_{m1}"] = got
        with open(prog_fp, "w", encoding="utf-8") as fh:
            json.dump(prog, fh)
        if got:
            _write_jsonl(fp, all_rows)              # 每月落一次盘，中断可续
        print(f"  {m0}~{m1}: {got:,} 行（累计 {len(all_rows):,}，"
              f"{time.time()-t0:.0f}s）", flush=True)
    print(f"  融资融券已写入 {fp}（{len(all_rows):,} 行）")
    return len(all_rows)


def _month_windows(start, end=None):
    from datetime import date
    y, m = int(start[:4]), int(start[5:7])
    if end:
        y2, m2 = int(end[:4]), int(end[5:7])
    else:
        t = date.today()
        y2, m2 = t.year, t.month
    out = []
    while (y, m) <= (y2, m2):
        m0 = f"{y:04d}-{m:02d}-01"
        ny, nm = (y + 1, 1) if m == 12 else (y, m + 1)
        m1 = f"{ny:04d}-{nm:02d}-01"
        out.append((m0, m1))
        y, m = ny, nm
    return out


def fetch_holder():
    """股东户数：**只有最新快照**（无批量历史接口）。落盘并显式标注不可回测。"""
    rows, page, pages = [], 1, None
    while True:
        data, pages, count = _get("RPT_HOLDERNUMLATEST", page, 500)
        if page == 1:
            print(f"  股东户数快照 共 {count:,} 行 / {pages} 页", flush=True)
        for r in data:
            rows.append(dict(
                code=r.get("SECURITY_CODE"), end_date=r.get("END_DATE"),
                notice_date=r.get("HOLD_NOTICE_DATE"),      # ← PIT 用这一列
                holder_num=r.get("HOLDER_NUM"), pre_holder_num=r.get("PRE_HOLDER_NUM"),
                ratio=r.get("HOLDER_NUM_RATIO"), avg_hold_num=r.get("AVG_HOLD_NUM"),
                total_mcap=r.get("TOTAL_MARKET_CAP"), reason=r.get("CHANGE_REASON")))
        if page >= (pages or 1):
            break
        page += 1
        time.sleep(0.05)
    fp = os.path.join(OUT_DIR, "holdernum_snapshot.jsonl")
    _write_jsonl(fp, rows)
    print(f"  股东户数快照已写入 {fp}（{len(rows):,} 行）")
    print("  ⚠️ 这是**最新一期快照**，没有历史序列，**不能用于回测特征**"
          "（用它做回测等于把今天的筹码数据搬到过去）")
    return len(rows)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="billboard",
                    help="billboard / margin / holder，逗号分隔")
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default=None)
    a = ap.parse_args()
    for tag in [x.strip() for x in a.only.split(",") if x.strip()]:
        print(f"== {tag} ==", flush=True)
        if tag == "billboard":
            fetch_billboard(a.start)
        elif tag == "margin":
            fetch_margin(a.start, a.end)
        elif tag == "holder":
            fetch_holder()
        else:
            print(f"  未知类型 {tag}")
