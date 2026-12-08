# -*- coding: utf-8 -*-
"""抓公告事件：业绩预告（东财数据中心 RPT_PUBLIC_OP_NEWPREDICT）→ data/events/forecast.jsonl。

为什么先做业绩预告：
  - 它是"基本面突变"最直接的可量化事件；
  - 有明确的**公告时间**（NOTICE_DATE），而我们只能用公告时间，不能用报告期；
  - 结构化字段齐全：预告类型（预增/预减/扭亏/首亏/略增/略减/续盈/续亏/不确定）、
    同比变动区间（ADD_AMP_LOWER/UPPER）、是否最新修订（IS_LATEST）。

东财 push2 行情接口在这台机器不通，但 datacenter-web 通（2026-12 实测）。

用法：
    python -m trend.fetch_events            # 默认抓 2018Q4 ~ 2026Q4 的预告
    python -m trend.fetch_events --start 2019-01-01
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
OUT_DIR = os.path.join(ROOT, "data", "events")
BASE = "https://datacenter-web.eastmoney.com/api/data/v1/get"
HEAD = {"User-Agent": "Mozilla/5.0", "Referer": "https://data.eastmoney.com/"}

REPORT_DATES = [f"{y}-{m}" for y in range(2018, 2027)
                for m in ("03-31", "06-30", "09-30", "12-31")]

# 预告类型 → (方向, 强度分)
TYPE_SIGN = {
    "预增": (1, 1.0), "略增": (1, 0.5), "扭亏": (1, 1.2), "续盈": (1, 0.4),
    "预减": (-1, 1.0), "略减": (-1, 0.5), "首亏": (-1, 1.2), "续亏": (-1, 0.6),
    "不确定": (0, 0.0),
}


def get(url, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=HEAD)
            return json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))


def fetch_quarter(rd, page_size=500, verbose=True):
    rows, page = [], 1
    while True:
        q = {
            "reportName": "RPT_PUBLIC_OP_NEWPREDICT", "columns": "ALL",
            "pageNumber": page, "pageSize": page_size,
            "sortColumns": "NOTICE_DATE", "sortTypes": "-1",
            "source": "WEB", "client": "WEB",
            "filter": "(REPORT_DATE='%s')" % rd,
        }
        url = BASE + "?" + urllib.parse.urlencode(q, safe="(),'=")
        j = get(url)
        res = j.get("result") or {}
        data = res.get("data") or []
        if not data:
            break
        rows += data
        if verbose:
            print(f"  {rd} 第 {page} 页 +{len(data)}（累计 {len(rows)}）", flush=True)
        if len(data) < page_size:
            break
        page += 1
        time.sleep(0.2)
    return rows


def normalize(r):
    t = str(r.get("PREDICT_TYPE") or "").strip()
    sign, strength = TYPE_SIGN.get(t, (0, 0.0))
    amp_lo, amp_hi = r.get("ADD_AMP_LOWER"), r.get("ADD_AMP_UPPER")
    try:
        mag = max(abs(float(amp_lo or 0)), abs(float(amp_hi or 0)))
    except Exception:
        mag = 0.0
    return {
        "code6": str(r.get("SECURITY_CODE") or ""),
        "secucode": r.get("SECUCODE"),
        "name": r.get("SECURITY_NAME_ABBR"),
        "type": t,
        "sign": sign,
        "strength": round(min(3.0, strength + mag / 100.0), 3),   # 类型强度 + 幅度
        "amp_low": amp_lo, "amp_high": amp_hi,
        "ann_date": str(r.get("NOTICE_DATE") or "")[:10],          # 只用公告时间
        "report_date": str(r.get("REPORT_DATE") or "")[:10],
        "is_latest": r.get("IS_LATEST"),
        "source": "eastmoney:RPT_PUBLIC_OP_NEWPREDICT",
    }


# ---------- 第二批：股东增减持（东财结构化报表，含公告时间）----------
def fetch_holder(start="2019-01-01", end="2026-12-31", page_size=500):
    rows, page = [], 1
    while True:
        q = {
            "reportName": "RPT_SHARE_HOLDER_INCREASE", "columns": "ALL",
            "pageNumber": page, "pageSize": page_size,
            "sortColumns": "NOTICE_DATE", "sortTypes": "-1",
            "source": "WEB", "client": "WEB",
            "filter": "(NOTICE_DATE>='%s')(NOTICE_DATE<='%s')" % (start, end),
        }
        url = BASE + "?" + urllib.parse.urlencode(q, safe="(),'=")   # '>' '<' 必须转义，否则 400
        j = get(url)
        res = j.get("result") or {}
        data = res.get("data") or []
        if not data:
            break
        rows += data
        pages = int(res.get("pages") or 1)
        print(f"  增减持 第 {page}/{pages} 页 +{len(data)}（累计 {len(rows)}）", flush=True)
        if page >= pages:
            break
        page += 1
        time.sleep(0.15)
    return rows


def normalize_holder(r):
    sym = r.get("CHANGE_NUM_SYMBOL")
    try:
        sym = float(sym)
    except Exception:
        return None
    sign = 1.0 if sym > 0 else -1.0
    try:
        rate = abs(float(r.get("CHANGE_RATE") or 0))
    except Exception:
        rate = 0.0
    return {
        "code6": str(r.get("SECURITY_CODE") or ""),
        "name": r.get("SECURITY_NAME_ABBR"),
        "type": "增持" if sign > 0 else "减持",
        "sign": sign,
        "strength": round(min(3.0, 0.5 + rate / 2.0), 3),
        "num": sym,
        "rate": rate,
        "ann_date": str(r.get("NOTICE_DATE") or "")[:10],     # 公告时间
        "end_date": str(r.get("END_DATE") or "")[:10],
        "source": "eastmoney:RPT_SHARE_HOLDER_INCREASE",
    }


def main_holder(start="2019-01-01", end="2026-12-31"):
    os.makedirs(OUT_DIR, exist_ok=True)
    fp = os.path.join(OUT_DIR, "holder.jsonl")
    rows = fetch_holder(start, end)
    n = 0
    seen = set()
    with open(fp, "w", encoding="utf-8") as f:
        for r in rows:
            rec = normalize_holder(r)
            if not rec or not rec["code6"] or len(rec["code6"]) != 6:
                continue
            key = (rec["code6"], rec["ann_date"], rec["type"], rec["num"])
            if key in seen:
                continue
            seen.add(key)
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n += 1
    print(f"写入 {fp}：{n} 条（原始 {len(rows)}）")


def main(start="2018-01-01"):
    os.makedirs(OUT_DIR, exist_ok=True)
    fp = os.path.join(OUT_DIR, "forecast.jsonl")
    seen, n = set(), 0
    t0 = time.time()
    with open(fp, "w", encoding="utf-8") as f:
        for rd in REPORT_DATES:
            if rd < start:
                continue
            try:
                rows = fetch_quarter(rd)
            except Exception as e:
                print(f"  {rd} 失败：{e}")
                continue
            for r in rows:
                rec = normalize(r)
                key = (rec["secucode"], rec["report_date"], rec["ann_date"], rec["type"])
                if key in seen or not rec["code6"]:
                    continue
                seen.add(key)
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n += 1
            print(f"{rd} 完成，累计 {n} 条，{time.time()-t0:.0f}s", flush=True)
    print(f"\n写入 {fp}：{n} 条")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2018-01-01")
    ap.add_argument("--holder-only", action="store_true")
    a = ap.parse_args()
    if a.holder_only:
        main_holder()
    else:
        main(a.start)
