# -*- coding: utf-8 -*-
"""抓公告事件（第二批）：巨潮资讯全文检索 → data/events/announcements.jsonl。

为什么用巨潮而不是东财的报表接口：东财 datacenter 里没有"减持/回购/解禁/合同/诉讼"这些干净报表，
但巨潮的**全文检索**能按关键词 + 公告日期区间取到原始公告，且返回的就是**公告发布日期**。

事件类型与方向（只做方向判定，不做金额解析）：
    减持           −1.0      增持           +1.0      回购           +1.0
    解禁/限售流通   −0.5      重大合同/中标   +0.8      资产重组       +0.5
    诉讼/仲裁       −0.8      问询函/监管     −0.8

铁律：`ann_date` 用公告实际公开日期（announcementTime），不用报告期、不用事件发生日。

用法：
    python -m trend.fetch_announcements --start 2019 --end 2026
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
URL = "http://www.cninfo.com.cn/new/hisAnnouncement/query"
HEAD = {
    "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
    "Referer": "http://www.cninfo.com.cn/new/commonUrl?url=disclosure/list/notice",
    "Content-Type": "application/x-www-form-urlencoded; charset=UTF-8",
    "X-Requested-With": "XMLHttpRequest",
}

# 关键词 → (类型, 方向, 基础强度)
# 巨潮只做"稀有但高价值"的类型（减持/增持走东财结构化报表，见 fetch_events.fetch_holder）
KEYWORDS = [
    ("回购股份", "回购", 1.0, 0.9),
    ("限售股上市流通", "解禁", -0.5, 0.6),
    ("重大合同", "合同", 0.8, 0.8),
    ("重大资产重组", "重组", 0.5, 0.8),
    ("重大诉讼", "诉讼", -0.8, 0.9),
    ("监管问询", "问询", -0.8, 0.8),
]


def post(params, tries=3):
    body = urllib.parse.urlencode(params).encode()
    for k in range(tries):
        try:
            req = urllib.request.Request(URL, data=body, headers=HEAD)
            return json.loads(urllib.request.urlopen(req, timeout=30).read().decode("utf-8"))
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(1.0 * (k + 1))


def fetch(keyword, start, end, column="szse", max_pages=80, page_size=30, verbose=False):
    rows, page = [], 1
    while page <= max_pages:
        params = {
            "pageNum": page, "pageSize": page_size, "column": column,
            "tabName": "fulltext", "plate": "", "stock": "", "searchkey": keyword,
            "secid": "", "category": "", "trade": "",
            "seDate": f"{start}~{end}", "sortName": "", "sortType": "", "isHLtitle": "true",
        }
        j = post(params)
        ann = j.get("announcements") or []
        if not ann:
            break
        rows += ann
        total = int(j.get("totalpages") or 1)
        if verbose:
            print(f"    [{column}][{keyword}] 第 {page}/{total} 页 +{len(ann)}", flush=True)
        if page >= total:
            break
        page += 1
        time.sleep(0.15)
    return rows


def _clean(title):
    return (title or "").replace("<em>", "").replace("</em>", "").strip()


def normalize(a, etype, sign, strength):
    ts = a.get("announcementTime")
    if not ts:
        return None
    d = time.strftime("%Y-%m-%d", time.localtime(int(ts) / 1000))
    code = str(a.get("secCode") or "")
    if len(code) != 6:
        return None
    return {
        "code6": code,
        "name": a.get("secName"),
        "type": etype,
        "sign": sign,
        "strength": strength,
        "ann_date": d,
        "title": _clean(a.get("announcementTitle"))[:80],
        "url": "http://static.cninfo.com.cn/" + str(a.get("adjunctUrl") or ""),
        "source": "cninfo:fulltext",
    }


def _months(start, end):
    out = []
    for y in range(int(start[:4]), int(end[:4]) + 1):
        for m in range(1, 13):
            s = f"{y}-{m:02d}-01"
            e = f"{y}-{m:02d}-31"
            if e < start or s > end:
                continue
            out.append((max(s, start), min(e, end)))
    return out


def main(start="2019-01-01", end="2026-12-31", columns=("szse",)):
    os.makedirs(OUT_DIR, exist_ok=True)
    fp = os.path.join(OUT_DIR, "announcements.jsonl")
    seen, n = set(), 0
    t0 = time.time()
    windows = _months(start, end)
    with open(fp, "w", encoding="utf-8") as f:
        for kw, etype, sign, strength in KEYWORDS:
            for (s, e) in windows:
                for col in columns:
                    try:
                        rows = fetch(kw, s, e, column=col)
                    except Exception as ex:
                        print(f"  {kw} {s} {col} 失败：{ex}", flush=True)
                        continue
                    added = 0
                    for a in rows:
                        r = normalize(a, etype, sign, strength)
                        if not r:
                            continue
                        key = (r["code6"], r["ann_date"], r["type"])
                        if key in seen:
                            continue
                        seen.add(key)
                        f.write(json.dumps(r, ensure_ascii=False) + "\n")
                        added += 1
                    n += added
                    print(f"{kw} {s} {col}: 抓 {len(rows)} 去重后 +{added}（累计 {n}，{time.time()-t0:.0f}s）",
                          flush=True)
                    f.flush()
    print(f"\n写入 {fp}：{n} 条")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2019-01-01")
    ap.add_argument("--end", default="2026-12-31")
    a = ap.parse_args()
    main(a.start, a.end)
