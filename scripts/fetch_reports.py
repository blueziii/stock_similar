# -*- coding: utf-8 -*-
"""抓东财研报库（个股研报：发布日 + 逐篇 EPS 预测 + 评级），用于构造"盈利预期修正"。

为什么用研报而不是"一致预期"接口：
  · `RPT_WEB_RESPREDICT`（一致预期）**只有当前快照、没有日期**，和股东户数一样无法回测；
  · `reportapi.eastmoney.com/report/list` 每篇研报都带 `publishDate`，可以按发布日做 PIT，
    把"同一财年的 EPS 预测中位数"随时间的变化算出来 —— 这才是"预期上修/下修"。

口径（重要）：
  · 接口里的 `predictThisYearEps` / `predictNextYearEps` / `predictNextTwoYearEps` 是**相对发布年**的，
    没有财年标签。本脚本按 `财年 = 发布年 + 偏移` 打标签（0/1/2），后续聚合只在**同一财年内**比较，
    这样跨年时不会把"明年"和"后年"混在一起。
  · 只写原始记录，不做任何估算；聚合与验收在 `scripts/probe_revision.py` 里做。

用法：
    python scripts/fetch_reports.py --start 2019-01 --end 2026-12
    python scripts/fetch_reports.py --months 2026-11          # 只补某个月
已抓过的月份会跳过（`data/analyst/_done.json`），中断后直接重跑即可。
"""
import argparse
import calendar
import json
import os
import sys
import time

import urllib.parse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from trend.progress import Progress, fmt_sec  # noqa: E402

OUT = os.path.join(ROOT, "data", "analyst")
API = "https://reportapi.eastmoney.com/report/list"
HEAD = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)",
        "Referer": "https://data.eastmoney.com/report/"}
FIELDS = ("stockCode,stockName,orgCode,orgSName,publishDate,emRatingName,ratingChange,"
          "predictThisYearEps,predictNextYearEps,predictNextTwoYearEps")


def _get(url, tries=4):
    last = None
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=HEAD)
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8", "replace"))
        except Exception as e:                     # noqa: BLE001
            last = e
            time.sleep(0.6 * (k + 1))
    raise RuntimeError("请求失败：%s" % last)


def fetch_month(ym):
    """抓一个月的全部个股研报，返回原始行列表。"""
    y, m = [int(x) for x in ym.split("-")]
    last = calendar.monthrange(y, m)[1]
    begin, end = "%s-01" % ym, "%s-%02d" % (ym, last)
    rows, page, pages = [], 1, 1
    while page <= pages:
        q = dict(industryCode="*", pageSize="100", industry="*", rating="", ratingChange="",
                 beginTime=begin, endTime=end, pageNo=str(page), fields=FIELDS, qType="0",
                 orgCode="", code="", rcode="", p=str(page), pageNum=str(page))
        url = API + "?" + urllib.parse.urlencode(q)
        j = _get(url)
        pages = int((j.get("hits") or 0) // 100) + 1 if page == 1 else pages
        data = j.get("data") or []
        if not data:
            break
        for d in data:
            code = str(d.get("stockCode") or "").strip()
            dt = str(d.get("publishDate") or "")[:10]
            if not code or not dt:
                continue
            rows.append(dict(code=code, name=d.get("stockName"), date=dt,
                             org=d.get("orgSName") or d.get("orgCode"),
                             rating=d.get("emRatingName"),
                             rating_chg=d.get("ratingChange"),
                             eps0=_f(d.get("predictThisYearEps")),
                             eps1=_f(d.get("predictNextYearEps")),
                             eps2=_f(d.get("predictNextTwoYearEps"))))
        page += 1
        time.sleep(0.12)
    return rows


def _f(v):
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if x == x else None


def months_between(start, end):
    y0, m0 = [int(x) for x in start.split("-")]
    y1, m1 = [int(x) for x in end.split("-")]
    out = []
    y, m = y0, m0
    while (y, m) <= (y1, m1):
        out.append("%04d-%02d" % (y, m))
        m += 1
        if m > 12:
            y, m = y + 1, 1
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", default="2019-01")
    ap.add_argument("--end", default=time.strftime("%Y-%m"))
    ap.add_argument("--months", default="", help="逗号分隔，只抓这些月（覆盖 --start/--end）")
    ap.add_argument("--force", action="store_true", help="已抓过的月份也重抓")
    a = ap.parse_args()

    os.makedirs(OUT, exist_ok=True)
    done_fp = os.path.join(OUT, "_done.json")
    done = {}
    if os.path.exists(done_fp):
        try:
            done = json.load(open(done_fp, encoding="utf-8"))
        except Exception:
            done = {}
    ms = ([x.strip() for x in a.months.split(",") if x.strip()] if a.months
          else months_between(a.start, a.end))
    todo = [x for x in ms if a.force or x not in done]
    print("研报抓取：%d 个月待抓（共 %d 个）" % (len(todo), len(ms)), flush=True)

    pg = Progress(total=len(todo), label="进度")
    t0 = time.time()
    for ym in todo:
        try:
            rows = fetch_month(ym)
        except Exception as e:                     # noqa: BLE001
            print("  %s 失败：%s（稍后重跑会补）" % (ym, e), flush=True)
            pg.tick(extra="（%s 失败）" % ym)
            continue
        fp = os.path.join(OUT, "reports_%s.jsonl" % ym)
        with open(fp, "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        done[ym] = len(rows)
        json.dump(done, open(done_fp, "w", encoding="utf-8"), ensure_ascii=False, indent=0)
        pg.tick(extra="（%s：%d 篇）" % (ym, len(rows)))
    pg.finish("研报抓取完成")
    tot = sum(done.values())
    print("累计 %d 篇 / %d 个月，用时 %s，目录 %s"
          % (tot, len(done), fmt_sec(time.time() - t0), OUT), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
