# -*- coding: utf-8 -*-
"""抓"第二层新信息"（事件/行为数据），供"追 3 倍信号"的实验用。

为什么要这些
------------
V3.39 把基本面加进来，把周线 RankIC 从 0.107 提到 0.159；V3.40 证明这点信号
接进价格路径反而更差（可解释方差只有 2.6%）。要真的动价格，需要**把可解释方差做大**。
按"公开数据里还剩什么"排优先级，这批是 A 股里公认信息量最高、且**自带公告日可做 PIT**的：

    preann  业绩预告（预告类型 + 同比增幅区间）—— 盈余意外的提前量，A 股最强的事件类信号之一
    express 业绩快报（实际值早于年报）      —— 比预告更硬，披露即用
    insider 股东增减持（含公告日与成交均价）—— 内部人行为
    unlock  限售解禁（解禁日 + 解禁市值占比）—— 可预期的供给冲击

抓取成本：max 500 行/页；四个源共 824 页，约 5~8 分钟。

用法：
    python scripts/fetch_alt.py               # 四个源全抓
    python scripts/fetch_alt.py --only preann
"""
import os
import sys
import json
import time
import argparse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
OUT_DIR = os.path.join(ROOT, "data", "alt")
UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")}
BASE = "https://datacenter-web.eastmoney.com/api/data/v1/get?"

SPEC = {
    "preann": dict(
        report="RPT_PUBLIC_OP_NEWPREDICT",
        sort="&sortColumns=NOTICE_DATE&sortTypes=-1",
        keep=["SECURITY_CODE", "NOTICE_DATE", "REPORT_DATE", "PREDICT_TYPE",
              "PREDICT_FINANCE", "ADD_AMP_LOWER", "ADD_AMP_UPPER",
              "PREDICT_AMT_LOWER", "PREDICT_AMT_UPPER", "PREDICT_HBMEAN"]),
    "express": dict(
        report="RPT_FCI_PERFORMANCEE",
        sort="&sortColumns=NOTICE_DATE&sortTypes=-1",
        keep=["SECURITY_CODE", "NOTICE_DATE", "REPORT_DATE", "BASIC_EPS",
              "TOTAL_OPERATE_INCOME", "TOTAL_OPERATE_INCOME_SQ",
              "PARENT_NETPROFIT", "PARENT_NETPROFIT_SQ", "PARENT_BVPS"]),
    "insider": dict(
        report="RPT_SHARE_HOLDER_INCREASE",
        sort="&sortColumns=NOTICE_DATE&sortTypes=-1",
        keep=["SECURITY_CODE", "NOTICE_DATE", "END_DATE", "CHANGE_NUM",
              "HOLD_RATIO", "AFTER_CHANGE_RATE", "TRADE_AVERAGE_PRICE"]),
    "unlock": dict(
        report="RPT_LIFT_STAGE",
        sort="&sortColumns=FREE_DATE&sortTypes=-1",
        keep=["SECURITY_CODE", "FREE_DATE", "LIFT_MARKET_CAP", "FREE_RATIO",
              "CURRENT_FREE_SHARES", "FREE_SHARES_TYPE"]),
    # 第二批：资金行为与调研
    "margin": dict(
        report="RPTA_WEB_RZRQ_GGMX",
        sort="&sortColumns=DATE&sortTypes=-1",
        filter="&filter=" + "%28DATE%3E%3D%272024-01-01%27%29",
        keep=["SCODE", "DATE", "RZYE", "RZRQYE", "RZMRE", "RQYL", "RZRQYECZ"]),
    "block": dict(
        report="RPT_DATA_BLOCKTRADE",
        sort="&sortColumns=TRADE_DATE&sortTypes=-1",
        filter="&filter=" + "%28TRADE_DATE%3E%3D%272019-01-01%27%29",
        keep=["SECURITY_CODE", "TRADE_DATE", "DEAL_PRICE", "PREMIUM_RATIO",
              "DEAL_VOLUME", "DEAL_AMT"]),
    "lhb": dict(
        report="RPT_ORGANIZATION_TRADE_DETAILS",
        sort="&sortColumns=TRADE_DATE&sortTypes=-1",
        keep=["SECURITY_CODE", "TRADE_DATE", "BUY_AMT", "SELL_AMT", "NET_BUY_AMT",
              "ACCUM_AMOUNT", "RATIO", "TURNOVERRATE", "FREECAP"]),
    "survey": dict(
        report="RPT_ORG_SURVEYNEW",
        sort="&sortColumns=NOTICE_DATE&sortTypes=-1",
        keep=["SECURITY_CODE", "NOTICE_DATE", "RECEIVE_START_DATE",
              "RECEIVE_OBJECT_TYPE", "RECEIVE_WAY"]),
}


def _get(url, tries=3, timeout=25):
    last = None
    for k in range(tries):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout)
            j = json.loads(r.read().decode("utf-8", "replace"))
            if not j.get("success", True):
                raise RuntimeError(str(j.get("message"))[:40])
            return j
        except Exception as e:                                # noqa: BLE001
            last = e
            time.sleep(1.2 * (k + 1))
    raise RuntimeError(str(last)[:80])


def fetch(name):
    sp = SPEC[name]
    fp = os.path.join(OUT_DIR, name + ".json")
    part = os.path.join(OUT_DIR, name + ".part.json")
    rows, page, pages = [], 1, None
    # 断点续传：中断过就从上次保存的页码继续，不重头抓
    if os.path.exists(part):
        try:
            p = json.load(open(part, encoding="utf-8"))
            rows, page, pages = p["rows"], int(p["page"]) + 1, p.get("pages")
            print("    %s 从第 %d 页续抓（已有 %d 行）" % (name, page, len(rows)), flush=True)
        except Exception:                                     # noqa: BLE001
            rows, page, pages = [], 1, None
    t0 = time.time()
    while True:
        u = ("%sreportName=%s&columns=ALL&pageSize=500&pageNumber=%d&source=WEB&client=WEB%s%s"
             % (BASE, sp["report"], page, sp["sort"], sp.get("filter", "")))
        j = _get(u)
        res = (j.get("result") or {})
        if pages is None:
            pages = int(res.get("pages") or 1)
        data = res.get("data") or []
        if not data:
            break
        for r in data:
            rows.append([r.get(k) for k in sp["keep"]])
        if page % 40 == 0 or page == pages:
            print("    %s %d/%d 页（%d 行，%.0fs）" % (name, page, pages, len(rows),
                                                    time.time() - t0), flush=True)
            json.dump(dict(rows=rows, page=page, pages=pages),
                      open(part, "w", encoding="utf-8"), ensure_ascii=False)
        if page >= pages:
            break
        page += 1
        time.sleep(0.12)
    out = dict(source=name, report=sp["report"], fields=sp["keep"], rows=rows,
               fetched_at=time.strftime("%Y-%m-%d %H:%M"), pages=pages)
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False)
    if os.path.exists(part):
        os.remove(part)
    print("  %-8s %d 行 → %s（%.0fs）" % (name, len(rows), fp, time.time() - t0), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default=None, choices=list(SPEC))
    a = ap.parse_args()
    os.makedirs(OUT_DIR, exist_ok=True)
    for name in ([a.only] if a.only else list(SPEC)):
        fetch(name)


if __name__ == "__main__":
    main()




