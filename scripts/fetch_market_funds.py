# -*- coding: utf-8 -*-
"""抓市场级资金面数据（两融汇总 + 北向资金日度），落盘 `data/market_funds.json`。

为什么只抓"市场级"
------------------
个股级资金面已经试过：龙虎榜对相对强弱零帮助（V3.22），个股两融也只是抓了没测完。
真正没测过、理论上最站得住的是**市场级杠杆/资金面**——"全场借钱炒股的比例在高位还是低位"
是一个有经济含义的状态变量，而它不依赖任何单只股票的微观数据。

数据源（2026-12-10 实测，见 `docs/data-sources.md`）：

    两融市场汇总  RPTA_RZRQ_LSHJ        2010-03-31 → 今日（日度）
    北向资金日度  RPT_MUTUAL_DEAL_HISTORY  2014-11-17 → 今日（分沪股通/深股通）

PIT 纪律
--------
两融数据是**收盘后**公布的（T 日数据当晚可得），所以 as_of=T 的收盘时点可以用 T 日值；
北向当日净买入同理。两者的**金额类字段**（如 `RZMRE` 融资买入额）当天可得，不属于未来信息。
但 `RZYEZB`（融资余额占流通市值比）如果东财是按当日收盘市值算的，也只用当日信息。
唯一要小心的是**滞后公布**的口径（例如某些报表 T+1 才出），这里统一按 T 日处理，
并在特征里额外给"滞后一根"的版本，避免"恰好用上当天但实际拿不到"的争议。

用法：
    python scripts/fetch_market_funds.py            # 增量抓（已存在则从最后一天续抓）
    python scripts/fetch_market_funds.py --full     # 全量重抓
"""
import os
import sys
import json
import time
import argparse
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

DATA = os.path.join(ROOT, "data")
OUT_FP = os.path.join(DATA, "market_funds.json")
UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")}
BASE = "https://datacenter-web.eastmoney.com/api/data/v1/get?"


def _get(q, retry=3, timeout=25):
    u = BASE + q
    last = None
    for k in range(retry):
        try:
            r = urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=timeout)
            return json.loads(r.read().decode("utf-8", "replace"))
        except Exception as e:                       # noqa: BLE001
            last = e
            time.sleep(1.2 * (k + 1))
    raise RuntimeError("请求失败：%s（%s）" % (last, q[:80]))


def fetch_pages(report, columns="ALL", sort="DIM_DATE", desc=True, page_size=500,
                flt=None, verbose=True):
    """翻页抓一个 report 的全部行。"""
    rows, page = [], 1
    while True:
        q = ("reportName=%s&columns=%s&pageSize=%d&pageNumber=%d&sortColumns=%s"
             "&sortTypes=%d&source=WEB&client=WEB" % (report, columns, page_size, page,
                                                      sort, -1 if desc else 1))
        if flt:
            q += "&filter=" + urllib.parse.quote(flt)
        j = _get(q)
        res = j.get("result") or {}
        data = res.get("data") or []
        if not data:
            break
        rows.extend(data)
        pages = res.get("pages") or 1
        if verbose and page % 20 == 1:
            print("  %s 第 %d/%s 页，累计 %d 行" % (report, page, pages, len(rows)), flush=True)
        if page >= int(pages):
            break
        page += 1
    return rows


def grab_margin():
    """两融市场汇总（日度）。保留金额类字段的原始单位（元）。"""
    rows = fetch_pages("RPTA_RZRQ_LSHJ", sort="DIM_DATE")
    out = {"dates": [], "rzye": [], "rzmre": [], "rzche": [], "ltsz": [],
           "rzyezb": [], "new": [], "pct": []}
    for r in sorted(rows, key=lambda x: x["DIM_DATE"]):
        dt = str(r["DIM_DATE"])[:10]
        out["dates"].append(dt)
        out["rzye"].append(_f(r.get("RZYE")))       # 融资余额（元）
        out["rzmre"].append(_f(r.get("RZMRE")))     # 融资买入额（元）
        out["rzche"].append(_f(r.get("RZCHE")))      # 融资偿还额（元）
        out["ltsz"].append(_f(r.get("LTSZ")))       # 流通市值（元）
        out["rzyezb"].append(_f(r.get("RZYEZB")))   # 融资余额占流通市值比（%）
        out["new"].append(_f(r.get("NEW")))         # 上证收盘
        out["pct"].append(_f(r.get("ZDF")))         # 上证涨跌幅（%）
    return out


def grab_north():
    """北向资金日度：按 MUTUAL_TYPE 分通道（1=沪股通, 3=深股通），单位万元。"""
    rows = fetch_pages("RPT_MUTUAL_DEAL_HISTORY", sort="TRADE_DATE")
    by = {}
    for r in rows:
        dt = str(r["TRADE_DATE"])[:10]
        t = str(r.get("MUTUAL_TYPE") or "")
        v = _f(r.get("NET_DEAL_AMT"))
        if t not in by:
            by[t] = {}
        if v is not None:
            by[t][dt] = v
    # 北向合计 = 沪股通(1) + 深股通(3)；两者都缺的日子不用
    dates = sorted(set(by.get("001", {})) | set(by.get("003", {})))
    tot = []
    for dt in dates:
        a = by.get("001", {}).get(dt)
        b = by.get("003", {}).get(dt)
        tot.append(None if (a is None and b is None) else (a or 0.0) + (b or 0.0))
    return {"dates": dates, "total": tot,
            "sh": [by.get("001", {}).get(d) for d in dates],
            "sz": [by.get("003", {}).get(d) for d in dates],
            "types_seen": sorted(by)}


def _f(x):
    try:
        if x is None:
            return None
        v = float(x)
        return v if v == v else None
    except Exception:                                # noqa: BLE001
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    os.makedirs(DATA, exist_ok=True)
    old = {}
    if os.path.exists(OUT_FP) and not a.full:
        old = json.load(open(OUT_FP, encoding="utf-8"))
        print("已有 %s：两融 %d 行、北向 %d 行（--full 可全量重抓）" % (
            OUT_FP, len(old.get("margin", {}).get("dates", [])),
            len(old.get("north", {}).get("dates", []))), flush=True)

    print("抓两融市场汇总 RPTA_RZRQ_LSHJ …", flush=True)
    margin = grab_margin()
    print("  两融 %d 行：%s → %s" % (len(margin["dates"]), margin["dates"][0], margin["dates"][-1]),
          flush=True)

    print("抓北向资金日度 RPT_MUTUAL_DEAL_HISTORY …", flush=True)
    north = grab_north()
    n_ok = sum(1 for v in north["total"] if v is not None)
    print("  北向 %d 个交易日（有值 %d）：%s → %s；通道=%s" % (
        len(north["dates"]), n_ok, north["dates"][0], north["dates"][-1],
        north.get("types_seen")), flush=True)

    payload = dict(margin=margin, north=north,
                   meta=dict(fetched_at=time.strftime("%Y-%m-%d %H:%M:%S"),
                             src=["RPTA_RZRQ_LSHJ", "RPT_MUTUAL_DEAL_HISTORY"],
                             unit_note="两融金额为元；北向 NET_DEAL_AMT 为万元",
                             pit="两融/北向均为收盘后公布，as_of=当日收盘可用"))
    tmp = OUT_FP + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False)
    os.replace(tmp, OUT_FP)
    print("已写入 %s（%.1f KB）" % (OUT_FP, os.path.getsize(OUT_FP) / 1024))


if __name__ == "__main__":
    import urllib.parse                                # noqa: E402  （quote 用）
    main()
