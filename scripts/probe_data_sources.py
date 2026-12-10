# -*- coding: utf-8 -*-
"""数据源可用性探针：这台机器上到底能拿到哪些数据（直连 + 本地代理各测一次）。

只看"HTTP 200 + 返回内容像不像数据"，不做解析。
"""
import sys, io, gzip, json, time
import urllib.request

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")

UA = ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
      "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")

TARGETS = [
    ("sina-日线(可回溯)", "https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
     "CN_MarketDataService.getKLineData?symbol=sh600000&scale=240&ma=no&datalen=1200"),
    ("netease-历史CSV(1990起)", "http://quotes.money.163.com/service/chddata.html?code=0600000"
     "&start=20050101&end=20261231&fields=TCLOSE;HIGH;LOW;TOPEN;LCLOSE;VOTURNOVER;VATURNOVER"),
    ("tencent-日线qfq", "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=sh600000,day,"
     "2005-01-01,2026-12-10,640,qfq"),
    ("eastmoney-5分钟K线", "https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=1.600000"
     "&fields1=f1,f2,f3,f4,f5&fields2=f51,f52,f53,f54,f55,f56,f57&klt=5&fqt=1&beg=0&end=20500101&lmt=1000"),
    ("eastmoney-1分钟K线", "https://push2his.eastmoney.com/api/qt/stock/kline/get?secid=1.600000"
     "&fields1=f1,f2&fields2=f51,f52,f53&klt=1&fqt=1&beg=0&end=20500101&lmt=500"),
    ("eastmoney-北向资金", "https://datacenter-web.eastmoney.com/api/data/v1/get?"
     "reportName=RPT_MUTUAL_DEAL_HISTORY&columns=ALL&pageSize=5&sortColumns=TRADE_DATE"
     "&sortTypes=-1&source=WEB&client=WEB"),
    ("eastmoney-个股两融", "https://datacenter-web.eastmoney.com/api/data/v1/get?"
     "reportName=RPTA_WEB_RZRQ_GGMX&columns=ALL&pageSize=5&sortColumns=DATE&sortTypes=-1"
     "&source=WEB&client=WEB"),
    ("eastmoney-股东户数", "https://datacenter-web.eastmoney.com/api/data/v1/get?"
     "reportName=RPT_HOLDERNUMLATEST&columns=ALL&pageSize=5&source=WEB&client=WEB"),
    ("eastmoney-龙虎榜", "https://datacenter-web.eastmoney.com/api/data/v1/get?"
     "reportName=RPT_DAILYBILLBOARD_DETAILSNEW&columns=ALL&pageSize=5&source=WEB&client=WEB"),
    ("tencent-5分钟", "https://web.ifzq.gtimg.cn/appstock/app/kline/mkline?param=sh600000,m5,,320"),
    ("中证指数-历史(网易)", "http://quotes.money.163.com/service/chddata.html?code=0000001"
     "&start=20050101&end=20261231&fields=TCLOSE;HIGH;LOW;TOPEN;VOTURNOVER"),
]


def fetch(url, proxy=None, timeout=12):
    req = urllib.request.Request(url, headers={"User-Agent": UA,
                                               "Referer": "https://finance.sina.com.cn/"})
    if proxy:
        op = urllib.request.build_opener(urllib.request.ProxyHandler(
            {"http": proxy, "https": proxy}))
    else:
        op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.time()
    with op.open(req, timeout=timeout) as r:
        raw = r.read()
        if r.headers.get("Content-Encoding") == "gzip":
            raw = gzip.decompress(raw)
        return r.status, len(raw), raw, time.time() - t0


def main():
    for name, url in TARGETS:
        for tag, proxy in (("直连", None), ("代理", "http://127.0.0.1:7897")):
            try:
                st, n, raw, dt = fetch(url, proxy)
                txt = raw[:160].decode("utf-8", "replace").replace("\n", " ")
                print("%-22s %-4s %s %7dB %4.1fs | %s" % (name, tag, st, n, dt, txt[:110]))
            except Exception as e:
                print("%-22s %-4s FAIL %s" % (name, tag, type(e).__name__ + ": " + str(e)[:70]))


if __name__ == "__main__":
    main()

