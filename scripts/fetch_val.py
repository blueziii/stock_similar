# -*- coding: utf-8 -*-
"""抓取全市场快照：总市值、流通市值、PE、PB（新浪行情）。"""
import json, os, time, urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
BASE = ("http://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        "Market_Center.getHQNodeData?page={p}&num=100&sort=symbol&asc=1&node=hs_a")

out = {}
for p in range(1, 80):
    u = BASE.format(p=p)
    for a in range(3):
        try:
            d = json.loads(urllib.request.urlopen(
                urllib.request.Request(u, headers=UA), timeout=25
            ).read().decode("utf-8", "ignore"))
            break
        except Exception:
            d = None
            time.sleep(1.5 * (a + 1))
    if not d:
        print("skip page", p)
        continue
    for r in d:
        out[r["symbol"]] = dict(
            name=r["name"], price=float(r["trade"] or 0),
            per=float(r["per"] or 0), pb=float(r["pb"] or 0),
            mktcap=float(r["mktcap"] or 0) / 10000.0,     # 万元 -> 亿元
            float_cap=float(r["nmc"] or 0) / 10000.0,
        )
    time.sleep(0.25)

json.dump(out, open(os.path.join(DATA, "valuation.json"), "w", encoding="utf-8"),
          ensure_ascii=False)
print("saved", len(out))
t = out.get("sz300979")
print("华利集团:", t)
