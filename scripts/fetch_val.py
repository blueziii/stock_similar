# -*- coding: utf-8 -*-
"""抓取全市场快照：总市值、流通市值、PE、PB（新浪行情）。

**必须带 `if __name__ == "__main__"` 保护**：这个文件原来所有抓取逻辑都写在模块级，
任何代码只要 `import fetch_val`（比如体检脚本逐个 import 全仓模块）就会真的去访问新浪、
写 737KB 的 `data/valuation.json`，还打印一堆 `skip page`——这就是它"没有任何引用"的真相。
另外写入改成原子（.tmp + replace），抓一半失败不会留下半截文件。
"""
import json
import os
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}
BASE = ("http://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
        "Market_Center.getHQNodeData?page={p}&num=100&sort=symbol&asc=1&node=hs_a")
PAGES = 80


def fetch(pages=PAGES, verbose=True):
    out = {}
    for p in range(1, pages):
        u = BASE.format(p=p)
        d = None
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
            if verbose:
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
    return out


def main(pages=PAGES):
    out = fetch(pages)
    if not out:
        print("一条都没抓到，保留原文件")
        return 1
    fp = os.path.join(DATA, "valuation.json")
    tmp = fp + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False)
    os.replace(tmp, fp)
    print("saved", len(out), "→", fp)
    return 0


if __name__ == "__main__":
    import sys
    raise SystemExit(main(int(sys.argv[1]) if len(sys.argv) > 1 else PAGES))
