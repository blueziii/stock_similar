# -*- coding: utf-8 -*-
"""用新浪「不复权周线/日线 + 复权因子」重建等比前复权数据（替代腾讯失真数据）。"""
import json, os, pickle, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120"}


def get(u, timeout=25, retries=3):
    for a in range(retries):
        try:
            return urllib.request.urlopen(
                urllib.request.Request(u, headers=UA), timeout=timeout
            ).read().decode("utf-8", "ignore")
        except Exception:
            time.sleep(0.3 * (a + 1))
    return None


# datalen 原来写死 1023 —— 这是接口的上限参数，直接导致：
#   日线只有 2022-09 以来约 1023 个交易日（4 年）
#   周线只有 2006-12 以来约 1023 周（20 年）
# 实测可以调到 8000，日线能拿到 6000+ 条（茅台 2001 年上市至今全历史）。
DLEN = {"d": 8000, "w": 4000}


def kline(sym, scale):
    n = DLEN["w"] if scale == 1200 else DLEN["d"]
    u = ("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
         f"CN_MarketData.getKLineData?symbol={sym}&scale={scale}&ma=no&datalen={n}")
    t = get(u)
    if not t or not t.strip().startswith("["):
        return []
    try:
        arr = json.loads(t)
    except Exception:
        return []
    out = []
    for r in arr:
        try:
            o, h, l, c = (float(r["open"]), float(r["high"]),
                          float(r["low"]), float(r["close"]))
        except Exception:
            continue
        if c > 0 and o > 0:
            out.append((r["day"], o, c, h, l, float(r.get("volume") or 0)))
    return out


def factor(sym):
    t = get(f"https://finance.sina.com.cn/realstock/company/{sym}/qfq.js")
    if not t:
        return []
    m = re.search(r"=\s*(\{.*\})", t, re.S)
    if not m:
        return []
    try:
        d = json.loads(m.group(1))
    except Exception:
        return []
    out = [(e["d"], float(e["f"])) for e in d["data"]]
    out.sort()
    return out


def adjust(rows, fac):
    """前复权价 = 不复权价 / f(t)，f 为 t 之后第一个事件的因子（最新事件后为 1）"""
    if not fac:
        return rows
    ds = [x[0] for x in fac]
    res = []
    j = 0
    n = len(fac)
    for d, o, c, h, l, v in rows:
        while j < n and ds[j] < d:
            j += 1
        f = fac[j][1] if j < n else 1.0
        if f <= 0:
            f = 1.0
        res.append((d, o / f, c / f, h / f, l / f, v))
    return res


def work(sym):
    wk = kline(sym, 1200)
    dy = kline(sym, 240)
    fa = factor(sym)
    if not wk and not dy:
        return sym, None
    return sym, {"w": adjust(wk, fa), "d": adjust(dy, fa), "f": fa}


def main(limit=None):
    uni = json.load(open(os.path.join(DATA, "universe.json"), encoding="utf-8"))
    syms = [u["s"] for u in uni]
    if limit:
        syms = syms[:limit]
    out, fail = {}, []
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        for i, (s, r) in enumerate(ex.map(work, syms), 1):
            if r:
                out[s] = r
            else:
                fail.append(s)
            if i % 200 == 0:
                print(f"{i}/{len(syms)} ok={len(out)} fail={len(fail)} "
                      f"{time.time()-t0:.0f}s", flush=True)
                pickle.dump(out, open(os.path.join(DATA, "sina_all.pkl"), "wb"))
    pickle.dump(out, open(os.path.join(DATA, "sina_all.pkl"), "wb"))
    print("done", len(out), "fail", len(fail), f"{time.time()-t0:.0f}s")


if __name__ == "__main__":
    main(int(sys.argv[1]) if len(sys.argv) > 1 else None)
