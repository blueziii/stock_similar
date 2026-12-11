# -*- coding: utf-8 -*-
"""用腾讯/东财兜底补齐"新浪还没刷新出来的最新日线"。

为什么需要
----------
项目主源是新浪（`fetch_sina_all.py`，全市场 + 前复权因子）。但新浪的日 K 接口
**当天收盘后往往要滞后一段时间**才出现当天那根（2026-12-11 收盘后实测：新浪仍停在
12-10，腾讯和东财都已经有 12-11）。于是"更新数据"跑完，页面还显示昨天的日期。

本脚本只做一件事：把 `sina_all.pkl` 里每只股票 `d` 的最后日期，用备用源的**当日涨跌幅**
往后补到备用源能提供的最新日期。周线/月线不在这里改——它们的聚合在 `build_cache_v2.py` 里。

数据源优先级（2026-12-11 实测）
    · 腾讯 `web.ifzq.gtimg.cn/appstock/app/fqkline/get`（前复权日线，稳定、快）
    · 东财 `push2his...`（数据全，但当天抓太多会被临时限流 RemoteDisconnected）
两个都不改价格水平，只取涨跌幅。

为什么用"收益率"补而不是直接抄备用源价格
------------------------------------
新浪是前复权（以最新价为基准），腾讯/东财的前复权基准日不同，两者的**价格水平**
不能混用（会接出一条假跳空）。但同一天的比值 `close_t / close_{t-1}` 在各源里一致，
所以：`sina_new = sina_last * (src_close_new / src_close_last)`，
open/high/low 同比例缩放，成交量直接取备用源。这样只引入真实涨跌，不引入复权基准差异。

用法：
    python scripts/patch_latest_from_em.py            # 补到最新（默认最多补 5 天）
    python scripts/patch_latest_from_em.py --dry      # 只看会补哪些，不写文件
    python scripts/patch_latest_from_em.py --src tencent|eastmoney
"""
import os
import sys
import json
import time
import argparse
import urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
PKL = os.path.join(ROOT, "data", "sina_all.pkl")
UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
      "Referer": "https://quote.eastmoney.com/"}
BASE = ("https://push2his.eastmoney.com/api/qt/stock/kline/get?"
        "fields1=f1,f2&fields2=f51,f52,f53,f54,f55,f56&klt=101&fqt=1")


def secid(code):
    if code.startswith("sh"):
        return "1." + code[2:]
    if code.startswith("sz"):
        return "0." + code[2:]
    if code.startswith("bj"):
        return "0." + code[2:]
    return None


def fetch_em(code, lmt=8, tries=3, timeout=20):
    sid = secid(code)
    if not sid:
        return None
    u = "%s&secid=%s&beg=0&end=20500101&lmt=%d" % (BASE, sid, lmt)
    last = None
    for k in range(tries):
        try:
            r = urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=timeout)
            j = json.loads(r.read().decode("utf-8", "replace"))
            ks = ((j.get("data") or {}).get("klines")) or []
            out = []
            for row in ks:
                p = row.split(",")
                # f51 日期, f52 开, f53 收, f54 高, f55 低, f56 量
                out.append((p[0], float(p[1]), float(p[2]), float(p[3]), float(p[4]), float(p[5])))
            return out
        except Exception as e:                             # noqa: BLE001
            last = e
            time.sleep(0.8 * (k + 1))
    return None


TX = "https://web.ifzq.gtimg.cn/appstock/app/fqkline/get?param=%s,day,,,%d,qfq"
UA_TX = dict(UA)
UA_TX["Referer"] = "https://gu.qq.com/"


def fetch_tx(code, lmt=8, tries=3, timeout=15):
    """腾讯前复权日线：[[date, open, close, high, low, volume], ...]（量单位=手）。"""
    if not code.startswith(("sh", "sz", "bj")):
        return None
    u = TX % (code, max(6, lmt))
    last = None
    for k in range(tries):
        try:
            r = urllib.request.urlopen(urllib.request.Request(u, headers=UA_TX), timeout=timeout)
            j = json.loads(r.read().decode("utf-8", "replace"))
            blk = (j.get("data") or {}).get(code) or {}
            arr = blk.get("qfqday") or blk.get("day") or []
            out = []
            for row in arr:
                if len(row) < 6:
                    continue
                out.append((row[0], float(row[1]), float(row[2]), float(row[3]),
                            float(row[4]), float(row[5]) * 100.0))
            return out
        except Exception as e:                             # noqa: BLE001
            last = e
            time.sleep(0.6 * (k + 1))
    return None


def fetch_src(code, src, lmt):
    if src == "tencent":
        r = fetch_tx(code, lmt=lmt)
        if r:
            return r
        return fetch_em(code, lmt=lmt)          # 腾讯缺（如部分北交所）时回退东财
    r = fetch_em(code, lmt=lmt)
    if r:
        return r
    return fetch_tx(code, lmt=lmt)


def iso_week_key(ds):
    import datetime
    y, m, dd = int(ds[0:4]), int(ds[5:7]), int(ds[8:10])
    return datetime.date(y, m, dd).isocalendar()[:2]


def sync_weekly(rec):
    """把 pkl 里的 'w' 与 'd' 对齐（周线缓存是直接读 'w' 的，不补就会停在昨天）。

    口径沿用新浪：一根周线定在**该周最后一个交易日**，open 取周内第一根日线开盘，
    close 取最后一根收盘，high/low 取周内极值，volume 取周内合计。
    幂等：只有 `d` 的最后日期晚于 `w` 的最后日期时才动。
    """
    d = rec.get("d") or []
    w = rec.get("w") or []
    if not d or not w:
        return False
    last_d = d[-1][0]
    if last_d <= w[-1][0]:
        return False
    key = iso_week_key(last_d)
    rows = [r for r in d if iso_week_key(r[0]) == key]
    if not rows:
        return False
    bar = (rows[-1][0], rows[0][1], rows[-1][2],
           max(r[3] for r in rows), min(r[4] for r in rows), sum(r[5] for r in rows))
    if iso_week_key(w[-1][0]) == key:
        w[-1] = bar                      # 同一周：覆盖（原来只到昨天）
    else:
        w.append(bar)                    # 跨周：新增
    rec["w"] = w
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-days", type=int, default=5)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--src", default="tencent", choices=["tencent", "eastmoney"])
    # --sync-only：完全不联网，只用 pkl 里的 d 把 w 拉齐（日线已补过时可秒级修复）
    ap.add_argument("--sync-only", action="store_true")
    a = ap.parse_args()

    import pickle
    t0 = time.time()
    print("读 %s …" % PKL, flush=True)
    data = pickle.load(open(PKL, "rb"))
    codes = sorted(data.keys())
    print("共 %d 只" % len(codes), flush=True)

    stats = dict(checked=0, patched=0, same=0, failed=0, gained=0)
    detail = []

    def work(code):
        rec = data.get(code) or {}
        d = rec.get("d") or []
        if not d:
            return (code, None, "no-hist")
        last_date, last_o, last_c, last_h, last_l, last_v = d[-1][:6]
        em = fetch_src(code, a.src, max(6, a.max_days + 3))
        if not em:
            return (code, None, "fetch-fail")
        em = sorted(em, key=lambda x: x[0])
        by_date = {r[0]: r for r in em}
        if last_date not in by_date:
            return (code, None, "gap")
        base = by_date[last_date]
        new_rows = [r for r in em if r[0] > last_date][: a.max_days]
        if not new_rows:
            return (code, [], "same")
        out = []
        prev_c = base[2]                     # 东财在 last_date 的收盘
        for (dt, o, c, h, l, v) in new_rows:
            if prev_c <= 0 or c <= 0:
                return (code, None, "bad-price")
            ratio = c / prev_c                # 当日真实涨跌（两源一致）
            f = last_c * ratio                # 把"今日价"换算到新浪的复权基准
            sc = 1.0 if abs(c - 0) < 1e-12 else (f / c)
            out.append((dt, round(o * sc, 6), round(f, 6), round(h * sc, 6), round(l * sc, 6), v))
            prev_c = c
        return (code, out, "ok")

    if a.sync_only:
        n_sync = sum(1 for code in codes if sync_weekly(data[code]))
        print("离线周线同步：%d 只" % n_sync, flush=True)
        if n_sync and not a.dry:
            tmp = PKL + ".tmp"
            pickle.dump(data, open(tmp, "wb"), protocol=4)
            os.replace(tmp, PKL)
            print("已写回 %s" % PKL)
        return 0

    with ThreadPoolExecutor(max_workers=a.workers) as ex:
        for n, (code, new_rows, why) in enumerate(ex.map(work, codes), 1):
            stats["checked"] += 1
            if why == "ok" and new_rows:
                stats["patched"] += 1
                stats["gained"] += len(new_rows)
                data[code]["d"] = list(data[code]["d"]) + new_rows
                if len(detail) < 8:
                    detail.append((code, data[code]["d"][-2][0], new_rows[-1][0], len(new_rows)))
            elif why == "same":
                stats["same"] += 1
            elif why == "fetch-fail":
                stats["failed"] += 1
            if n % 500 == 0:
                print("  %d/%d，已补 %d 只（%d 根），失败 %d，%.0fs" % (
                    n, len(codes), stats["patched"], stats["gained"], stats["failed"],
                    time.time() - t0), flush=True)

    # 周线同步：即使日线已经是新的（上次只补了 d），这里也把 w 拉齐
    wsync = sum(1 for code in codes if sync_weekly(data[code]))
    print("周线同步 %d 只" % wsync, flush=True)
    print("检查 %d 只：补了 %d 只共 %d 根，本来最新 %d，失败 %d，用时 %.0fs" % (
        stats["checked"], stats["patched"], stats["gained"], stats["same"],
        stats["failed"], time.time() - t0), flush=True)
    for c, before, after, n in detail:
        print("   例：%s %s → %s（+%d 根）" % (c, before, after, n))
    if a.dry:
        print("（--dry：未写文件）")
        return 0
    if stats["patched"] == 0 and wsync == 0:
        print("没有需要补的数据")
        return 0
    tmp = PKL + ".tmp"
    pickle.dump(data, open(tmp, "wb"), protocol=4)
    os.replace(tmp, PKL)
    print("已写回 %s（原子替换）" % PKL)
    return 0


if __name__ == "__main__":
    sys.exit(main())




