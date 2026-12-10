# -*- coding: utf-8 -*-
"""抓一小批股票的 **5 分钟线**，用来检验"分钟级已实现波动能不能把区间压窄"。

为什么要这一步
--------------
带宽 = z_k · σ · √k。z_k 由名义覆盖率决定、k 由期限决定，**唯一能压的是 σ**。
`scripts/band_sigma_test.py` 已经证明：换 HAR、换 Parkinson/Garman–Klass（用 OHLC）
都只把带宽压 3~4%，而且 Winkler 略差。剩下的唯一可能来源是**分钟级已实现波动（RV）**——
它用的是当天全部价格路径，而不是收盘价两点。

范围控制
--------
先在**120 只样本股 × 约 18 个月**上验证（约 1500 次请求、10 分钟），通过再全市场抓。
样本按固定 seed 抽，保证可复现。

用法：
    python scripts/fetch_minute_sample.py --n 120 --days 360
    python scripts/fetch_minute_sample.py --n 120 --check     # 只看已有数据
"""
import os
import sys
import json
import time
import argparse
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

OUT = os.path.join(ROOT, "data", "minute_sample")
UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/120.0 Safari/537.36"),
      "Referer": "https://quote.eastmoney.com/"}
BASE = ("https://push2his.eastmoney.com/api/qt/stock/kline/get?"
        "fields1=f1,f2,f3,f4,f5&fields2=f51,f52,f53,f54,f55,f56,f57&klt=5&fqt=1")


def secid(code):
    """sh600000 → 1.600000；sz000001 → 0.000001；bj* 不抓。"""
    if code.startswith("sh"):
        return "1." + code[2:]
    if code.startswith("sz"):
        return "0." + code[2:]
    return None


def _get(url, tries=4, timeout=25):
    last = None
    for k in range(tries):
        try:
            r = urllib.request.urlopen(urllib.request.Request(url, headers=UA), timeout=timeout)
            return json.loads(r.read().decode("utf-8", "replace"))
        except Exception as e:                        # noqa: BLE001
            last = e
            time.sleep(1.2 * (k + 1))
    raise RuntimeError(str(last))


def fetch_one(code, want_days=360, verbose=False):
    sid = secid(code)
    if sid is None:
        return None
    rows, end = [], "20500101"
    got_days = 0
    while got_days < want_days:
        url = "%s&secid=%s&beg=0&end=%s&lmt=1000" % (BASE, sid, end)
        j = _get(url)
        data = (j or {}).get("data") or {}
        ks = data.get("klines") or []
        if not ks:
            break
        rows = ks + rows
        first_day = ks[0].split(",")[0][:10]
        got_days = len({r.split(",")[0][:10] for r in rows})
        end = first_day.replace("-", "")          # 往前翻：end 设成最早那一天
        if verbose:
            print("    %s 已取 %d 天（最早 %s）" % (code, got_days, first_day), flush=True)
        if got_days >= want_days or len(ks) < 100:
            break
        time.sleep(0.15)
    if not rows:
        return None
    ts, o, c, h, l, v = [], [], [], [], [], []
    for r in rows:
        p = r.split(",")
        if len(p) < 7:
            continue
        ts.append(p[0])
        o.append(float(p[1]))
        c.append(float(p[2]))
        h.append(float(p[3]))
        l.append(float(p[4]))
        v.append(float(p[5]))
    return dict(ts=np.array(ts), o=np.array(o), c=np.array(c),
                h=np.array(h), l=np.array(l), v=np.array(v))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--days", type=int, default=360)
    ap.add_argument("--check", action="store_true")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)

    from trend.data import TrendData
    td = TrendData("d")
    d = td.d
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(20261210)
    need = d.T * 0.98
    full = [c for c in codes if np.isfinite(d.Lg[:, list(d.codes).index(c)]).sum() >= need] \
        if False else None
    # 用向量化筛"几乎全历史"的股票，避免逐只 index() 太慢
    cnt = np.isfinite(d.Lg).sum(axis=0)
    ok = np.array([c.startswith(("sh", "sz")) for c in d.codes]) & (cnt >= need)
    pool = [d.codes[k] for k in np.flatnonzero(ok)]
    pick = sorted(rng.choice(pool, size=min(a.n, len(pool)), replace=False).tolist())
    if a.check:
        have = [f[:-4] for f in os.listdir(OUT) if f.endswith(".npz")]
        print("已有 %d 只：%s …" % (len(have), ", ".join(have[:5])))
        return

    t0 = time.time()
    done, fail = 0, 0
    meta = {}
    for n, code in enumerate(pick, 1):
        fp = os.path.join(OUT, code + ".npz")
        if os.path.exists(fp):
            done += 1
            continue
        try:
            b = fetch_one(code, want_days=a.days)
            if b is None:
                fail += 1
                continue
            np.savez_compressed(fp, **b)
            meta[code] = dict(n=len(b["ts"]), first=str(b["ts"][0]), last=str(b["ts"][-1]))
            done += 1
        except Exception as e:                        # noqa: BLE001
            fail += 1
            print("  %s 失败：%s" % (code, str(e)[:60]), flush=True)
        if n % 10 == 0:
            el = time.time() - t0
            print("  进度 %d/%d，成功 %d 失败 %d，已用 %.0fs（预计还需 %.0fs）" % (
                n, len(pick), done, fail, el, el / max(1, n) * (len(pick) - n)), flush=True)
        time.sleep(0.1)
    mp = os.path.join(OUT, "_meta.json")
    old = {}
    if os.path.exists(mp):
        old = json.load(open(mp, encoding="utf-8"))
    old.update(meta)
    json.dump(old, open(mp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("完成：成功 %d 失败 %d，用时 %.0fs，目录 %s" % (done, fail, time.time() - t0, OUT))


if __name__ == "__main__":
    main()
