# -*- coding: utf-8 -*-
"""抓全市场**季度财务主要指标**（东财 F10），供"基本面能不能带来质变"的实验用。

为什么值得抓
------------
仓库里所有特征都是量价 + 公告事件，**从来没有过基本面**。而"未来 6~12 个月谁更强"
这个横截面问题，理论上正是基本面最该有信息的地方（ROE、增速、毛利、杠杆、研发）。
另外它自带 `NOTICE_DATE`（公告日），可以做到**严格 PIT**——只用当时已经披露的报表。

数据源
------
    RPT_F10_FINANCE_MAINFINADATA    每只股票一次请求（pageSize=100，覆盖 2018 至今）
    165 个字段，这里只留 26 个有解释力的（其余是行业专属，银行/保险/证券各一套）

PIT 纪律
--------
  · 每期报表存 `REPORT_DATE`（报告期）与 `NOTICE_DATE`（公告日）；
  · 使用时只允许用 `NOTICE_DATE <= as_of` 的最新一期；
  · 并在实验里额外做"公告日后至少 1 个交易日"的保守版本对照（防止"当天披露当天用"）。

用法：
    python scripts/fetch_fundamentals.py --n 0        # 0 = 全市场
    python scripts/fetch_fundamentals.py --n 500
"""
import os
import sys
import json
import time
import argparse
import urllib.parse
import urllib.request

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

OUT_FP = os.path.join(ROOT, "data", "fundamentals.json")
UA = {"User-Agent": ("Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                     "(KHTML, like Gecko) Chrome/120.0 Safari/537.36")}
BASE = ("https://datacenter-web.eastmoney.com/api/data/v1/get?"
        "reportName=RPT_F10_FINANCE_MAINFINADATA&columns=ALL&pageSize=50"
        "&source=WEB&client=WEB&sortColumns=REPORT_DATE&sortTypes=-1")

# 只留"跨行业可比 + 有经济含义"的字段
KEEP = {
    "EPSJB": "eps", "BPS": "bps", "MGJYXJJE": "cfps",
    "TOTALOPERATEREVE": "rev", "PARENTNETPROFIT": "np",
    "TOTALOPERATEREVETZ": "rev_yoy", "PARENTNETPROFITTZ": "np_yoy",
    "KCFJCXSYJLRTZ": "npdedt_yoy",
    "ROEJQ": "roe", "ROEKCJQ": "roe_dedt", "ROEJQTZ": "roe_yoy",
    "ZZCJLL": "roa", "XSJLL": "npm", "XSMLL": "gpm",
    "ZCFZL": "lev", "LD": "current_ratio", "SD": "quick_ratio", "CASH_RATIO": "cash_ratio",
    "JYXJLYYSR": "ocf_ratio", "YSZKYYSR": "ar_to_rev",
    "ZZCZZTS": "asset_turn_days", "CHZZTS": "inv_turn_days",
    "DJD_TOI_YOY": "q_rev_yoy", "DJD_DPNP_YOY": "q_np_yoy",
    "DJD_TOI_QOQ": "q_rev_qoq", "DJD_DPNP_QOQ": "q_np_qoq",
    "RDEXPEND": "rnd", "TOTAL_SHARE": "shares",
    "ROIC": "roic", "TOTALOPER_RATIO": "cost_ratio",
}


def _num(x):
    try:
        if x is None or x == "":
            return None
        return float(x)
    except Exception:                                # noqa: BLE001
        return None


def _secucode(code):
    if code.startswith("sh"):
        return code[2:] + ".SH"
    if code.startswith("sz"):
        return code[2:] + ".SZ"
    return None


def fetch_one(code, tries=3, timeout=25):
    sc = _secucode(code)
    if sc is None:
        return None
    flt = '(SECUCODE="%s")(REPORT_DATE>=\'2017-01-01\')' % sc
    u = BASE + "&filter=" + urllib.parse.quote(flt)
    last = None
    for k in range(tries):
        try:
            r = urllib.request.urlopen(urllib.request.Request(u, headers=UA), timeout=timeout)
            j = json.loads(r.read().decode("utf-8", "replace"))
            if not j.get("success", True):
                # 东财 pageSize>50 会回 9701「服务器繁忙」；这里把非 success 也当重试信号
                raise RuntimeError(str(j.get("message"))[:40])
            rows = ((j.get("result") or {}).get("data")) or []
            out = []
            for row in rows:
                rec = dict(rd=str(row.get("REPORT_DATE") or "")[:10],
                           nd=str(row.get("NOTICE_DATE") or "")[:10])
                if not rec["rd"] or not rec["nd"]:
                    continue
                for k_src, k_dst in KEEP.items():
                    rec[k_dst] = _num(row.get(k_src))
                out.append(rec)
            return sorted(out, key=lambda x: x["rd"])
        except Exception as e:                       # noqa: BLE001
            last = e
            time.sleep(1.0 * (k + 1))
    raise RuntimeError(str(last)[:80])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=0, help="0 = 全市场")
    ap.add_argument("--sleep", type=float, default=0.18)
    a = ap.parse_args()
    from trend.data import TrendData
    d = TrendData("d").d
    codes = [c for c in d.codes if c.startswith(("sh", "sz"))]
    if a.n and a.n < len(codes):
        rng = np.random.default_rng(20261210)
        codes = sorted(rng.choice(codes, size=a.n, replace=False).tolist())
    store = {}
    if os.path.exists(OUT_FP):
        store = json.load(open(OUT_FP, encoding="utf-8"))
        print("已有 %d 只，继续补齐" % len(store))
    t0 = time.time()
    ok = fail = 0
    for n, code in enumerate(codes, 1):
        if code in store:
            continue
        try:
            rows = fetch_one(code)
            if rows:
                store[code] = rows
                ok += 1
            else:
                fail += 1
        except Exception as e:                       # noqa: BLE001
            fail += 1
            if fail <= 5:
                print("  %s 失败：%s" % (code, str(e)[:60]), flush=True)
        if n % 100 == 0:
            el = time.time() - t0
            print("  进度 %d/%d（成功 %d 失败 %d），已用 %.0fs，预计还需 %.0fs" % (
                n, len(codes), ok, fail, el, el / n * (len(codes) - n)), flush=True)
            tmp = OUT_FP + ".tmp"
            json.dump(store, open(tmp, "w", encoding="utf-8"), ensure_ascii=False)
            os.replace(tmp, OUT_FP)
        time.sleep(a.sleep)
    json.dump(store, open(OUT_FP, "w", encoding="utf-8"), ensure_ascii=False)
    nq = int(np.median([len(v) for v in store.values()])) if store else 0
    print("完成：%d 只（中位期数 %d），失败 %d，用时 %.0fs → %s" % (
        len(store), nq, fail, time.time() - t0, OUT_FP))


if __name__ == "__main__":
    main()

