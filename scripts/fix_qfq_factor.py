# -*- coding: utf-8 -*-
"""一次性修复：把 `sina_all.pkl` 里的前复权价按正确的因子口径重算（不联网）。

## 背景

`scripts/fetch_sina_all.py` 的 `adjust()` 曾经取"第一个 >= 当日"的复权因子，
等于把每一段的除数**提前了一个事件**（详见 docs/audit-2026-12-09.md P0-1）。
后果：除权当天的跳空没被消掉，反而在下一个事件日凭空补出一个反向跳变，
全市场日线里留下 4,958 个超过 30% 涨跌停的"不可能跳变"。

代码已修，但已经落盘的 `sina_all.pkl` 里存的是**错口径的复权价**，必须重算。
不必重新抓新浪：pkl 里同时存了当初用的因子表 `f`，
所以 `不复权价 = 复权价 × 旧因子`，再用正确因子除回去即可精确还原。

## 用法

    python scripts/fix_qfq_factor.py --dry-run     # 只统计，不写盘
    python scripts/fix_qfq_factor.py               # 写盘（先备份 .bak-qfq1）

幂等：修过的记录会打 `"qfq": "v2"` 标记，再跑一次会直接跳过。
"""
import argparse
import bisect
import os
import pickle
import shutil
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
PKL = os.path.join(DATA, "sina_all.pkl")
MARK = "v2"
MAX_LOG_RET = 0.27          # 超过 30% 涨跌停的日收益 = 交易所不可能出现的跳变


def _factors(fac):
    ds = [x[0] for x in fac]
    fs = [x[1] for x in fac]
    return ds, fs


def _f_old(d, ds, fs):
    """旧（错）口径：第一个 >= d 的事件因子，没有则 1.0。用于反推不复权价。"""
    j = bisect.bisect_left(ds, d)
    f = fs[j] if j < len(fs) else 1.0
    return f if f > 0 else 1.0


def _f_new(d, ds, fs):
    """正确口径：最后一个 <= d 的事件因子；早于第一个事件用表首。"""
    j = bisect.bisect_right(ds, d) - 1
    f = fs[j] if j >= 0 else fs[0]
    return f if f > 0 else 1.0


def refit_rows(rows, fac):
    """把一串 (date, o, c, h, l, v) 从旧口径换算到新口径。返回 (新行, 变动行数)。"""
    if not rows or not fac:
        return rows, 0
    ds, fs = _factors(fac)
    out = []
    changed = 0
    for r in rows:
        d, o, c, h, l = r[0], r[1], r[2], r[3], r[4]
        fo = _f_old(d, ds, fs)
        fn = _f_new(d, ds, fs)
        if fo == fn or c <= 0:
            out.append(r)                     # 这一段两种口径一样，原样保留（不吃浮点误差）
            continue
        k = fo / fn                           # 复权价 × fo = 不复权价；再 ÷ fn
        out.append((d, o * k, c * k, h * k, l * k) + tuple(r[5:]))
        changed += 1
    return out, changed


def bad_jumps(rows, thr=MAX_LOG_RET, start=None, max_gap_days=None):
    """|对数收益| > thr 的个数。只统计"相邻两根"（可按日期间隔过滤）的跳变。

    max_gap_days：只算间隔不超过这么多自然日的一对（排除停牌/长期缺数据造成的合理跳空）。
    start：只算该日期（含）之后的。
    """
    if not rows or len(rows) < 2:
        return 0
    import datetime
    n = 0
    prev_d, prev_c = None, None
    for r in rows:
        d, c = r[0], r[2]
        if start and d < start:
            prev_d, prev_c = d, c
            continue
        if prev_d is not None and c > 0 and prev_c > 0:
            if max_gap_days is None:
                keep = True
            else:
                try:
                    keep = (datetime.date.fromisoformat(d[:10])
                            - datetime.date.fromisoformat(prev_d[:10])).days <= max_gap_days
                except Exception:
                    keep = False
            if keep and abs(np.log(c / prev_c)) > thr:
                n += 1
        prev_d, prev_c = d, c
    return n


def series_stats(v, key, thr, start=None, max_gap_days=None):
    """（保留给排查用）单只股票某个序列的跳变计数。"""
    return bad_jumps(v.get(key) or [], thr=thr, start=start, max_gap_days=max_gap_days)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--keep-backup", default="bak-qfq1")
    ap.add_argument("--top", type=int, default=8, help="打印变动最大的几只")
    a = ap.parse_args()

    t0 = time.time()
    print("读 %s …" % PKL, flush=True)
    raw = pickle.load(open(PKL, "rb"))
    print("  %d 只，用时 %.0fs" % (len(raw), time.time() - t0), flush=True)

    done = sum(1 for v in raw.values() if v and v.get("qfq") == MARK)
    if done:
        print("已有 %d 只标记为 %s，本次跳过它们" % (done, MARK))

    bad = {"d": [0, 0], "w": [0, 0]}      # key -> [修前, 修后]
    n_stock_changed = 0
    n_rows_changed = 0
    worst = []
    thr = {"d": 0.27, "w": 0.48}          # 日线：30% 涨跌停；周线：5 个连续涨停 ≈ 61%
    gap = {"d": 5, "w": 10}               # 超过这个间隔就当停牌/缺数据造成的合理跳空
    for s, v in raw.items():
        if not v or v.get("qfq") == MARK:
            continue
        fac = v.get("f") or []
        ch = 0
        for key in ("d", "w"):
            rows = v.get(key) or []
            if not rows:
                continue
            bad[key][0] += bad_jumps(rows, thr[key], start="2019-01-01", max_gap_days=gap[key])
            new, c = refit_rows(rows, fac)
            v[key] = new
            ch += c
            bad[key][1] += bad_jumps(new, thr[key], start="2019-01-01", max_gap_days=gap[key])
        if ch:
            n_stock_changed += 1
            n_rows_changed += ch
            worst.append((ch, s))
        v["qfq"] = MARK
    worst.sort(reverse=True)
    print("\n改动 %d 只 / %d 行（总 %d 行）" % (n_stock_changed, n_rows_changed,
                                             sum(len(v.get('d') or []) + len(v.get('w') or [])
                                                 for v in raw.values() if v)))
    print("「交易规则上不可能出现」的相邻跳变（2019 年后，已排除停牌跳空）：")
    print("  日线 |对数收益|>0.27（超过 30%% 涨跌停）：%d → %d" % tuple(bad["d"]))
    print("  周线 |对数收益|>0.48（超过 61%% 单周）  ：%d → %d" % tuple(bad["w"]))
    print("变动最大的 %d 只：%s" % (a.top, ", ".join("%s(%d 行)" % (s, c) for c, s in worst[:a.top])))

    if a.dry_run:
        print("\n--dry-run：未写盘。")
        return 0

    bak = os.path.join(DATA, "sina_all.pkl." + a.keep_backup)
    if not os.path.exists(bak):
        print("\n备份 → %s" % bak, flush=True)
        shutil.copy2(PKL, bak)
    else:
        print("\n备份已存在，保留：%s" % bak)
    tmp = PKL + ".tmp"
    print("写盘 → %s" % tmp, flush=True)
    with open(tmp, "wb") as fh:
        pickle.dump(raw, fh, protocol=4)
    os.replace(tmp, PKL)
    print("已替换 %s（%.0f MB，用时 %.0fs）"
          % (PKL, os.path.getsize(PKL) / 1e6, time.time() - t0), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
