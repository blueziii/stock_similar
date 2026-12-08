# -*- coding: utf-8 -*-
"""公告事件的特征化（第四层）：把「业绩预告」变成 as_of 时点可用的数值特征。

铁律：只用 `ann_date <= as_of` 的事件（公告时间就是市场第一次知道的时间），
不看报告期，也不看"是不是最终修订版"以外的信息。`IS_LATEST` 只用来做去重标记。

特征（D 组）：
    ev_net90     近 90 天事件净强度 Σ(sign × strength)
    ev_cnt90     近 90 天事件条数
    ev_pos90/neg90 正/负向条数
    ev_net180    近 180 天净强度
    ev_last_sign 最近一次事件的符号
    ev_last_str  最近一次事件的强度
    ev_days      距最近一次事件的天数（无事件 = 999）
"""
import os
import json

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_PATH = os.path.join(ROOT, "data", "events", "forecast.jsonl")

FEATURES = ("ev_net90", "ev_cnt90", "ev_pos90", "ev_neg90",
            "ev_net180", "ev_last_sign", "ev_last_str", "ev_days")


def _code6(code):
    """我们的代码是 sh600000 / sz000001，事件里是 600000 → 统一成 6 位。"""
    c = str(code)
    return c[-6:] if len(c) > 6 else c


def _norm_date(s):
    """把 K 线的日期口径（周线 2026W48 / 月线 2026-12 / 日线 2026-12-04）统一成 YYYY-MM-DD。

    周线取该周最后一个交易日（ISO 周五），月线取月末附近；都只用于"公告时间 <= as_of"的比较。
    """
    s = str(s)
    if "W" in s:                       # 2026W48
        import datetime
        y, w = s.split("W")
        return datetime.date.fromisocalendar(int(y), int(w), 5).isoformat()
    if len(s) == 7:                    # 2026-12
        return s + "-28"
    return s[:10]


def _d2i(s):
    """'2024-12-31' → 天数（int），只为比较和窗口计算。"""
    s = _norm_date(s)
    y, m, d = s[:4], s[5:7], s[8:10]
    return int(y) * 372 + int(m) * 31 + int(d)


class EventBook:
    def __init__(self, path=DEFAULT_PATH):
        self.ok = False
        self.d = {}
        if not os.path.exists(path):
            return
        tmp = {}
        with open(path, encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                r = json.loads(line)
                if not r.get("ann_date"):
                    continue
                tmp.setdefault(_code6(r["code6"]), []).append(r)
        for c, rows in tmp.items():
            rows.sort(key=lambda x: x["ann_date"])
            self.d[c] = dict(
                days=np.array([_d2i(x["ann_date"]) for x in rows]),
                sign=np.array([x["sign"] for x in rows], dtype=float),
                str_=np.array([float(x["strength"] or 0) for x in rows], dtype=float),
            )
        self.ok = bool(self.d)

    def features(self, code, as_of_date):
        """返回该股在 as_of 时点的事件特征（无事件则全 0 / ev_days=999）。"""
        z = dict.fromkeys(FEATURES, 0.0)
        z["ev_days"] = 999.0
        if not self.ok:
            return z
        e = self.d.get(_code6(code))
        if e is None:
            return z
        di = _d2i(as_of_date)
        days, sg, st = e["days"], e["sign"], e["str_"]
        hi = np.searchsorted(days, di, side="right")      # 只算公告时间 <= as_of
        if hi == 0:
            return z
        lo90 = np.searchsorted(days[:hi], di - 90, side="right")
        lo180 = np.searchsorted(days[:hi], di - 180, side="right")
        w90s, w90e_ = sg[lo90:hi], st[lo90:hi]
        w180 = sg[lo180:hi] * st[lo180:hi]
        z["ev_net90"] = float(np.sum(w90s * w90e_))
        z["ev_cnt90"] = float(len(w90s))
        z["ev_pos90"] = float(np.sum(w90s > 0))
        z["ev_neg90"] = float(np.sum(w90s < 0))
        z["ev_net180"] = float(np.sum(w180))
        z["ev_last_sign"] = float(sg[hi - 1])
        z["ev_last_str"] = float(st[hi - 1])
        z["ev_days"] = float(di - days[hi - 1])
        return z


_book = None


def get_book(path=DEFAULT_PATH):
    global _book
    if _book is None:
        _book = EventBook(path)
    return _book
