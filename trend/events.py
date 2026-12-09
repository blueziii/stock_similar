# -*- coding: utf-8 -*-
"""公告事件特征化（第四层）：把公告变成 as_of 时点可用的数值特征。

数据来源（都只用**公告实际公开时间**，不看报告期、不看事件发生日）：
    data/events/forecast.jsonl      业绩预告（东财 RPT_PUBLIC_OP_NEWPREDICT）
    data/events/holder.jsonl        股东增持/减持（东财 RPT_SHARE_HOLDER_INCREASE）
    data/events/announcements.jsonl 回购 / 解禁 / 重大合同 / 重组 / 诉讼 / 问询（巨潮全文检索）

特征（D 组）：
    ev_net90 / ev_cnt90 / ev_pos90 / ev_neg90 / ev_net180     总量口径
    ev_last_sign / ev_last_str / ev_days                      最近一次事件
    ev_fc90 / ev_reduce90 / ev_add90 / ev_buyback90           分类型条数（90 天）
    ev_unlock90 / ev_contract90 / ev_legal90
"""
import os
import glob
import json
import threading

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
EVENT_DIR = os.path.join(ROOT, "data", "events")
BOOK_CACHE = os.path.join(EVENT_DIR, "_book.pkl")
# 落盘缓存的口径版本：特征定义变了就 bump
# 解析口径版本：建库逻辑（去重/折叠/特征定义）一改就必须 bump，
# 否则进程内单例与 data/events/_book.pkl 都会继续用旧口径，
# 而 path_predict 的 events_sig（文件大小+mtime）不会变 → 模型还会拿旧事件特征重建。
# v2：同一份公告的多行折叠成一条（业绩预告里 38.8% 的行是重复记录）。
BOOK_VERSION = "evbook-v2"

TYPE_ID = {"业绩预告": 0, "减持": 1, "增持": 2, "回购": 3, "解禁": 4,
           "合同": 5, "重组": 6, "诉讼": 7, "问询": 8}
# 业绩预告的细分类型（东财原样返回）统一归到"业绩预告"，方向取自记录的 sign
FC_TYPES = {"预增", "略增", "扭亏", "续盈", "预减", "略减", "首亏", "续亏",
            "增亏", "减亏", "不确定", "预盈"}
TYPE_SIGN = {"业绩预告": 0, "减持": -1, "增持": 1, "回购": 1, "解禁": -0.5,
             "合同": 0.8, "重组": 0.5, "诉讼": -0.8, "问询": -0.8}

FEATURES = ("ev_net90", "ev_cnt90", "ev_pos90", "ev_neg90", "ev_net180",
            "ev_last_sign", "ev_last_str", "ev_days",
            "ev_fc90", "ev_reduce90", "ev_add90", "ev_buyback90",
            "ev_unlock90", "ev_contract90", "ev_legal90")

TYPE_FEATURE = {0: "ev_fc90", 1: "ev_reduce90", 2: "ev_add90", 3: "ev_buyback90",
                4: "ev_unlock90", 5: "ev_contract90", 7: "ev_legal90", 8: "ev_legal90"}


def _code6(code):
    c = str(code)
    return c[-6:] if len(c) > 6 else c


def _norm_date(s):
    """K 线日期口径（周线 2026W48 / 月线 2026-12 / 日线 2026-12-04）→ YYYY-MM-DD。"""
    s = str(s)
    if "W" in s:
        import datetime
        y, w = s.split("W")
        return datetime.date.fromisocalendar(int(y), int(w), 5).isoformat()
    if len(s) == 7:
        return s + "-28"
    return s[:10]


def _d2i(s):
    s = _norm_date(s)
    return int(s[:4]) * 372 + int(s[5:7]) * 31 + int(s[8:10])


class EventBook:
    def __init__(self, files=None):
        self.ok = False
        self.d = {}
        files = files or sorted(glob.glob(os.path.join(EVENT_DIR, "*.jsonl")))
        if not files:
            return
        tmp = {}
        n_raw = 0
        for fp in files:
            with open(fp, encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        r = json.loads(line)
                    except Exception:
                        continue
                    t = r.get("type")
                    if t in FC_TYPES:
                        t = "业绩预告"
                    if t not in TYPE_ID or not r.get("ann_date"):
                        continue
                    r["type"] = t
                    n_raw += 1
                    tmp.setdefault(_code6(r.get("code6")), []).append(r)
        n_dup = 0
        for c, rows in tmp.items():
            rows.sort(key=lambda x: (x["ann_date"], str(x.get("report_date") or "")))
            # **一条公告 = 一个事件**：源头（东财/巨潮）对同一份公告会按不同类型/指标返回多行
            # （业绩预告里 38.8% 的行是这种重复：10528 组、组内公告日完全相同，
            #  其中 1769 组同日同时有 +1 与 −1），原来逐行累加会把一次公告算成好几次、
            # 正负还会互相抵消（ev_net90 直接归零）。
            # 折叠规则：方向取 Σ(sign·strength) 的符号（真矛盾就记 0 = 不确定，不编方向），
            # 强度取组内最大值，类别取强度最大的那一行（保证 ev_*90 的"次数"不重复计）。
            out = []
            i = 0
            n = len(rows)
            while i < n:
                key = (str(rows[i].get("report_date") or ""), rows[i]["ann_date"])
                j = i + 1
                while j < n and (str(rows[j].get("report_date") or ""), rows[j]["ann_date"]) == key:
                    j += 1
                grp = rows[i:j]
                if len(grp) == 1:
                    out.append(grp[0])
                else:
                    n_dup += len(grp) - 1
                    net = sum(float(x.get("sign", 0) or 0) * float(x.get("strength") or 0)
                              for x in grp)
                    main = max(grp, key=lambda x: abs(float(x.get("strength") or 0)))
                    out.append(dict(type=main["type"], ann_date=main["ann_date"],
                                    report_date=main.get("report_date"),
                                    sign=(1.0 if net > 1e-9 else (-1.0 if net < -1e-9 else 0.0)),
                                    strength=(max(float(x.get("strength") or 0) for x in grp)
                                              if abs(net) > 1e-9 else 0.0),
                                    collapsed=len(grp)))
                i = j
            tmp[c] = out
        self.n_collapsed = n_dup
        for c, rows in tmp.items():
            self.d[c] = dict(
                days=np.array([_d2i(x["ann_date"]) for x in rows], dtype=np.int32),
                sign=np.array([float(x.get("sign", TYPE_SIGN.get(x["type"], 0)) or 0) for x in rows]),
                str_=np.array([float(x.get("strength") or 0) for x in rows]),
                tid=np.array([TYPE_ID[x["type"]] for x in rows], dtype=np.int8),
            )
        self.ok = bool(self.d)
        self.n_events = n_raw

    def features(self, code, as_of_date):
        z = dict.fromkeys(FEATURES, 0.0)
        # 计数类特征用 0 表示"这段时间没有事件"，是对的；但"距上一次事件多少天"、
        # "上一次事件的符号/强度"在没有事件时是**未知**，不是 0 —— 原来用 999 当哨兵，
        # 而 ev_days 的真实取值最大能到 2900+（8 年），999 与"三四年前有过事件"无法区分。
        # 改成 NaN（树模型原生支持缺失），ev_last_sign/ev_last_str 同理。
        z["ev_days"] = np.nan
        z["ev_last_sign"] = np.nan
        z["ev_last_str"] = np.nan
        if not self.ok:
            return z
        e = self.d.get(_code6(code))
        if e is None:
            return z
        di = _d2i(as_of_date)
        days, sg, st, tid = e["days"], e["sign"], e["str_"], e["tid"]
        hi = int(np.searchsorted(days, di, side="right"))     # 只算公告时间 <= as_of
        if hi == 0:
            return z
        lo90 = int(np.searchsorted(days[:hi], di - 90, side="right"))
        lo180 = int(np.searchsorted(days[:hi], di - 180, side="right"))
        s90, t90, d90 = sg[lo90:hi], st[lo90:hi], tid[lo90:hi]
        z["ev_net90"] = float(np.sum(s90 * t90))
        z["ev_cnt90"] = float(hi - lo90)
        z["ev_pos90"] = float(np.sum(s90 > 0))
        z["ev_neg90"] = float(np.sum(s90 < 0))
        z["ev_net180"] = float(np.sum(sg[lo180:hi] * st[lo180:hi]))
        z["ev_last_sign"] = float(sg[hi - 1])
        z["ev_last_str"] = float(st[hi - 1])
        z["ev_days"] = float(di - days[hi - 1])
        cnt = np.bincount(d90, minlength=9) if d90.size else np.zeros(9, dtype=int)
        for tidx, fname in TYPE_FEATURE.items():
            if cnt[tidx]:
                z[fname] = z.get(fname, 0.0) + float(cnt[tidx])
        return z


_book = None
_book_sig = None
_lock = threading.Lock()


def _files_sig(files=None):
    """事件文件指纹（大小 + mtime），用来判断落盘缓存还能不能用。"""
    parts = []
    for fp in sorted(files or glob.glob(os.path.join(EVENT_DIR, "*.jsonl"))):
        try:
            st = os.stat(fp)
        except OSError:
            continue
        parts.append(f"{os.path.basename(fp)}:{st.st_size}:{int(st.st_mtime)}")
    return ";".join(parts)


def _from_payload(d, n_events):
    b = EventBook.__new__(EventBook)          # 跳过读 JSON，直接用反序列化好的数组
    b.d = d
    b.ok = bool(d)
    b.n_events = int(n_events or 0)
    return b


def get_book(files=None):
    """进程内单例 + 落盘缓存。

    三个 jsonl 合计约 67MB，逐行解析要 1.8 秒——这是一个"每进程只该付一次"的成本，
    但每次重启都要重付，页面第一请求就得等它。所以把解析结果按文件指纹落到
    `data/events/_book.pkl`（约 20MB），重启时秒读；文件一变指纹就变，自动重建。
    """
    global _book, _book_sig
    sig = _files_sig(files)                    # 4 次 stat，可以每次都算
    if _book is not None and _book_sig == sig:
        return _book
    with _lock:                                # 并发首访只建一次
        if _book is not None and _book_sig == sig:
            return _book
        if os.path.exists(BOOK_CACHE):
            try:
                import joblib
                obj = joblib.load(BOOK_CACHE)
                if obj.get("sig") == sig and obj.get("version") == BOOK_VERSION:
                    _book = _from_payload(obj["d"], obj.get("n_events"))
                    _book_sig = sig
                    return _book
            except Exception:
                pass
        b = EventBook(files)
        try:
            import joblib
            os.makedirs(EVENT_DIR, exist_ok=True)
            joblib.dump({"sig": sig, "version": BOOK_VERSION,
                         "d": b.d, "n_events": b.n_events}, BOOK_CACHE)
        except Exception:
            pass
        _book = b
        _book_sig = sig
        return _book
