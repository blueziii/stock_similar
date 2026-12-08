# -*- coding: utf-8 -*-
"""增量抓取"近期"事件数据（业绩预告 + 股东增减持），供「更新数据」流程调用。

注意：`trend/fetch_events.py` 里的 main()/main_holder() 是**覆盖写**（会清掉历史），
所以这里不调用它们，而是直接复用底层的 fetch_* + normalize_* 函数，抓到的结果
按主键**合并去重**后追加进现有 jsonl。

用法：
    python scripts/fetch_events_recent.py            # 默认最近 120 天
    python scripts/fetch_events_recent.py --days 30
"""
import os
import sys
import json
import argparse
from datetime import datetime, timedelta

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

EV_DIR = os.path.join(ROOT, "data", "events")


def _merge(fp, new_rows, key_fields):
    """读旧 → 用新行覆盖同键 → 写回（按日期排序）。返回 (旧条数, 新条数)。"""
    old = []
    if os.path.exists(fp):
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    old.append(json.loads(line))
                except Exception:
                    continue
    def key(r):
        return tuple(str(r.get(k, "")) for k in key_fields)
    merged = {key(r): r for r in old}
    before = len(merged)
    for r in new_rows:
        if r:
            merged[key(r)] = r
    out = sorted(merged.values(),
                 key=lambda r: str(r.get("ann_date") or r.get("date") or ""))
    with open(fp, "w", encoding="utf-8") as fh:
        for r in out:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return before, len(out)


def main(days=120):
    from trend import fetch_events as fe
    os.makedirs(EV_DIR, exist_ok=True)
    end = datetime.now().strftime("%Y-%m-%d")
    start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    print(f"[events] 窗口 {start} ~ {end}", flush=True)

    # 1) 业绩预告：抓窗口内的报告期（不够 2 个就取最近 2 个报告期）
    rds = [rd for rd in getattr(fe, "REPORT_DATES", []) if rd >= start]
    if len(rds) < 2:
        rds = list(getattr(fe, "REPORT_DATES", [])[-2:])
    fc_rows = []
    for rd in rds:
        try:
            raw = fe.fetch_quarter(rd, verbose=False)
            fc_rows += [fe.normalize(r) for r in raw]
            print(f"[events] 业绩预告 {rd}：{len(raw)} 条", flush=True)
        except Exception as e:
            print(f"[events] 业绩预告 {rd} 失败：{e!r}", flush=True)
    fc_rows = [r for r in fc_rows
               if r and r.get("code6") and len(str(r.get("code6"))) == 6]
    b1, a1 = _merge(os.path.join(EV_DIR, "forecast.jsonl"), fc_rows,
                    ("code6", "report_date", "ann_date", "type"))
    print(f"[events] 业绩预告：旧 {b1} → 合并后 {a1}（新增 {a1 - b1}）", flush=True)

    # 2) 股东增减持
    hd_rows = []
    try:
        raw = fe.fetch_holder(start, end)
        hd_rows = [fe.normalize_holder(r) for r in raw]
        print(f"[events] 增减持原始 {len(raw)} 条", flush=True)
    except Exception as e:
        print(f"[events] 增减持失败：{e!r}", flush=True)
    hd_rows = [r for r in hd_rows
               if r and r.get("code6") and len(str(r.get("code6"))) == 6]
    b2, a2 = _merge(os.path.join(EV_DIR, "holder.jsonl"), hd_rows,
                    ("code6", "ann_date", "type", "num"))
    print(f"[events] 增减持：旧 {b2} → 合并后 {a2}（新增 {a2 - b2}）", flush=True)

    print(f"[events] 完成，共新增 {(a1 - b1) + (a2 - b2)} 条", flush=True)
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--days", type=int, default=120)
    args = ap.parse_args()
    sys.exit(main(args.days))
