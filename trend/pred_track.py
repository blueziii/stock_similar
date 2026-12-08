# -*- coding: utf-8 -*-
"""V2.9 P7：预测误差追踪。

每次页面生成紫线，就把"当时说了什么"记进 data/trend/pred_log.jsonl；
等行情走过那段（标签成熟）后，用真实收盘价算误差，回答一个关键问题：
**模型最近是不是在失效？**

记录内容（一行一条，按 (周期, 代码, 回放日, 档位) 去重）：
    ts, period, code, as_of, as_of_index, H, p0,
    path（medoid 每期价格，四舍五入到分）, stage, trained_at, block, pool_cond

评估指标（只用已成熟的记录）：
    终点误差%、路径平均误差pt、方向是否命中、最大回撤误差pt
    并给出「全部」与「最近 N 条」两组对比 —— 后者用于判断近期是否失效

用法：
    python -m trend.pred_track --report            # 打印汇总
    python -m trend.pred_track --export out.json  # 导出明细
"""
import os
import sys
import json
import time
import threading
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

LOG_FP = os.path.join(ROOT, "data", "trend", "pred_log.jsonl")
OUT_FP = os.path.join(ROOT, "data", "trend", "pred_track.json")

_LOCK = threading.Lock()
_KEYS = None


def _key(rec):
    return (rec.get("period"), rec.get("code"), rec.get("as_of"), int(rec.get("H") or 0))


def _load_keys():
    global _KEYS
    if _KEYS is not None:
        return _KEYS
    _KEYS = set()
    if os.path.exists(LOG_FP):
        try:
            with open(LOG_FP, encoding="utf-8") as fh:
                for line in fh:
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        _KEYS.add(_key(json.loads(line)))
                    except Exception:
                        pass
        except Exception:
            pass
    return _KEYS


def log_prediction(rec):
    """记录一次预测（同键只保留最新一条）。任何异常都吞掉，绝不影响主流程。"""
    try:
        os.makedirs(os.path.dirname(LOG_FP), exist_ok=True)
        with _LOCK:
            keys = _load_keys()
            k = _key(rec)
            if k in keys:
                return False
            with open(LOG_FP, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            keys.add(k)
        return True
    except Exception:
        return False


def load_log():
    rows = []
    if os.path.exists(LOG_FP):
        with open(LOG_FP, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
    return rows


def _mdd(p):
    p = np.asarray(p, dtype=float)
    if p.size < 2:
        return 0.0
    peak = np.maximum.accumulate(p)
    return float(np.min(p / peak - 1.0))


def evaluate(period=None, recent_n=30, save=True):
    """把已成熟的记录算成误差指标。"""
    from trend.data import TrendData
    rows = load_log()
    if period:
        rows = [r for r in rows if r.get("period") == period]
    if not rows:
        return {"n": 0, "matured": 0, "note": "还没有记录（页面上打开一次紫线就会开始记）"}

    tds = {}
    items = []
    for r in rows:
        p = r.get("period")
        if p not in tds:
            try:
                tds[p] = TrendData(p).d
            except Exception:
                tds[p] = None
        d = tds[p]
        if d is None:
            continue
        code, H = r.get("code"), int(r.get("H") or 0)
        if not code or H <= 0 or code not in d.idx:
            continue
        j = int(d.idx[code])
        i = int(r.get("as_of_index") or -1)
        if i < 0 or i + H >= d.T:          # 还没走满 → 未成熟
            continue
        p0 = float(r.get("p0") or 0) or float(np.exp(d.Lg[i, j]))
        path = np.array([float(q) for q in (r.get("path") or [])], dtype=float)
        if path.size < 3:
            continue
        act = np.array([float(np.exp(d.Lg[i + k, j])) for k in range(0, min(H, path.size - 1) + 1)])
        m = min(path.size, act.size)
        pv, av = path[:m], act[:m]
        ok = np.isfinite(pv) & np.isfinite(av)
        if ok.sum() < 3:
            continue
        pv, av = pv[ok], av[ok]
        end_err = abs(pv[-1] - av[-1]) / av[-1] * 100
        mae = float(np.mean(np.abs(pv - av)) / p0 * 100)
        pred_ret = pv[-1] / p0 - 1
        act_ret = av[-1] / p0 - 1
        items.append(dict(period=r.get("period"), code=code, as_of=r.get("as_of"), H=H,
                          ts=r.get("ts"), stage=r.get("stage"),
                          end_err=round(end_err, 2), mae=round(mae, 2),
                          dir_ok=bool(np.sign(pred_ret) == np.sign(act_ret)),
                          pred_ret=round(pred_ret * 100, 2), act_ret=round(act_ret * 100, 2),
                          mdd_err=round(abs(_mdd(pv) - _mdd(av)) * 100, 2)))

    def agg(sub):
        if not sub:
            return {}
        return dict(n=len(sub),
                    end_err_med=round(float(np.median([x["end_err"] for x in sub])), 2),
                    mae_med=round(float(np.median([x["mae"] for x in sub])), 2),
                    dir_hit=round(float(np.mean([x["dir_ok"] for x in sub])) * 100, 1),
                    mdd_err_med=round(float(np.median([x["mdd_err"] for x in sub])), 2))

    items.sort(key=lambda x: str(x.get("as_of")))
    allg = agg(items)
    rec = items[-recent_n:] if len(items) > recent_n else items
    recg = agg(rec)
    verdict = None
    if allg and recg and allg.get("n", 0) >= 20:
        worse_dir = recg["dir_hit"] < allg["dir_hit"] - 8
        worse_err = recg["mae_med"] > allg["mae_med"] * 1.25
        verdict = ("近期在变差" if (worse_dir or worse_err) else
                   ("近期还算稳定" if not (worse_dir or worse_err) else "样本不足"))
    res = dict(period=period, n=len(rows), matured=len(items),
               generated_at=time.strftime("%Y-%m-%d %H:%M"),
               all=allg, recent=recg, recent_n=min(recent_n, len(items)),
               verdict=verdict, worst=sorted(items, key=lambda x: -x["end_err"])[:5])
    if save:
        try:
            with open(OUT_FP, "w", encoding="utf-8") as fh:
                json.dump(res, fh, ensure_ascii=False, indent=1)
        except Exception:
            pass
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default=None)
    ap.add_argument("--recent", type=int, default=30)
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    r = evaluate(a.period, a.recent)
    print(f"记录 {r.get('n', 0)} 条，已成熟 {r.get('matured', 0)} 条")
    if r.get("all"):
        al, rc = r["all"], r.get("recent") or {}
        print(f"  全部  ：方向命中 {al['dir_hit']}%　终点误差中位 {al['end_err_med']}%　"
              f"路径MAE中位 {al['mae_med']}pt　回撤误差中位 {al['mdd_err_med']}pt")
        if rc:
            print(f"  最近{r['recent_n']}条：方向命中 {rc['dir_hit']}%　终点误差中位 {rc['end_err_med']}%　"
                  f"路径MAE中位 {rc['mae_med']}pt")
        print(f"  判断：{r.get('verdict')}")
