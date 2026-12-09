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
    """去重键。**必须先把 as_of 规整成普通日期**：周线历史上同时存在 `2026W24` 与
    `2026-06-12` 两种写法，原来直接拿原串当键，于是同一根 K 线会被记两条、
    结算时又都归一成同一天 → 重复计入方向命中与误差中位数（实测 n=2、dir_hit=100%）。"""
    try:
        from web.engine import iso_from_week
        as_of = iso_from_week(rec.get("as_of"))
    except Exception:
        as_of = rec.get("as_of")
    return (rec.get("period"), rec.get("code"), as_of, int(rec.get("H") or 0))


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
    """记录一次预测。**同键覆盖旧的**（不是"旧的留着、新的丢掉"）。

    去重是为了不让同一 (周期,代码,日期,档位) 在统计里算两条；但模型缓存重建后
    同一天再出预测时，日志里必须换成本次真正画出来的那条线——原来 `if k in keys: return False`
    会让旧模型的路径永久留在日志里，此后所有结算都在给一条已经不存在的路径打分
    （`path_roll.record` 的策略是"后写覆盖前写"，两份日志口径相反）。
    任何异常都吞掉，绝不影响主流程。
    """
    try:
        os.makedirs(os.path.dirname(LOG_FP), exist_ok=True)
        with _LOCK:
            keys = _load_keys()
            k = _key(rec)
            if k in keys:
                # 覆盖：整份重写（行数由"键的个数"决定，与请求次数无关，不会膨胀）
                rows = [r for r in load_log() if _key(r) != k]
                rows.append(_norm(rec))
                tmp = LOG_FP + ".tmp"
                with open(tmp, "w", encoding="utf-8") as fh:
                    for r in rows:
                        fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                os.replace(tmp, LOG_FP)
                _KEYS.clear()
                _load_keys()
                return True
            with open(LOG_FP, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            keys.add(k)
        return True
    except Exception:
        return False


def _norm(rec):
    """写入/重写时把 as_of 统一成普通日期，避免同一根 K 线出现两种写法。"""
    try:
        from web.engine import iso_from_week
        r = dict(rec)
        r["as_of"] = iso_from_week(r.get("as_of"))
        return r
    except Exception:
        return rec


def load_log():
    rows = []
    if os.path.exists(LOG_FP):
        try:
            from web.engine import iso_from_week
        except Exception:
            iso_from_week = lambda x: x          # noqa: E731
        with open(LOG_FP, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    r["as_of"] = iso_from_week(r.get("as_of"))
                    rows.append(r)
                except Exception:
                    pass
    return rows


def _mdd(p):
    p = np.asarray(p, dtype=float)
    if p.size < 2:
        return 0.0
    peak = np.maximum.accumulate(p)
    return float(np.min(p / peak - 1.0))


def evaluate(period=None, recent_n=30, save=True, include_replay=False, td=None, horizon=None,
             sim_version="auto"):
    """把已成熟的记录算成误差指标。

    include_replay=False（默认）：只结算"线上预测"（`live=True`，即预测时点就是当时最后一根 K 线）。
    历史回放的记录默认排除——那些 as_of 在模型训练集里，误差偏乐观，
    混进来会让"最近 N 条是不是变差了"这个判断失真。

    horizon：只结算该档位。同一个 as_of 在 d/w/m × 4 个档位上各记一条，
    按条数加权会让"方向命中"主要由用户点了哪些档位决定（各 horizon 难度差极大：
    实测 3~5 步 MAE 0.05、14~26 步 0.16）。页面现在会把它正在看的档位传进来。

    sim_version：只结算**同一套算法口径**的记录。`"auto"`（默认）= 用当前
    `path_sim.SIM_VERSION` 作为口径，把别的版本（以及没有 prov 的老记录）单独计数、
    不混进统计。理由：换一次版本（残差去偏、折锚点、抽样种子）紫线数值就会变，
    把两套口径的误差平均在一起，得到的既不是旧模型的成绩也不是新模型的成绩。
    """
    from trend.data import TrendData
    rows = load_log()
    if period:
        rows = [r for r in rows if r.get("period") == period]
    if horizon:
        rows = [r for r in rows if int(r.get("H") or 0) == int(horizon)]
    n_all = len(rows)
    n_replay = 0
    if not include_replay:
        n_replay = sum(1 for r in rows if not r.get("live", True))
        rows = [r for r in rows if r.get("live", True)]
    # ---- 口径隔离：只结算当前 sim 版本 ----
    cur_ver = None
    if sim_version == "auto":
        try:
            from trend.path_sim import SIM_VERSION
            cur_ver = SIM_VERSION
        except Exception:
            cur_ver = None
    elif sim_version:
        cur_ver = str(sim_version)
    n_other_ver, n_no_prov = 0, 0
    if cur_ver:
        keep = []
        for r in rows:
            v = ((r.get("prov") or {}).get("sim_version") or "")
            if not v:
                n_no_prov += 1          # 老记录没有 prov：无法归属，不混进统计
                continue
            if str(v) != str(cur_ver):
                n_other_ver += 1
                continue
            keep.append(r)
        rows = keep
    if not rows:
        return {"n": 0, "matured": 0, "n_replay": n_replay,
                "cur_sim_version": cur_ver, "n_other_version": n_other_ver,
                "n_no_prov": n_no_prov,
                "note": ("还没有该口径（%s）的线上预测记录；换过算法版本后统计会重新累积"
                         % (cur_ver or "当前"))}

    tds = {}
    if td is not None:                      # 复用调用方已经建好的数据视图（省几百 MB）
        tds[td.period] = td.d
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
        # 下标必须仍然指向当时那一天：缓存重建（换数据源/截断历史）后下标会整体错位，
        # 只凭下标结算会静默算到另一天上。日志里存了 as_of，一行校验就能挡住。
        if str(r.get("as_of")) and str(d.dates[i]) != str(r.get("as_of")):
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
        # 方向口径：优先用**骨架**（模型逐期增量累加）判"模型看涨/看跌"。
        # medoid 的终点还叠了一条随机残差路径，符号近随机；拿它统计方向命中，
        # 等于把"残差恰好怎么抽"算进方向能力，与 path_sim 文档"medoid 不是点预测"自相矛盾。
        skel = np.array([float(v) for v in (r.get("skel") or [])], dtype=float)
        dir_pred = (float(skel[-1] / p0 - 1) if skel.size >= 2 and np.isfinite(skel[-1])
                    else pred_ret)
        items.append(dict(period=r.get("period"), code=code, as_of=r.get("as_of"), H=H,
                          ts=r.get("ts"), stage=r.get("stage"),
                          end_err=round(end_err, 2), mae=round(mae, 2),
                          dir_ok=bool(np.sign(dir_pred) == np.sign(act_ret)),
                          dir_ok_medoid=bool(np.sign(pred_ret) == np.sign(act_ret)),
                          pred_ret=round(pred_ret * 100, 2), act_ret=round(act_ret * 100, 2),
                          mdd_err=round(abs(_mdd(pv) - _mdd(av)) * 100, 2)))

    def agg(sub):
        if not sub:
            return {}
        return dict(n=len(sub),
                    end_err_med=round(float(np.median([x["end_err"] for x in sub])), 2),
                    mae_med=round(float(np.median([x["mae"] for x in sub])), 2),
                    dir_hit=round(float(np.mean([x["dir_ok"] for x in sub])) * 100, 1),
                    # 同一批样本上"用 medoid 终点判方向"的命中率，只作对照（会被残差抽签稀释）
                    dir_hit_medoid=round(float(np.mean([x.get("dir_ok_medoid", x["dir_ok"])
                                                       for x in sub])) * 100, 1),
                    mdd_err_med=round(float(np.median([x["mdd_err"] for x in sub])), 2))

    items.sort(key=lambda x: str(x.get("as_of")))
    allg = agg(items)
    rec = items[-recent_n:] if len(items) > recent_n else items
    recg = agg(rec)
    verdict = None
    if allg and recg and allg.get("n", 0) >= 20:
        worse_dir = recg["dir_hit"] < allg["dir_hit"] - 8
        worse_err = recg["mae_med"] > allg["mae_med"] * 1.25
        verdict = "近期在变差" if (worse_dir or worse_err) else "近期还算稳定"
    # ---- 健康度告警：方向、稳定性、样本量 ----
    alarms = []

    def _alarm(level, msg):
        alarms.append({"level": level, "msg": msg})

    if allg:
        if allg["dir_hit"] < 45:
            _alarm("bad", "方向命中 %.1f%%，低于抛硬币" % allg["dir_hit"])
        elif allg["dir_hit"] < 50:
            _alarm("warn", "方向命中 %.1f%%，略低于抛硬币" % allg["dir_hit"])
        if recg and allg.get("n", 0) >= 20:
            if recg["dir_hit"] < allg["dir_hit"] - 8:
                _alarm("warn", "最近 %d 条方向命中比总体低 %.1f 个百分点" %
                       (recg["n"], allg["dir_hit"] - recg["dir_hit"]))
            if recg["mae_med"] > allg["mae_med"] * 1.25:
                _alarm("warn", "最近 %d 条路径误差比总体高 %.0f%%" %
                       (recg["n"], (recg["mae_med"] / max(1e-9, allg["mae_med"]) - 1) * 100))
    else:
        _alarm("info", "还没有已结算的样本")
    if len(items) < 30:
        _alarm("info", "已结算样本只有 %d 条，结论暂不可靠（建议 ≥30）" % len(items))

    res = dict(period=period, n=len(rows), n_all=n_all, n_replay=n_replay,
               cur_sim_version=cur_ver, n_other_version=n_other_ver, n_no_prov=n_no_prov,
               matured=len(items),
               health=alarms,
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


def evaluate_roll(recent_n=30, save=True, td=None, sim_version=None):
    """结算滚动继承：同一批快照上比较「融合 / 纯重预测 / 纯继承」谁更准。

    `sim_version` 默认 **None（不过滤）**：这里比的是**同一份快照内部**三列路径谁更准
    （`final` / `prev_new` / `inherited` 是同一次算出来的），所以跨口径平均不会像
    `evaluate()` 那样把"绝对误差水平"混在一起。默认改成过滤会把 298 条老快照全丢掉，
    反而让这块永远显示 0 条。想知道混了几个口径，看返回里的 `versions` 计数。
    """
    from trend.data import TrendData
    snap_dir = os.path.join(ROOT, "data", "trend", "snapshots")
    if not os.path.isdir(snap_dir):
        return {"n": 0, "note": "还没有快照（打开一次页面就会生成）"}
    # 口径隔离：同 evaluate()，只结算当前 sim 版本（快照里的 prov.sim_version）
    cur_ver = None
    if sim_version == "auto":
        try:
            from trend.path_sim import SIM_VERSION
            cur_ver = SIM_VERSION
        except Exception:
            cur_ver = None
    elif sim_version:
        cur_ver = str(sim_version)
    n_other_ver = 0
    ver_count = {}
    tds = {}
    if td is not None:                      # 复用调用方的数据视图；别的周期的快照才另建
        tds[td.period] = td.d
    items = []
    for fn in sorted(os.listdir(snap_dir)):
        if not fn.endswith(".jsonl"):
            continue
        # 快照按档位分文件后名字是 `{period}_{code}_H{H}.jsonl`（V3.7 起），
        # 原来的 `fn[:-6].split("_", 1)` 会把 code 解析成 "sz300979_H26" → 认不出股票、
        # 整份文件被静默跳过（继承结算永远是 0 条）。这里先剥掉档位后缀。
        base = fn[:-6]
        period, rest = base.split("_", 1)
        H_file = None
        if "_H" in rest:
            rest, hstr = rest.rsplit("_H", 1)
            try:
                H_file = int(hstr)
            except ValueError:
                H_file = None
        code2 = rest
        if period not in tds:
            try:
                tds[period] = TrendData(period).d
            except Exception:
                tds[period] = None
        d = tds[period]
        if d is None or code2 not in d.idx:
            continue
        j = int(d.idx[code2])
        with open(os.path.join(snap_dir, fn), encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except Exception:
                    continue
                try:
                    from web.engine import iso_from_week
                    r["as_of"] = iso_from_week(r.get("as_of"))
                except Exception:
                    pass
                as_of = r.get("as_of")
                # 档位必须与文件名一致（迁移过来的老快照可能没有 H 字段）
                if H_file is not None and int(r.get("H") or H_file) != int(H_file):
                    continue
                # 只结算同一 sim 口径（换版本后紫线数值会变，混在一起平均没有意义）
                v = ((r.get("prov") or {}).get("sim_version") or "unknown")
                ver_count[v] = ver_count.get(v, 0) + 1
                if cur_ver:
                    if v != "unknown" and str(v) != str(cur_ver):
                        n_other_ver += 1
                        continue
                    if v == "unknown":
                        continue          # 没有 prov 的老快照：无法归属，不混进统计
                try:
                    i = list(d.dates).index(as_of)
                except ValueError:
                    continue
                p0 = float(r.get("p0") or 0)
                if p0 <= 0:
                    continue
                def mae(arr):
                    errs = []
                    for q in (arr or []):
                        t2 = i + int(q["step"])
                        if t2 >= d.T or not np.isfinite(d.Lg[t2, j]):
                            continue
                        a = float(np.exp(d.Lg[t2, j]))
                        errs.append(abs(np.log(max(1e-9, float(q["price"])) / a)))
                    return (float(np.mean(errs)), len(errs)) if errs else (None, 0)
                mf, nf = mae(r.get("final"))
                mn, nn = mae(r.get("prev_new"))
                mi, ni = mae(r.get("inherited"))
                # 至少要走过 5 期才参与比较：只走 3 期的快照误差天然小得多，
                # 混进来会让"最近 N 条更好"变成"最近 N 条走得更短"（误差随 horizon 单调增）。
                if mf is None or nf < 5:
                    continue
                items.append(dict(period=period, code=code2, as_of=as_of, n=nf,
                                  w=r.get("w"), dev=r.get("dev_pct"),
                                  mae_final=round(mf, 5),
                                  mae_new=None if mn is None else round(mn, 5),
                                  mae_old=None if mi is None else round(mi, 5)))
    if not items:
        return {"n": 0, "note": "快照还没走满（需要行情继续走一段时间才能结算）"}

    def agg(sub):
        if not sub:
            return {}
        # 三列必须在**同一批样本**上求均值：`mae_final` 原来对全部 sub 求均值、
        # `mae_new/mae_old` 只对 both 子集求，页面再拿它们相除算"继承让误差降低 X%"，
        # 分子分母不是一批人（实测：页面 2.4%，同分母重算 7.7%）。
        both = [x for x in sub if x["mae_new"] is not None and x["mae_old"] is not None]
        return dict(n=len(sub),
                    mae_final=round(float(np.mean([x["mae_final"] for x in both])), 5)
                    if both else None,
                    mae_new=round(float(np.mean([x["mae_new"] for x in both])), 5) if both else None,
                    mae_old=round(float(np.mean([x["mae_old"] for x in both])), 5) if both else None,
                    final_beats_new=round(float(np.mean([x["mae_final"] < x["mae_new"] for x in both])) * 100, 1) if both else None,
                    n_both=len(both),
                    n_steps_med=int(np.median([x["n"] for x in both])) if both else None)
    items.sort(key=lambda x: str(x["as_of"]))
    res = dict(n=len(items), all=agg(items), recent=agg(items[-recent_n:]),
               recent_n=min(recent_n, len(items)),
               cur_sim_version=cur_ver, n_other_version=n_other_ver,
               versions=ver_count,
               generated_at=time.strftime("%Y-%m-%d %H:%M"))
    a = res["all"]
    if a.get("mae_new") and a.get("mae_final"):
        gain = (1 - a["mae_final"] / a["mae_new"]) * 100
        res["verdict"] = ("继承让误差降低 %.1f%%（线上样本 %d 条）" % (gain, a.get("n_both") or 0)
                          if gain > 0 else "继承暂时没有降低误差，需要更多样本")
    ra = []
    if a.get("mae_new") and a.get("mae_final"):
        gain = (1 - a["mae_final"] / a["mae_new"]) * 100
        if gain <= 0:
            ra.append({"level": "warn", "msg": "继承没有降低误差（%.1f%%），考虑把 w 调回 0" % gain})
        elif gain < 3:
            ra.append({"level": "info", "msg": "继承收益微弱（%.1f%%）" % gain})
    if (a.get("n_both") or 0) < 30:
        ra.append({"level": "info", "msg": "继承可比样本只有 %d 条，需继续积累" % (a.get("n_both") or 0)})
    res["health"] = ra
    if save:
        try:
            with open(os.path.join(ROOT, "data", "trend", "roll_track.json"), "w",
                      encoding="utf-8") as fh:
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
