# -*- coding: utf-8 -*-
"""V2.10：预测路径滚动继承与动态修正。

原则：昨天的紫线不丢弃。今天的新紫线 = 昨天剩余路径（滚一格、重新对齐今天收盘价）
与今天模型重新预测的路径，在**对数收益空间**按权重融合：

    R_final(k) = w · R_old(k) + (1 − w) · R_new(k)
    P_final(k) = 收盘价_t · exp(R_final(k))

w **由历史滚动回测选出**，不是人为设定；并按"昨天预测偏了多少"分档（偏得越多，w 越小）。
每天存一份快照（昨天说过什么、今天重新算什么、融合成什么），永不覆盖历史。

模块职责：
    inherit()      昨天路径 → 滚动一格 + 重新对齐今天收盘价
    fuse()         对数收益空间按 w 融合
    fit_weight()   滚动回测网格搜索 w（可选按偏差分档），结果落盘
    record()       存快照
    history()      读快照历史

用法：
    python -m trend.path_roll --fit --period w --H 26      # 拟合融合权重
    python -m trend.path_roll --period w --code sz300979    # 看这只股票今天的融合结果
"""
import os
import sys
import json
import time
import argparse
import threading

import numpy as np

from web.engine import iso_from_week

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, "data", "trend")
SNAP_DIR = os.path.join(OUT, "snapshots")
_SNAP_LOCK = threading.Lock()
WGRID = np.round(np.arange(0, 1.0001, 0.1), 2)


# ---------------- 快照 ----------------
def snap_path(period, code, H=None):
    """快照文件：**按周期+股票+档位分文件**。

    原来只按 `period+code`，于是 H=13 与 H=52 的快照混在同一个文件、同一个 as_of 键上：
    `record()` 会把对方档位的记录直接覆盖掉，`inherit/fuse` 又假设 prev 与今天的路径
    在同一条 step 轴上——档位不同时继承段被静默截短，事后也没有 H 字段能清洗
    （实测 w_sz300979.jsonl 里同时躺着 27 点与 53 点的 prev_new）。
    """
    os.makedirs(SNAP_DIR, exist_ok=True)
    suf = "" if H is None else f"_H{int(H)}"
    return os.path.join(SNAP_DIR, f"{period}_{code}{suf}.jsonl")


def _norm_as_of(r):
    try:
        r["as_of"] = iso_from_week(r.get("as_of"))
    except Exception:
        pass
    return r


def _infer_H(rec):
    """老快照没有 H 字段：从路径长度反推（`prev_new` 有 H+1 个点）。"""
    for k in ("prev_new", "new", "path"):
        v = rec.get(k)
        if isinstance(v, list) and len(v) >= 2:
            return len(v) - 1
    return None


def migrate_legacy(period, code, H):
    """把改名前的 `{period}_{code}.jsonl` 迁到 `{period}_{code}_H{H}.jsonl`（一次性）。

    V3.7 把快照按档位分文件（原来跨档位互相覆盖）。改完老文件就没人读了，
    但里面的历史样本还有价值 —— 按路径长度反推档位，能归位的归位，归不了的留在原处。
    """
    old = os.path.join(SNAP_DIR, f"{period}_{code}.jsonl")
    new = snap_path(period, code, H)
    if not os.path.exists(old) or os.path.exists(new):
        return 0
    keep = []
    try:
        with open(old, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                try:
                    r = _norm_as_of(json.loads(line))
                except Exception:
                    continue
                h = r.get("H") or _infer_H(r)
                if h is not None and int(h) == int(H):
                    r["H"] = int(H)
                    keep.append(r)
    except Exception:
        return 0
    if not keep:
        return 0
    with _SNAP_LOCK:
        with open(new, "w", encoding="utf-8") as fh:
            for r in sorted(keep, key=lambda x: str(x.get("as_of"))):
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    return len(keep)


def load_snapshots(period, code, H=None):
    fp = snap_path(period, code, H)
    if H is not None and not os.path.exists(fp):
        migrate_legacy(period, code, H)
    rows = []
    if os.path.exists(fp):
        with open(fp, encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if line:
                    try:
                        rows.append(_norm_as_of(json.loads(line)))
                    except Exception:
                        pass
    return rows


def record(period, code, rec):
    """存快照：同一 (period, code, 档位, as_of) 只保留一条（后写的覆盖前面的）。"""
    # 兜底：调用方忘了带 H 时从路径长度反推，避免又写回迁移前的旧文件名
    # （那样 load_snapshots(.., H) 永远读不到新记录，继承量会一直显示 0）。
    H = rec.get("H") or _infer_H(rec)
    fp = snap_path(period, code, H)
    with _SNAP_LOCK:                      # 读-改-写必须串行：Flask 是 threaded=True
        rows = load_snapshots(period, code, H)
        rows = [r for r in rows if str(r.get("as_of")) != str(rec.get("as_of"))]
        rows.append(rec)
        rows.sort(key=lambda r: str(r.get("as_of")))
        tmp = fp + ".tmp"
        with open(tmp, "w", encoding="utf-8") as fh:
            for r in rows[-400:]:              # 只保留最近 400 条，避免无限增长
                fh.write(json.dumps(r, ensure_ascii=False) + "\n")
        os.replace(tmp, fp)
    return True


# ---------------- 继承与融合 ----------------
def inherit(prev, p0_new, elapsed=1):
    """把昨天那条路径滚 elapsed 格、并重新对齐到今天收盘价。

    prev: {"p0": 昨收, "path": [{"step","price"}...]}
    返回: [{"step", "price"}]，step 从 1 开始，长度 = 原长度 - elapsed
    """
    path = prev.get("path") or []
    p0_old = float(prev.get("p0") or 0)
    if p0_old <= 0 or len(path) < 2:
        return []
    r = {int(q["step"]): float(np.log(max(1e-9, q["price"]) / p0_old)) for q in path}
    out = []
    steps = sorted(r)
    for j, s in enumerate(steps):
        if s <= elapsed:
            continue
        new_step = s - elapsed
        out.append({"step": int(new_step), "price": round(float(p0_new * np.exp(r[s])), 2)})
    return out


def inherit_full(prev, p0_new, elapsed=1):
    """昨天那条路径的**完整版**（含已经走完的部分），step 相对今天（过去为负）。

    `inherit()` 只保留"还剩没走"的部分（step 从 1 起），长度 = 原长 - elapsed。
    画在图上就是从中间冒出来的一截，既没有起点也没有终点——用户的原话是"它不完整"。
    这里把整条都给出：step = s - elapsed，于是它从 -elapsed（昨天的位置）一直画到
    原长度 - elapsed，和今天的路径在同一个坐标系里首尾相接。

    **价格用原始绝对价，不按今天的收盘价重新对齐。**
    `inherit()` 会重新对齐（`× 今天p0 / 昨天p0`），那是因为它只剩"未来段"、起点就是今天；
    但完整版带着已经走完的历史段，历史段必须落在当时的真实价位上，否则整条线会平移、
    与 K 线错位（-elapsed 处的价格会变成今天的价，而不是昨天的价）。
    p0_new 参数保留只为签名兼容，这里不使用。
    """
    path = prev.get("path") or []
    p0_old = float(prev.get("p0") or 0)
    if p0_old <= 0 or len(path) < 2:
        return []
    el = int(elapsed)
    out = []
    for q in path:
        try:
            s = int(q["step"])
            pr = float(q["price"])
        except (KeyError, TypeError, ValueError):
            continue
        if pr <= 0:
            continue
        out.append({"step": s - el, "price": round(pr, 2)})
    return out


def fuse(old_path, new_path, p0, w):
    """对数收益空间融合。**长度以今天的新预测为准。**

    旧实现取两条路径步长的**交集**，只要"昨天那条"比今天短，融合结果就被砍到昨天的
    长度：昨天记的是 26 期、今天看 52 期时，紫线只画得出前 25 格（剩一半空白），
    切换「看未来」档位就会踩到。现在改成：重叠的步长按 w 融合，超出继承范围的步长
    直接用今天的新预测（那里本来就没有旧信息可用）。
    """
    new_path = new_path or []
    if not new_path:
        old = [{"step": int(q["step"]), "price": float(q["price"])} for q in (old_path or [])]
        return old, (1.0 if old else 0.0)
    ro = {int(q["step"]): float(np.log(max(1e-9, q["price"]) / p0)) for q in (old_path or [])}
    rn = {int(q["step"]): float(np.log(max(1e-9, q["price"]) / p0)) for q in new_path}
    overlap = len(set(ro) & set(rn))
    out = []
    for s in sorted(rn):
        r = w * ro[s] + (1 - w) * rn[s] if s in ro else rn[s]
        out.append({"step": int(s), "price": round(float(p0 * np.exp(r)), 2)})
    return out, (float(w) if overlap else 0.0)


# ---------------- 融合权重：历史滚动回测 ----------------
def wfile(period, H):
    return os.path.join(OUT, f"roll_weight_{period}_H{H}.json")


def _save_zero(period, H, why, td=None):
    """落盘一份 w=0 的权重文件（带原因与出处），用于"拒绝验收/退化"的情形。"""
    try:
        res = dict(period=period, H=int(H), w=0.0, guard=why,
                   sig=_weight_sig(td, H) if td is not None else "",
                   source="拒绝验收：不启用继承（w=0，紫线一律是今天的重预测）",
                   generated_at=time.strftime("%Y-%m-%d %H:%M"))
        with open(wfile(period, H), "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
    except Exception:
        pass


def _weight_sig(td, H):
    """融合权重的"出处指纹"：引擎版本 + 档位 + 行情/特征签名。

    权重是拿模拟路径网格搜出来的，路径又取决于模型与数据；三者任一变了，
    旧权重就不再有意义。原来 `roll_weight_*.json` 里没有任何出处信息，
    模型重建后旧 w 会静默继续生效（而且现网那份 w=0.5 是**没有 H 期 purge** 的切分拟合的：
    落盘 n_fit=49，用当前代码同参数复现是 42，42+7 个 purge 样本正好 49）。
    """
    try:
        from trend import ENGINE_VERSION
        from trend.path_predict import data_sig
        return "%s|H%s|%s" % (ENGINE_VERSION, int(H), data_sig(td))
    except Exception:
        return ""


def load_weight(period, H, td=None):
    fp = wfile(period, H)
    if os.path.exists(fp):
        try:
            d = json.load(open(fp, encoding="utf-8"))
            if td is not None:
                sig = _weight_sig(td, H)
                old = d.get("sig")
                if sig and old != sig:
                    # 没有 sig 的旧产物同样按"无法验证"处理（fail-closed）：
                    # 现网那份 w=0.5 就是用**没有 H 期 purge** 的切分拟合出来的
                    # （落盘 n_fit=49，用当前代码同参数复现是 42，42+7 个 purge 样本 = 49）。
                    return {"w": 0.0,
                            "source": ("拟合权重时的数据/模型已变或没有出处（签名不符）→ 按 w=0，"
                                       "需要重跑 python -m trend.path_roll --fit")}
            return d
        except Exception:
            pass
    return {"w": 0.0, "source": "未拟合（默认 0，即完全用今天的重预测）"}


def split_by_date(samples, frac=2.0 / 3.0, purge=0, min_each=10):
    """按**唯一交易日期**切分拟合/检验段，并做 **purge**。切不出来就返回 (None, None)。

    两条规则：
    1. 同一天绝不拆到两边（原来按样本条数切，同一天 8 只股票会被切到两边）；
    2. 拟合段最后一条的**真实结果**必须完整落在检验段开始之前：`i + purge < cut_date`。
       否则拟合时用到了"测试开始之后才揭晓"的结果——预测窗口 H 期横跨切点的典型泄漏。
       purge 应该传预测档位 H。

    切不出来（唯一日期不足、purge 后某段太短）时返回 (None, None)：
    **拒绝验收**比"把同一批数据既当拟合又当检验"诚实。
    """
    if not samples:
        return None, None
    samples = sorted(samples, key=lambda s: int(s.get("i", 0)))
    uniq = sorted({int(s.get("i", 0)) for s in samples})
    if len(uniq) < 3:
        return None, None
    k = int(round(len(uniq) * frac))
    k = max(1, min(len(uniq) - 1, k))
    cut_i = uniq[k]
    fit_s = [s for s in samples if int(s.get("i", 0)) + int(purge) < cut_i]
    test_s = [s for s in samples if int(s.get("i", 0)) >= cut_i]
    if len(fit_s) < int(min_each) or len(test_s) < int(min_each):
        return None, None
    return fit_s, test_s


def mature_start(b, H, min_rows=None, min_frac=0.2):
    """第一个"已成熟残差够用"的时点下标。

    残差行 r 的预测窗口是 [pool_didx_r, pool_didx_r + H]，所以它在 as_of >= pool_didx_r + H
    时才算成熟。取"第 min_rows 个成熟时刻"作为回测起点：早于它的时点，simulate() 会因残差
    不足返回 None（这是对的，不该拿未来残差兜底）。

    min_rows 默认取池子的 min_frac（20%）：太少的话，条件化分档的三分位没有代表性。
    """
    if not b or b.get("pool_didx") is None:
        return None
    pd_ = np.asarray(b["pool_didx"], dtype=np.int64) + int(H)
    pd_ = np.sort(pd_)
    if pd_.size == 0:
        return None
    need = int(min_rows) if min_rows else max(2000, int(round(pd_.size * float(min_frac))))
    need = min(need, pd_.size - 1) if pd_.size > 1 else pd_.size
    return int(pd_[max(need - 1, 0)])


def pick_dates(d, n_dates, start_i):
    """在 [start_i, T-1) 里均匀取 n_dates 个时点（返回日期字符串）。"""
    ud = list(d.dates)
    pool = [ds for i, ds in enumerate(ud) if i >= start_i]
    if not pool:
        return []
    step = max(1, len(pool) // max(1, int(n_dates)))
    return pool[::step][:int(n_dates)]


MAX_LOG_ERR = 3.0          # |ln(预测/实际)| 超过这个就当样本不可比（≈20 倍价差）
MIN_PX = 0.5               # 参与评估的收盘价下限（元）


def _sane(p0, act):
    """样本卫生检查：复权价趋 0、极端跳变的样本不计入误差统计。

    实测踩到过：sh603248 某两个时点的 |对数误差| 高达 23.96（价差 e^24 倍），
    因为它复权后价格趋近 0。这种样本不是"模型不准"，是数据不可比——
    混进去会把 0.165 的平均误差拉到 0.703，等于用一个坏点否掉整批结论。
    """
    if not p0 or not np.isfinite(p0) or p0 < MIN_PX:
        return False
    if not act:
        return False
    px = np.asarray(list(act.values()), dtype=float)
    px = px[np.isfinite(px)]
    if px.size == 0 or px.min() < MIN_PX:
        return False
    if px.max() / max(px.min(), 1e-9) > 50:      # 窗口内 50 倍价差 → 极端复权/换板
        return False
    return True


def _pred_step(path, step=1):
    """取一条路径里 step=（默认 1）的价格。不能用 path[0]：那是 step 0，就是当天的收盘价。"""
    for q in (path or []):
        try:
            if int(q.get("step", -1)) == int(step):
                return float(q["price"])
        except Exception:
            continue
    return None


def _pred_step1(path):
    """取一条路径里 step=1 的价格（=对"下一期"的预测）。

    注意不能用 path[0]：那是 step 0，就是当天的收盘价。用错了的话
    "昨天预测偏了多少"会退化成"昨天到今天的涨跌幅"，分档也就全错了。
    """
    return _pred_step(path, 1)


def deviation_bucket(dev_pct):
    """按"昨天 1 期预测偏差"分档：偏差越大，旧路径越不可信。"""
    if dev_pct is None or not np.isfinite(dev_pct):
        return "未知"
    if dev_pct < 2:
        return "低"
    if dev_pct < 5:
        return "中"
    return "高"


def _one_date(td, code, i, H, n_paths=120):
    """在时点 i 复现"昨天(i-1)的路径"和"今天(i)的路径"。"""
    from trend.path_sim import simulate
    j = int(td.d.idx[code])
    if i - 1 < 80 or i + H >= td.d.T:
        return None
    sim_prev = simulate(td, code, as_of_index=i - 1, H=H, n_paths=n_paths)
    sim_now = simulate(td, code, as_of_index=i, H=H, n_paths=n_paths)
    if not sim_prev or not sim_now:
        return None
    p0_prev = float(sim_prev["p0"])
    p0_now = float(np.exp(td.d.Lg[i, j]))
    old = inherit({"p0": p0_prev, "path": sim_prev["medoid"]}, p0_now, elapsed=1)
    new = [{"step": int(q["step"]), "price": float(q["price"])} for q in sim_now["medoid"]]
    act = {}
    for k in range(1, H + 1):
        t = i + k
        if t < td.d.T and np.isfinite(td.d.Lg[t, j]):
            act[k] = float(np.exp(td.d.Lg[t, j]))
    # 昨天对"今天这一期"的预测偏差（用于分档）：取 step=1 的预测价，不是 step=0 的昨收
    dev = None
    try:
        p1_prev = _pred_step1(sim_prev["medoid"])
        if p1_prev:
            dev = abs(p0_now / p1_prev - 1) * 100
    except Exception:
        pass
    if not _sane(p0_now, act):
        return None
    return dict(i=i, as_of=str(td.d.dates[i]), p0=p0_now, old=old, new=new, act=act, dev=dev)


def fit_weight(period="w", H=26, codes=None, n_dates=18, n_paths=120, save=True, verbose=True):
    """网格搜索 w：在历史时点上同时评估"继承路径/新路径"的融合效果。

    评估口径：融合路径与真实收盘价的对数误差（等价于相对误差），只算有真实数据的步。

    取样起点不再拍"70%"，而是取"残差池里已成熟样本够用"的第一个时点
    （`mature_start`）：早于它的时候 simulate() 拿不到足够成熟残差，会返回 None。
    拟合/检验按**唯一日期**切（`split_by_date`），同一天不会同时落在两边。
    """
    from trend.data import TrendData
    from trend.path_sim import _load_cache, cache_ok
    td = TrendData(period)
    d = td.d
    if codes is None:
        rng = np.random.default_rng(7)
        pool = [c for c in d.codes if np.isfinite(d.Lg[-1, int(d.idx[c])])]
        codes = list(rng.choice(pool, size=min(8, len(pool)), replace=False))
    b = _load_cache(td, H)
    ok_b, why_b = cache_ok(b, td, H)
    start_i = mature_start(b, H) if ok_b else None
    if start_i is None:
        if verbose:
            print(f"[roll] 没有可用的 path_sim 缓存（{why_b or '缺 pool_didx'}），"
                  f"退回按 70% 取起点——结论不可信，先跑 rebuild_trend_cache.py", flush=True)
        start_i = int(round(len(d.dates) * 0.7))
    picks = pick_dates(d, n_dates, start_i)
    idx_of = {ds: i for i, ds in enumerate(d.dates)}
    samples = []
    for c in codes:
        for ds in picks:
            i = idx_of.get(ds)
            if i is None:
                continue
            r = _one_date(td, c, i, H, n_paths)
            if r:
                samples.append(r)
    samples.sort(key=lambda r: int(r.get("i", 0)))
    if verbose:
        print(f"[roll] 回测样本 {len(samples)} 个（{len(codes)} 只 × {len(picks)} 个时点，"
              f"起点 {d.dates[start_i]}，已按日期排序）", flush=True)
    if not samples:
        return None

    def score(w, subset):
        errs = []
        for s in subset:
            fused, _ = fuse(s["old"], s["new"], s["p0"], w)
            for q in fused:
                a = s["act"].get(int(q["step"]))
                if a:
                    e = abs(np.log(max(1e-9, q["price"]) / a))
                    if e <= MAX_LOG_ERR:        # 安全阀：和 _sane 同一条线
                        errs.append(e)
        return float(np.mean(errs)) if errs else np.nan

    # 全局最优 w（前 2/3 拟合，后 1/3 检验）；按**唯一日期**切，同一天不拆开
    fit_s, test_s = split_by_date(samples, 2.0 / 3.0, purge=int(H))
    if not fit_s or not test_s:
        if verbose:
            print(f"[roll] 切不出可信的拟合/检验段（唯一日期不足，或 H={H} 期 purge 后太短）"
                  f"→ 写 w=0 覆盖旧文件", flush=True)
        # 必须**落盘 w=0**：原来直接 return None，上一轮的 w 继续被 load_weight 当有效值用，
        # 等于把"拒绝验收"变成"沿用旧值"，正是文件头那句"拒绝验收比自欺诚实"想避免的。
        _save_zero(period, H, "切不出可信的拟合/检验段（唯一日期不足或 purge 后太短）", td)
        return None
    grid = [(w, score(w, fit_s), score(w, test_s)) for w in WGRID]
    best = min(grid, key=lambda x: x[1] if np.isfinite(x[1]) else 9e9)
    # 按"昨天偏差"分档的最优 w：**只在拟合段上拟合**（原来用了全部样本，等于样本内自评）
    by_bucket = {}
    for buck in ("低", "中", "高"):
        sub = [s for s in fit_s if deviation_bucket(s["dev"]) == buck]
        if len(sub) < 5:
            continue
        g = [(w, score(w, sub)) for w in WGRID]
        bb = min(g, key=lambda x: x[1] if np.isfinite(x[1]) else 9e9)
        by_bucket[buck] = dict(w=float(bb[0]), err=round(float(bb[1]), 5), n=len(sub),
                               note="仅诊断，不参与融合（见 trend/path_roll_shrink.py）")
    w_best, err_w0 = float(best[0]), float(score(0.0, test_s))
    guard = None
    # 闸门 0：样本太少直接不启用（月线 H=12 曾出现"拟合段=检验段、只有 8 个样本"的自评）
    if len(fit_s) < 10 or len(test_s) < 10:
        guard = ("样本太少（拟合 %d / 检验 %d，按唯一日期切），不启用继承（w=0）"
                 % (len(fit_s), len(test_s)))
        w_best = 0.0
    # 闸门：融合必须在检验段真的优于"纯重预测"，否则一律退回 w=0（不为了继承而继承）
    elif not (np.isfinite(best[2]) and best[2] < err_w0):
        guard = ("检验段融合误差 %.5f 不优于纯重预测 %.5f → 该档位不启用继承（w=0）"
                 % (best[2], err_w0))
        w_best = 0.0
    res = dict(period=period, H=H, n=len(samples), n_fit=len(fit_s), n_test=len(test_s),
               start_date=str(d.dates[start_i]), split="by_unique_date",
               w=w_best, guard=guard,
               sig=_weight_sig(td, H) if td is not None else "",
               fit_err=round(float(best[1]), 5),
               test_err=round(float(best[2]), 5),
               err_w0=round(err_w0, 5), err_w1=round(score(1.0, test_s), 5),
               by_bucket=by_bucket,
               source="历史滚动回测（前 2/3 拟合、后 1/3 检验）",
               generated_at=time.strftime("%Y-%m-%d %H:%M"))
    if verbose:
        print(f"  最优 w = {res['w']}（拟合误差 {res['fit_err']}，检验误差 {res['test_err']}）；"
              f"对照：w=0 → {res['err_w0']}，w=1 → {res['err_w1']}", flush=True)
        for k, v in by_bucket.items():
            print(f"  昨天偏差{k}：w={v['w']}（误差 {v['err']}，{v['n']} 个样本）", flush=True)
    if save:
        with open(wfile(period, H), "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1)
        print(f"已写入 {wfile(period, H)}", flush=True)
    return res


def roll_forward(td, code, H, sim_now, as_of_index=None):
    """今天的融合结果：继承 + 新预测 + 权重。返回 dict（可放进接口响应）。"""
    d = td.d
    j = int(d.idx[code])
    i = int(as_of_index if as_of_index is not None else d.T - 1)
    as_of = str(d.dates[i])
    p0 = float(np.exp(d.Lg[i, j]))
    wcfg = load_weight(td.period, H, td=td)
    prev = None
    rows = load_snapshots(td.period, code, H)
    prevs = [r for r in rows if str(r.get("as_of")) < as_of]
    if prevs:
        prev = prevs[-1]
    old = []
    old_full = []
    dev = None
    if prev:
        elapsed = 1
        try:
            k_prev = list(d.dates).index(prev["as_of"])
            elapsed = max(1, i - k_prev)
        except Exception:
            elapsed = 1
        prev_path = prev.get("prev_new") or prev.get("final") or []
        old = inherit({"p0": prev.get("p0"), "path": prev_path}, p0, elapsed=elapsed)
        # 完整版（含已走完的部分）：图上画这个，否则那条线从中间开始、到 17 期就没了
        old_full = inherit_full({"p0": prev.get("p0"), "path": prev_path}, p0, elapsed=elapsed)
        try:
            # 偏差要按**实际间隔**取步：prev 不是"昨天"时（快照不连续、用户点哪算哪），
            # 拿 prev 对"下一期"的预测去比今天的价，分子分母不是同一期。
            p_el = _pred_step(prev.get("prev_new") or [], max(1, int(elapsed)))
            if p_el is None:
                p_el = _pred_step1(prev.get("prev_new") or [])
            dev = abs(p0 / p_el - 1) * 100 if p_el else None
        except Exception:
            dev = None
    new = [{"step": int(q["step"]), "price": float(q["price"])} for q in (sim_now.get("medoid") or [])]
    buck = deviation_bucket(dev)
    w = float(wcfg.get("w", 0.0))
    # 分档权重（by_bucket）只作诊断留档，**不再参与**：
    # `path_roll_shrink` 按时间顺序重做检验，分档在样本外比"只用全局 w"更差
    # （周线 H=26 检验误差 0.2042 vs 0.2011），收缩越彻底越好，最优就是不分档。
    fused, w_used = fuse(old, new, p0, w)
    return dict(as_of=as_of, H=int(H), p0=round(p0, 2), w=w_used, bucket=buck,
                dev_pct=round(dev, 2) if dev is not None else None,
                has_prev=bool(prev), prev_as_of=(prev or {}).get("as_of"),
                elapsed=int(elapsed) if prev else 0,
                inherited=old,            # 只剩没走的部分（评估用：和今天预测同起点同长度）
                inherited_full=old_full,  # 完整版（画图用：从昨天一直画到原定终点）
                fresh=new, final=fused,
                # 2026-12 起：继承只用于评估/对照，**不参与**紫线生成。
                # 页面主路径一律是 sim.medoid（今天的重预测）；final 只留给"继承到底有没有用"的评估。
                final_role="evaluation_only",
                weight_source=wcfg.get("source", ""), weight_n=wcfg.get("n"))


def seed(period="w", H=26, codes=None, back=14, step=1, verbose=True):
    """批量生成快照链：对一批股票按时间升序跑一遍，让"线上样本"立刻有积累。

    只做前向推理（不训练）。返回成功生成的快照数。
    """
    from trend.data import TrendData
    from trend.path_sim import simulate
    td = TrendData(period)
    d = td.d
    if codes is None:
        rng = np.random.default_rng(11)
        pool = [c for c in d.codes if np.isfinite(d.Lg[-1, int(d.idx[c])])]
        codes = list(rng.choice(pool, size=min(8, len(pool)), replace=False))
    idxs = list(range(max(90, d.T - 1 - back), d.T - 1, max(1, step)))
    n_ok = 0
    for c in codes:
        for i in idxs:
            try:
                sim = simulate(td, c, as_of_index=i, H=H, n_paths=200)
                if not sim:
                    continue
                r = roll_forward(td, c, H, sim, as_of_index=i)
                record(period, c, dict(
                    as_of=r["as_of"], p0=r["p0"], w=r["w"], bucket=r["bucket"],
                    dev_pct=r["dev_pct"], prev_as_of=r["prev_as_of"],
                    prev_new=[{"step": int(q["step"]), "price": float(q["price"])} for q in r["fresh"]],
                    inherited=[{"step": int(q["step"]), "price": float(q["price"])} for q in r["inherited"]],
                    final=[{"step": int(q["step"]), "price": float(q["price"])} for q in r["final"]],
                    n_final=len(r["final"]), seeded=True,
                    ts=time.strftime("%Y-%m-%d %H:%M")))
                n_ok += 1
            except Exception:
                pass
        if verbose:
            print(f"  {c}: 累计 {n_ok} 条", flush=True)
    print(f"[seed] {period} H={H}：{len(codes)} 只 × {len(idxs)} 个时点 → 写入 {n_ok} 条快照", flush=True)
    return n_ok


def snapshot_status():
    """快照积累情况：文件数、总条数、覆盖股票数、时间跨度。"""
    if not os.path.isdir(SNAP_DIR):
        return {"files": 0, "rows": 0, "codes": 0}
    files, rows, codes, spans = 0, 0, set(), []
    for fn in os.listdir(SNAP_DIR):
        if not fn.endswith(".jsonl"):
            continue
        files += 1
        codes.add(fn[:-6])
        with open(os.path.join(SNAP_DIR, fn), encoding="utf-8") as fh:
            dates = []
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                rows += 1
                try:
                    dates.append(json.loads(line).get("as_of"))
                except Exception:
                    pass
            if dates:
                spans.append((min(dates), max(dates)))
    return dict(files=files, rows=rows, codes=len(codes),
                earliest=min((s[0] for s in spans), default=None),
                latest=max((s[1] for s in spans), default=None))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--code", default=None)
    ap.add_argument("--fit", action="store_true")
    ap.add_argument("--dates", type=int, default=18)
    ap.add_argument("--seed", action="store_true", help="批量生成快照链，积累线上样本")
    ap.add_argument("--status", action="store_true", help="看快照积累情况")
    ap.add_argument("--stocks", type=int, default=8)
    ap.add_argument("--back", type=int, default=14)
    a = ap.parse_args()
    if a.status:
        print(json.dumps(snapshot_status(), ensure_ascii=False, indent=1))
    if a.seed:
        seed(a.period, a.H, back=a.back)
        print(json.dumps(snapshot_status(), ensure_ascii=False, indent=1))
    if a.fit:
        fit_weight(a.period, a.H, n_dates=a.dates)
    if a.code:
        from trend.data import TrendData
        from trend.path_sim import simulate
        td = TrendData(a.period)
        sim = simulate(td, a.code, H=a.H)
        r = roll_forward(td, a.code, a.H, sim)
        print(json.dumps({k: v for k, v in r.items() if k not in ("inherited", "fresh", "final")},
                         ensure_ascii=False, indent=1))
        print("继承点数", len(r["inherited"]), "新预测点数", len(r["fresh"]), "融合点数", len(r["final"]))
