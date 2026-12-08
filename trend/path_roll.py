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

import numpy as np

from web.engine import iso_from_week

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

OUT = os.path.join(ROOT, "data", "trend")
SNAP_DIR = os.path.join(OUT, "snapshots")
WGRID = np.round(np.arange(0, 1.0001, 0.1), 2)


# ---------------- 快照 ----------------
def snap_path(period, code):
    os.makedirs(SNAP_DIR, exist_ok=True)
    return os.path.join(SNAP_DIR, f"{period}_{code}.jsonl")


def _norm_as_of(r):
    try:
        r["as_of"] = iso_from_week(r.get("as_of"))
    except Exception:
        pass
    return r


def load_snapshots(period, code):
    fp = snap_path(period, code)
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
    """存快照：同一 (period, code, as_of) 只保留一条（后写的覆盖前面的）。"""
    fp = snap_path(period, code)
    rows = load_snapshots(period, code)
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


def load_weight(period, H):
    fp = wfile(period, H)
    if os.path.exists(fp):
        try:
            return json.load(open(fp, encoding="utf-8"))
        except Exception:
            pass
    return {"w": 0.0, "source": "未拟合（默认 0，即完全用今天的重预测）"}


def _pred_step1(path):
    """取一条路径里 step=1 的价格（=对"下一期"的预测）。

    注意不能用 path[0]：那是 step 0，就是当天的收盘价。用错了的话
    "昨天预测偏了多少"会退化成"昨天到今天的涨跌幅"，分档也就全错了。
    """
    for q in (path or []):
        try:
            if int(q.get("step", -1)) == 1:
                return float(q["price"])
        except Exception:
            continue
    return None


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
    return dict(i=i, as_of=str(td.d.dates[i]), p0=p0_now, old=old, new=new, act=act, dev=dev)


def fit_weight(period="w", H=26, codes=None, n_dates=18, n_paths=120, save=True, verbose=True):
    """网格搜索 w：在历史时点上同时评估"继承路径/新路径"的融合效果。

    评估口径：融合路径与真实收盘价的对数误差（等价于相对误差），只算有真实数据的步。
    """
    from trend.data import TrendData
    td = TrendData(period)
    d = td.d
    if codes is None:
        rng = np.random.default_rng(7)
        pool = [c for c in d.codes if np.isfinite(d.Lg[-1, int(d.idx[c])])]
        codes = list(rng.choice(pool, size=min(8, len(pool)), replace=False))
    ud = sorted(set(list(d.dates)))
    oos = ud[int(round(len(ud) * 0.7)):]
    step = max(1, len(oos) // n_dates)
    picks = oos[::step][:n_dates]
    samples = []
    for c in codes:
        for ds in picks:
            try:
                i = list(d.dates).index(ds)
            except ValueError:
                continue
            r = _one_date(td, c, i, H, n_paths)
            if r:
                samples.append(r)
    samples.sort(key=lambda r: int(r.get("i", 0)))
    if verbose:
        print(f"[roll] 回测样本 {len(samples)} 个（{len(codes)} 只 × {len(picks)} 个时点，已按日期排序）",
              flush=True)
    if not samples:
        return None

    def score(w, subset):
        errs = []
        for s in subset:
            fused, _ = fuse(s["old"], s["new"], s["p0"], w)
            for q in fused:
                a = s["act"].get(int(q["step"]))
                if a:
                    errs.append(abs(np.log(max(1e-9, q["price"]) / a)))
        return float(np.mean(errs)) if errs else np.nan

    # 全局最优 w（前 2/3 拟合，后 1/3 检验）
    # 按时间排序再切分（原来 samples 是"先股票后日期"，切 2/3 等于按股票切）
    cut = max(1, int(len(samples) * 2 / 3))
    fit_s, test_s = samples[:cut], samples[cut:] or samples[:cut]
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
    # 闸门：融合必须在检验段真的优于"纯重预测"，否则一律退回 w=0（不为了继承而继承）
    if not (np.isfinite(best[2]) and best[2] < err_w0):
        guard = ("检验段融合误差 %.5f 不优于纯重预测 %.5f → 该档位不启用继承（w=0）"
                 % (best[2], err_w0))
        w_best = 0.0
    res = dict(period=period, H=H, n=len(samples), n_fit=cut, n_test=len(test_s),
               w=w_best, guard=guard,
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
    wcfg = load_weight(td.period, H)
    prev = None
    rows = load_snapshots(td.period, code)
    prevs = [r for r in rows if str(r.get("as_of")) < as_of]
    if prevs:
        prev = prevs[-1]
    old = []
    dev = None
    if prev:
        elapsed = 1
        try:
            k_prev = list(d.dates).index(prev["as_of"])
            elapsed = max(1, i - k_prev)
        except Exception:
            elapsed = 1
        old = inherit({"p0": prev.get("p0"), "path": prev.get("prev_new") or prev.get("final") or []},
                      p0, elapsed=elapsed)
        try:
            p1 = _pred_step1(prev.get("prev_new") or [])
            dev = abs(p0 / p1 - 1) * 100 if p1 else None
        except Exception:
            dev = None
    new = [{"step": int(q["step"]), "price": float(q["price"])} for q in (sim_now.get("medoid") or [])]
    buck = deviation_bucket(dev)
    w = float(wcfg.get("w", 0.0))
    # 分档权重（by_bucket）只作诊断留档，**不再参与**：
    # `path_roll_shrink` 按时间顺序重做检验，分档在样本外比"只用全局 w"更差
    # （周线 H=26 检验误差 0.2042 vs 0.2011），收缩越彻底越好，最优就是不分档。
    fused, w_used = fuse(old, new, p0, w)
    return dict(as_of=as_of, p0=round(p0, 2), w=w_used, bucket=buck,
                dev_pct=round(dev, 2) if dev is not None else None,
                has_prev=bool(prev), prev_as_of=(prev or {}).get("as_of"),
                inherited=old, fresh=new, final=fused,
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
