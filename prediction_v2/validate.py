# -*- coding: utf-8 -*-
"""验证引擎：滚动样本外 + 预测快照落盘 + 与基线逐项对照。

口径（严格，不接受放宽）：
  - 每个 as_of 时点，模板只能用 as_of 及之前的数据（engine 强制）；
  - 候选片段的「之后 W 期」必须完整早于 as_of（engine 的 as_of 参数保证）；
  - 实际收益只用 as_of 之后的数据，仅用于打分；
  - β/γ、行业状态、相对强度全部只用 as_of 之前的数据。

对照的六个"预测"全部来自同一条 PredictionRecord：
    zero            恒为 0（"没有任何信息"的下限）
    legacy_analog   相似片段总收益的中位（= 旧版的点预测口径）
    decomp          市场 + 行业 + 个股 三段相加（本次新模型）
    market_only     β·M
    industry_only   γ·S
    stock_only      E

用法：
    python -m prediction_v2.validate                 # 周线 26 周，8 个时点 × 120 只
    python -m prediction_v2.validate 4 40            # 快速：4 个时点 × 40 只
    python -m prediction_v2.validate 8 120 w 26 777
"""
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from engine import MAIN_H, TMPL_LEN  # noqa: E402
from prediction_v2.data import P2Data  # noqa: E402
from prediction_v2.predict import predict  # noqa: E402
from prediction_v2.schema import (PredictionRecord, read_jsonl,  # noqa: E402
                                 snapshot_path)
from prediction_v2 import MODEL_VERSION  # noqa: E402

OUT = os.path.join(ROOT, "data", "predictions")
VARIANTS = ("zero", "legacy_analog", "decomp", "market_only", "industry_only", "stock_only")


def rankdata(x):
    x = np.asarray(x, dtype=float)
    order = np.argsort(x, kind="mergesort")
    r = np.empty(len(x), dtype=float)
    r[order] = np.arange(1, len(x) + 1, dtype=float)
    xs = x[order]
    i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[order[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return r


def spearman(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 10:
        return float("nan")
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def pick_dates(p2, n_dates, W):
    """在 [L+W+30, T-1-W] 里均匀取 n_dates 个时点（保证模板、候选池、未来都够）。"""
    from engine import TMPL_LEN
    L = TMPL_LEN.get(p2.period, 52)
    lo = L + W + 30
    hi = p2.T - 1 - W
    if hi <= lo:
        raise ValueError("数据不足以做严格样本外（需要更长历史）")
    idx = np.linspace(lo, hi, n_dates).round().astype(int)
    return sorted(set(int(x) for x in idx))


def actuals(p2, rec):
    """事后才知道的真值（只用于打分）。"""
    d = p2.d
    if rec.symbol not in d.idx:
        return None
    j = int(d.idx[rec.symbol])
    i = int(rec.as_of_index)
    W = int(rec.horizon)
    if i + W >= d.T:
        return None
    a, b = d.Lg[i, j], d.Lg[i + W, j]
    if not (np.isfinite(a) and np.isfinite(b)):
        return None
    act = float(np.expm1(b - a) * 100)
    base = d.base_at(W)
    mk = float(np.expm1(base[i]) * 100) if np.isfinite(base[i]) else np.nan
    k = int(p2.k_of[j])
    ex = p2.ind_excess(i, i + W, k) if k >= 0 else np.nan
    ind = float(np.expm1(ex) * 100) if np.isfinite(ex) else 0.0
    return act, mk, ind


def fill_actuals(path, p2):
    """把事后真值回填进快照（含期内最大回撤），供校准/复盘直接读取。

    推理阶段留下的输入快照一个字不改，只追加 actual_* 与 evaluated 标记。
    """
    from prediction_v2.predict import _mdd, _mdd_from_start, _win_vol
    recs = read_jsonl(path)
    n = 0
    for r in recs:
        a = actuals(p2, r)
        if a is None:
            continue
        act, mk, ind = a
        j = int(p2.d.idx[r.symbol])
        i, W = int(r.as_of_index), int(r.horizon)
        seg = p2.d.Lg[i:i + W + 1, j]
        amdd = _mdd(seg)
        amdd1 = _mdd_from_start(seg)
        avol = _win_vol(seg, W)
        r.actual_return = round(float(act), 3)
        r.actual_market = round(float(mk), 3)
        r.actual_industry = round(float(ind), 3)
        r.actual_mdd = (round(float(amdd), 2) if np.isfinite(amdd) else None)
        r.actual_mdd1 = (round(float(amdd1), 2) if np.isfinite(amdd1) else None)
        r.actual_vol = (round(float(avol), 2) if np.isfinite(avol) else None)
        r.evaluated = True
        n += 1
    if n:
        # 先写 .tmp 再 os.replace：这是**唯一的证据文件**（页面的可信度/案例跨度/最近误差，
        # 以及 calibration_v2 / risk_v2 / incr_v2 / rollcal_v2 / backtest_v2 五个产物都从它派生）。
        # 原来直接 open(path,"w") 先清空再逐条写：中断/磁盘满就是整份报废、无法恢复。
        tmp = path + ".tmp"
        with open(tmp, "w", encoding="utf-8") as f:
            for r in recs:
                f.write(r.to_json() + "\n")
        os.replace(tmp, path)
    return n


def evaluate(recs, p2, tag=""):
    """把记录按「预测档位」汇总，逐变体报 MAE / 命中 / 相关。"""
    rows = []
    for r in recs:
        a = actuals(p2, r)
        if a is None:
            continue
        act, mk, ind = a
        rows.append(dict(r=r, act=act, mk=mk, ind=ind, eps=act - mk - ind))
    if len(rows) < 30:
        print(f"{tag} 有效样本只有 {len(rows)} 条，样本不足")
        return None

    act = np.array([x["act"] for x in rows])
    mk = np.array([x["mk"] for x in rows])
    ind = np.array([x["ind"] for x in rows])
    eps = np.array([x["eps"] for x in rows])
    pred = {}
    pred["zero"] = np.zeros(len(rows))
    pred["legacy_analog"] = np.array([float(np.median(x["r"].analog_returns)) for x in rows])
    pred["decomp"] = np.array([x["r"].predicted_return for x in rows])
    pred["market_only"] = np.array([x["r"].pred_market for x in rows])
    pred["industry_only"] = np.array([x["r"].pred_industry for x in rows])
    pred["stock_only"] = np.array([x["r"].pred_stock for x in rows])

    print(f"\n{tag} 有效样本 {len(rows)} 条"
          f"（{len({x['r'].as_of for x in rows})} 个时点，"
          f"{len({x['r'].symbol for x in rows})} 只股票，"
          f"档位 {sorted({x['r'].horizon for x in rows})} 期）")
    dates = sorted({x["r"].as_of for x in rows})
    dsel = np.array([x["r"].as_of for x in rows])

    def xsec(p, tgt):
        """同一时点内的横截面 IC（再跨时点取平均）。

        这是唯一站得住的「选股能力」口径：混着时点算相关会被「同一时点所有股票共享
        同一次大盘涨跌」污染（V2.0 的 ic_test.py 就是为这个写的）。
        """
        ics = []
        for dt in dates:
            sel = dsel == dt
            if sel.sum() >= 20:
                ic = spearman(p[sel], tgt[sel])
                if np.isfinite(ic):
                    ics.append(ic)
        if len(ics) < 3:
            return float("nan"), float("nan"), len(ics)
        ics = np.array(ics)
        sd = ics.std(ddof=1)
        t = float(ics.mean() / (sd / np.sqrt(len(ics)))) if sd > 1e-12 else float("nan")
        return float(ics.mean()), t, len(ics)

    print(f"{'预测变量':<14}{'MAE':>8}{'命中':>8}{'混合IC':>9}"
          f"{'截面IC':>9}{'t值':>7}  （混合IC 掺了时间维度，别当能力）")
    out = {}
    for v in VARIANTS:
        p = pred[v]
        mae = float(np.mean(np.abs(p - act)))
        hit = float(np.mean((p > 0) == (act > 0)) * 100)
        rho = spearman(p, act)
        ic, t, k = xsec(p, act)
        print(f"{v:<14}{mae:>8.1f}{hit:>7.1f}%{rho:>9.3f}{ic:>9.3f}{t:>7.2f}"
              f"  ({k} 个时点)")
        out[v] = dict(mae=mae, hit=hit, rho=rho, xic=ic, t=t, n_dates=k)

    print(f"\n{'分量 vs 对应的真值':<24}{'MAE':>8}{'猜0的MAE':>10}{'截面IC':>9}{'t值':>7}")
    seg = (("market_only", mk, "市场中位收益"), ("industry_only", ind, "行业超额"),
           ("stock_only", eps, "个股特异收益"))
    for v, tgt, nm in seg:
        p = pred[v]
        mae = float(np.mean(np.abs(p - tgt)))
        z = float(np.mean(np.abs(tgt)))
        ic, t, k = xsec(p, tgt)
        print(f"{v + ' vs ' + nm:<24}{mae:>8.1f}{z:>10.1f}{ic:>9.3f}{t:>7.2f}")
        out[v + "_own"] = dict(mae=mae, zero=z, xic=ic, t=t, target=nm)
    # 市场分量是「每个时点一个数」，横截面 IC 无意义，只能看跨时点
    dm = [(dt, np.mean(pred["market_only"][dsel == dt]), np.mean(mk[dsel == dt]))
          for dt in dates]
    if len(dm) >= 4:
        pm = np.array([x[1] for x in dm])
        am = np.array([x[2] for x in dm])
        print(f"  市场分量的跨时点相关（{len(dm)} 个时点，样本很小）：{spearman(pm, am):+.3f}")
        out["market_time_corr"] = spearman(pm, am)

    lo = np.array([x["r"].quantiles.get("p10", np.nan) for x in rows])
    hi = np.array([x["r"].quantiles.get("p90", np.nan) for x in rows])
    ok = np.isfinite(lo) & np.isfinite(hi)
    cov = float(np.mean((act[ok] >= lo[ok]) & (act[ok] <= hi[ok])) * 100)
    wid = float(np.mean(hi[ok] - lo[ok]))
    print(f"\n区间（p10~p90，标称 80%）：实际覆盖 {cov:.1f}%，平均宽度 {wid:.1f}pt")

    up = np.array([x["r"].up_probability for x in rows])
    yb = (act > 0).astype(float)
    brier = float(np.mean((up - yb) ** 2))
    base_rate = float(yb.mean() * 100)
    brier0 = float(np.mean((yb.mean() - yb) ** 2))
    print(f"上涨概率：均值 {up.mean()*100:.1f}%，实际 {base_rate:.1f}%，"
          f"Brier {brier:.4f}（不用模型猜基础概率 {brier0:.4f}）")
    print("分档校准（预测概率 → 实际上涨比例）：")
    edges = [0, .4, .45, .5, .55, .6, 1.01]
    for a, b in zip(edges[:-1], edges[1:]):
        sel = (up >= a) & (up < b)
        if sel.sum() >= 20:
            print(f"   {a:.2f}~{b:.2f}  n={int(sel.sum()):>4}  "
                  f"预测 {up[sel].mean()*100:5.1f}%  实际 {yb[sel].mean()*100:5.1f}%")

    conf = np.array([x["r"].confidence for x in rows])
    q = np.quantile(conf, [1/3, 2/3])
    print("按置信度分档（只是分档，不代表已校准）：")
    for nm, sel in (("低", conf <= q[0]), ("中", (conf > q[0]) & (conf <= q[1])), ("高", conf > q[1])):
        if sel.sum() >= 15:
            print(f"   {nm} 置信度  n={int(sel.sum()):>4}  "
                  f"MAE {np.mean(np.abs(pred['decomp'][sel]-act[sel])):5.1f}pt  "
                  f"命中 {np.mean((pred['decomp'][sel]>0)==(act[sel]>0))*100:5.1f}%")

    out["interval"] = dict(coverage=cov, width=wid)
    out["prob"] = dict(mean=float(up.mean()), base=base_rate, brier=brier, brier0=brier0)
    out["n"] = len(rows)

    # ---- 附加信号扫描：快照里的状态特征本身有没有信息 ----
    # 这些特征都是 as_of 当时可算的；这里看它们和「之后的总收益 / 个股超额」的秩相关。
    def _col(fn):
        buf = []
        for x in rows:
            try:
                v = fn(x["r"])
                buf.append(float(v) if v is not None else np.nan)
            except Exception:
                buf.append(np.nan)
        return np.array(buf)

    feats = {
        "relative_strength": lambda r: r.relative_strength,
        "mkt.mom": lambda r: r.market_state.get("mom"),
        "mkt.up": lambda r: r.market_state.get("up"),
        "mkt.amt": lambda r: r.market_state.get("amt"),
        "mkt.above": lambda r: r.market_state.get("above"),
        "ind.excess13": lambda r: r.industry_state.get("excess13"),
        "ind.strength_z": lambda r: r.industry_state.get("strength_z"),
        "ind.disp": lambda r: r.industry_state.get("disp"),
        "vol.sd20": lambda r: r.vol_state.get("sd20"),
        "vol.z": lambda r: r.vol_state.get("z"),
        "beta": lambda r: r.beta,
        "gamma": lambda r: r.gamma,
        "eff_n": lambda r: r.eff_n,
        "n_used": lambda r: r.n_used,
    }
    print(f"\n附加信号扫描（秩相关；样本 {len(rows)}，|截面IC| 要 >0.10 且 t>2 才值得再看）")
    print(f"{'特征':<20}{'混合IC':>9}{'截面IC':>9}{'t值':>7}{'截面IC(超额)':>13}")
    for k, fn in feats.items():
        v = _col(fn)
        ic, t, _ = xsec(v, act)
        ic_e, _, _ = xsec(v, eps)
        print(f"{k:<20}{spearman(v, act):>9.3f}{ic:>9.3f}{t:>7.2f}{ic_e:>13.3f}")
        out["ic_" + k] = dict(pooled=spearman(v, act), xic=ic, t=t, xic_excess=ic_e)
    return out


def _run_chunk(args):
    """多进程 worker：一个 chunk 内的 (as_of, code) 全部预测一遍，返回 JSON 行。"""
    period, W, tasks, top, wmode, seed = args
    p2 = P2Data(period)                      # 每个进程各建一次（周线约 3~4s）
    out = []
    skipped = []
    rng = np.random.default_rng(seed)
    for (as_of, code) in tasks:
        try:
            rec = predict(p2, code, as_of=as_of, W=W, top=top, wmode=wmode, rng=rng)
            out.append(rec.to_json())
        except Exception as e:
            # 静默 continue 会让"能算出结果的股票"悄悄变成样本，
            # 而失败的多是历史短/形态不典型/停牌的票——有系统性偏差且没人知道。
            # 这里记录原因，run() 会把它打印出来并与任务数对账。
            skipped.append((code, int(as_of), repr(e)[:80]))
            continue
    if skipped:
        print(f"  [分片] 跳过 {len(skipped)} 个任务，前 3 例：{skipped[:3]}", flush=True)
    return out, skipped


def run(n_dates=8, n_stocks=120, period="w", W=None, seed=2024, reuse=True, jobs=1):
    t0 = time.time()
    p2 = P2Data(period)
    W = int(W or MAIN_H[period])
    dates = pick_dates(p2, n_dates, W)
    print(f"[{MODEL_VERSION}] {period} 周期，档位 {W}，"
          f"数据 {p2.d.dates[0]}~{p2.d.dates[-1]}，行业 {len(p2.ind_names)} 个（申万一级）")
    print("时点：" + " ".join(p2.d.dates[i] for i in dates))

    path = snapshot_path(OUT, period, W, MODEL_VERSION)
    old = read_jsonl(path) if reuse else []
    have = {(r.symbol, r.as_of) for r in old}
    print(f"已有快照 {len(old)} 条：{path}")

    rng = np.random.default_rng(seed)
    codes = [c for c in p2.d.codes if not c.startswith("bj")]
    # 历史门槛**按周期换算**：原来写死"至少 120 根、且首根在 i-60 之前"，
    # 而月线全样本只有 96 个月 → 任何股票都过不了 120 根 → `待预测 0 条`，
    # 月线验收永远是"样本不足 0 条"（不报错，看起来像"数据不够"）。
    min_bars = {"d": 120, "w": 60, "m": 24}.get(period, 60)
    warm = max(12, 2 * int(W))
    # ---- 先把所有待预测任务摊平，再按 jobs 切片（多进程时 CPU 能吃满）----
    tasks = []
    for i in dates:
        if i + W >= p2.T:
            continue
        d = p2.d
        pool = []
        for c in codes:
            j = d.idx[c]
            if not np.isfinite(d.Lg[i, j]) or not np.isfinite(d.Lg[i + W, j]):
                continue
            ok = np.where(np.isfinite(d.Lg[:, j]))[0]
            if len(ok) < min_bars or ok[0] > i - warm:
                continue
            pool.append(c)
        rng.shuffle(pool)
        for c in pool[:n_stocks]:
            if (c, d.dates[i]) in have:
                continue
            tasks.append((i, c))
    print(f"待预测 {len(tasks)} 条，jobs={jobs}，累计 {time.time()-t0:.0f}s", flush=True)

    if not tasks:
        outs = []
    else:
        nch = max(1, int(jobs))
        size = int(np.ceil(len(tasks) / nch))
        chunks = [tasks[k:k + size] for k in range(0, len(tasks), size)]
        args = [(period, W, ch, 30, "heavy", seed + k) for k, ch in enumerate(chunks)]
        if jobs <= 1 or len(chunks) == 1:
            outs = [_run_chunk(a_) for a_ in args]
        else:
            import multiprocessing as mp
            with mp.Pool(min(jobs, len(chunks))) as pool_:
                outs = pool_.map(_run_chunk, args)

    done = 0
    all_skipped = []
    with open(path, "a", encoding="utf-8") as f:
        for k, (lines, skipped) in enumerate(outs):
            all_skipped += skipped
            for s in lines:
                f.write(s + "\n")
            done += len(lines)
            print(f"  分片 {k+1}/{len(outs)} 写入 {len(lines)} 条，"
                  f"累计 {time.time()-t0:.0f}s", flush=True)
    fail = len(tasks) - done
    if fail:
        # 这个数字以前算出来就没人用：样本缺失是**有系统性偏**的（失败的多是历史短/停牌/次新），
        # 而所有下游验收（MAE / 覆盖率 / BSS）都建立在这份快照上，必须让人看见缺了多少。
        print(f"⚠ 有 {fail}/{len(tasks)} 个任务没出结果（{100.0*fail/max(1,len(tasks)):.1f}%），"
              f"样本因此偏向「能算出结果」的股票", flush=True)
        for s in all_skipped[:5]:
            print(f"    例：{s[0]} @ 下标{s[1]}：{s[2]}", flush=True)
    nfill = fill_actuals(path, p2)
    print(f"回填真值 {nfill} 条 → 快照可直接用于校准（python -m prediction_v2.calibrate）")
    recs = read_jsonl(path)
    keep = {p2.d.dates[i] for i in dates}
    use = [r for r in recs if r.horizon == W and r.as_of in keep]
    return evaluate(use, p2, tag=f"[{period} {W} 期]")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 8,
        int(a[1]) if len(a) > 1 else 120,
        a[2] if len(a) > 2 else "w",
        int(a[3]) if len(a) > 3 else None,
        int(a[4]) if len(a) > 4 else 2024,
        jobs=int(a[5]) if len(a) > 5 else max(1, (os.cpu_count() or 2) - 2))
