# -*- coding: utf-8 -*-
"""V2.0 严格样本外验证：候选片段的「后续收益」必须完整发生在预测时点之前。

三种口径同一样本、同一种子、同一套权重，只改时间边界：

  旧（泄漏）  as_of=None    —— engine 原行为，候选池只按数据集总长截断，
                              历史时点会用到「预测时点之后」的走势。
  新（严格）  as_of=i1      —— 候选结束点 si + 最大档位 <= i1，且市场状态标准化
                              只用 i1 之前的数据。
  基线       预测恒为 0    —— 只用来对照「这套方法有没有超出猜 0」。

报的表：
  MAE   —— 预测中位 vs 实际收益的平均绝对误差（pt）
  命中  —— 方向命中率
  相关  —— 跨样本 Spearman（预测中位 vs 实际收益）
  覆盖  —— 大盘基准分位 + 个股超额分位（产品口径）构成的 10~90 区间实际覆盖率
并额外拆「大盘 / 超额」两段，看泄漏到底污染了哪一段。

用法：
    python scripts/validate_oos.py                 # 周线 150 模板
    python scripts/validate_oos.py 150 w 52
    python scripts/validate_oos.py 100 d 120
    python scripts/validate_oos.py 100 m 24 777
"""
import os
import sys
import json
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS, HZ_STD, MAIN_H, TMPL_LEN  # noqa: E402

OUT = os.path.join(HERE, "..", "output")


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


def collect(E, period, L, N=150, seed=1234, mode="strict"):
    """mode: strict / leaky。返回 {W: [(fmed, emed, bmed, fp10, fp90, act, base_act) ...]}"""
    d = E.get(period)
    w = PRESETS["heavy"]
    maxw = max(HZ_STD[period])
    rng = np.random.default_rng(seed)
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng.shuffle(codes)
    per = {}
    used, t0 = 0, time.time()
    for code in codes:
        if used >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        # 需要：模板 L 期 + 严格口径下候选池至少 30 个窗口 + 完整未来 maxw 期
        if len(ok) < L + 2 * maxw + 30:
            continue
        lo = int(max(ok[0] + L - 1, L + maxw + 29))
        hi = int(min(ok[-1], d.T - 1)) - maxw
        if hi - lo < 10:
            continue
        i1 = int(rng.integers(lo, hi))
        try:
            r = E.analog(period, code, i1 - L + 1, i1, 0.85, w=w, multi=False,
                         as_of=(i1 if mode == "strict" else None))
        except Exception:
            continue
        got = 0
        for s in r["stats"]:
            W = s["W"]
            if i1 + W >= d.T:
                continue
            act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
            b = d.base_at(W)[i1]
            if not np.isfinite(act) or not np.isfinite(b):
                continue
            per.setdefault(W, []).append(
                (s["fmed"], s["emed"], s["bmed"], s["fp10"], s["fp90"],
                 act, float(np.expm1(b)) * 100 - 0.0, i1, float(s.get("win", np.nan))))
            got += 1
        if got:
            used += 1
    return per, used, time.time() - t0


def xs_q(d, W):
    """每个时点 t 的横截面 W 期收益 10/90 分位（只用 t..t+W，不含未来）。"""
    a = np.full_like(d.Lg, np.nan)
    a[:-W] = d.Lg[W:] - d.Lg[:-W]
    import warnings
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        q10 = np.expm1(np.nanpercentile(a, 10, axis=1)) * 100
        q90 = np.expm1(np.nanpercentile(a, 90, axis=1)) * 100
    return q10, q90


def naive_cover(d, W, per_W, cache={}):
    """无信息基线区间：用 i1 之前的历史横截面 10/90 分位当区间，看覆盖率。"""
    key = (id(d), W)
    if key not in cache:
        cache[key] = xs_q(d, W)
    q10, q90 = cache[key]
    cov, wid = [], []
    for row in per_W:
        i1 = int(row[7])
        upto = i1 - W
        if upto < 5:
            continue
        lo = float(np.nanmean(q10[:upto + 1]))
        hi = float(np.nanmean(q90[:upto + 1]))
        act = float(row[5])
        if not (np.isfinite(lo) and np.isfinite(hi)):
            continue
        cov.append(lo <= act <= hi)
        wid.append(hi - lo)
    if not cov:
        return float("nan"), float("nan")
    return float(np.mean(cov) * 100), float(np.mean(wid))


def report(tag, per, n_used, secs, period, strict, d=None):
    print(f"\n[{tag}] 模板 {n_used} 个，用时 {secs:.0f}s")
    print(f"{'之后':>5}{'样本':>6}{'MAE':>8}{'命中':>8}{'相关':>8}{'覆盖':>8}"
          f"{'宽度':>7}{'大盘MAE':>9}{'超额MAE':>9}{'超额相关':>9}"
          f"{'大盘猜0':>9}{'超额猜0':>9}{'无信息覆盖':>11}{'无信息宽':>9}")
    rows = {}
    main = MAIN_H[period]
    for W in sorted(per):
        a = np.array(per[W], dtype=object)
        fmed = a[:, 0].astype(float)
        emed = a[:, 1].astype(float)
        bmed = a[:, 2].astype(float)
        fp10 = a[:, 3].astype(float)
        fp90 = a[:, 4].astype(float)
        act = a[:, 5].astype(float)
        base_act = a[:, 6].astype(float)
        ex_act = act - base_act            # 实际的个股超额（相对全市场中位）
        ex_pred = emed
        mark = "  ←主档" if W == main else ""
        mae = float(np.mean(np.abs(fmed - act)))
        hit = float(np.mean((fmed > 0) == (act > 0)) * 100)
        rho = spearman(fmed, act)
        cov = float(np.mean((act >= fp10) & (act <= fp90)) * 100)
        wid = float(np.mean(fp90 - fp10))
        mae_b = float(np.mean(np.abs(bmed - base_act)))
        mae_e = float(np.mean(np.abs(ex_pred - ex_act)))
        rho_e = spearman(ex_pred, ex_act)
        # 两段的「猜 0」基线：大盘直接猜 0、超额直接猜 0
        z_b = float(np.mean(np.abs(base_act)))
        z_e = float(np.mean(np.abs(ex_act)))
        nc, nw = naive_cover(d, W, per[W]) if d is not None else (float("nan"), float("nan"))
        print(f"{W:>5}{len(act):>6}{mae:>8.1f}{hit:>7.1f}%{rho:>8.3f}{cov:>7.1f}%"
              f"{wid:>7.1f}{mae_b:>9.1f}{mae_e:>9.1f}{rho_e:>9.3f}"
              f"{z_b:>9.1f}{z_e:>9.1f}{nc:>10.1f}%{nw:>9.1f}{mark}")
        rows[W] = dict(n=len(act), mae=mae, hit=hit, rho=rho, cov=cov, width=wid,
                       mae_b=mae_b, mae_e=mae_e, rho_e=rho_e, zero_b=z_b, zero_e=z_e,
                       naive_cov=nc, naive_width=nw)

    # ---- 收缩与概率校准：点预测该缩多小？「上涨概率」准不准？ ----
    print(f"\n[{tag}] 收缩与概率校准")
    print(f"{'之后':>5}{'最优k':>7}{'MAE(k*)':>9}{'MAE(k=1)':>9}{'命中(k*)':>9}"
          f"{'预测上涨%':>10}{'实际上涨%':>10}{'MAE(k=0)':>9}")
    for W in sorted(per):
        a = np.array(per[W], dtype=object)
        fmed = a[:, 0].astype(float)
        act = a[:, 5].astype(float)
        win = a[:, 8].astype(float)
        best = (1.0, float(np.mean(np.abs(fmed - act))))
        for k in np.arange(0.0, 1.21, 0.05):
            m = float(np.mean(np.abs(k * fmed - act)))
            if m < best[1]:
                best = (float(k), m)
        hb = float(np.mean((best[0] * fmed > 0) == (act > 0)) * 100)
        m1 = float(np.mean(np.abs(fmed - act)))
        m0 = float(np.mean(np.abs(act)))
        print(f"{W:>5}{best[0]:>7.2f}{best[1]:>9.1f}{m1:>9.1f}{hb:>8.1f}%"
              f"{np.nanmean(win):>10.1f}{np.mean(act > 0)*100:>10.1f}{m0:>9.1f}")
        rows[W].update(best_k=best[0], mae_best=best[1], hit_best=hb,
                       pred_win=float(np.nanmean(win)),
                       actual_up=float(np.mean(act > 0) * 100))
    return rows


def run(N=150, period="w", L=None, seed=1234, save=True):
    L = L or TMPL_LEN[period]
    E = Engine(period)
    d = E.get(period)
    print(f"=== 严格样本外验证 V2.0 ===\n周期 {period} 模板 {L} 期 样本 {N} 种子 {seed}")
    print(f"数据 {d.dates[0]} ~ {d.dates[-1]}（{d.T} 期 × {d.N} 只）权重 heavy")

    per_s, used_s, sec_s = collect(E, period, L, N, seed, "strict")
    rows_s = report("严格 as_of=i1", per_s, used_s, sec_s, period, True, d)
    per_l, used_l, sec_l = collect(E, period, L, N, seed, "leaky")
    rows_l = report("旧口径（泄漏）", per_l, used_l, sec_l, period, False)

    # 猜 0 基线（同一批样本）
    print(f"\n[对照] 基线「永远猜 0」")
    print(f"{'之后':>5}{'样本':>6}{'MAE':>8}{'命中':>8}")
    rows_z = {}
    for W in sorted(per_s):
        act = np.array(per_s[W], dtype=object)[:, 5].astype(float)
        rows_z[W] = dict(n=len(act), mae=float(np.mean(np.abs(act))), hit=0.0)
        print(f"{W:>5}{len(act):>6}{rows_z[W]['mae']:>8.1f}{'-':>8}")

    # 泄漏带来的虚高
    print(f"\n[泄漏的影响] 同一样本，严格 vs 旧口径")
    print(f"{'之后':>5}{'MAE严格':>9}{'MAE旧':>8}{'虚高':>8}"
          f"{'相关严格':>10}{'相关旧':>8}{'命中严格':>10}{'命中旧':>8}{'覆盖严格':>10}{'覆盖旧':>8}")
    rows_d = {}
    for W in sorted(rows_s):
        if W not in rows_l:
            continue
        s, l = rows_s[W], rows_l[W]
        rows_d[W] = dict(mae_gap=l["mae"] - s["mae"], rho_gap=l["rho"] - s["rho"],
                         hit_gap=l["hit"] - s["hit"], cov_gap=l["cov"] - s["cov"])
        print(f"{W:>5}{s['mae']:>9.1f}{l['mae']:>8.1f}{l['mae']-s['mae']:>+8.1f}"
              f"{s['rho']:>10.3f}{l['rho']:>8.3f}{s['hit']:>9.1f}%{l['hit']:>7.1f}%"
              f"{s['cov']:>9.1f}%{l['cov']:>7.1f}%")

    if save:
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, f"validate_oos_{period}_{L}_{seed}.json")
        with open(fp, "w", encoding="utf-8") as f:
            json.dump(dict(period=period, L=L, N=N, seed=seed,
                           data_span=[d.dates[0], d.dates[-1]],
                           strict=rows_s, leaky=rows_l, zero=rows_z, gap=rows_d),
                      f, ensure_ascii=False, indent=1)
        print(f"\n结果已存 {fp}")
    return rows_s, rows_l


if __name__ == "__main__":
    a = sys.argv[1:]
    n = int(a[0]) if a else 150
    p = a[1] if len(a) > 1 else "w"
    L = int(a[2]) if len(a) > 2 else None
    sd = int(a[3]) if len(a) > 3 else 1234
    run(n, p, L, sd)
