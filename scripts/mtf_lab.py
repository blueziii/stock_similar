# -*- coding: utf-8 -*-
"""多周期融合验证：以日线预测为主，把周线、月线在同一时点的预测加权融进去，看是否更准。

对齐方式：
- 以日线时间轴为基准取随机时点 t0（要求此前 250 根、此后 60 根都有数据）
- 周线/月线各取「日期 <= t0」的最后一根，模板长度用各自最优（52 周 / 24 月）
- 预测档位选与日线 60 天日历长度最接近的：周线 13 周、月线 3 月
- 实际收益统一用日线 t0 → t0+60 的收益

对比：
  日线单独 / 周线单独 / 月线单独 / 等权融合 / 按各周期历史相关加权

用法：python scripts/mtf_lab.py [样本数]
"""
import os, sys, time, bisect, datetime
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS, MAIN_H

W_CAL = {"d": 60, "w": 13, "m": 3}          # 共同 horizon ≈ 3 个月
LEN = {"d": 120, "w": 52, "m": 24}          # 各周期最优模板长度
# 各档位历史排序相关（validate.py 实测），用来当融合权重
IC = {("d", 60): 0.642, ("d", 120): 0.510,
      ("w", 13): 0.434, ("w", 26): 0.597,
      ("m", 3): 0.617, ("m", 6): 0.532}
ENG = {}


def eng(p):
    if p not in ENG:
        ENG[p] = Engine(p)
    return ENG[p]


def ds(p):
    return eng(p).get(p)


def dkey(p, s):
    if p == "w":
        y, w = int(s[:4]), int(s[5:])
        return datetime.date.fromisocalendar(y, w, 5).toordinal()
    if p == "m":
        return datetime.date(int(s[:4]), int(s[5:7]), 28).toordinal()
    return datetime.date(*map(int, s.split("-"))).toordinal()


_DK = {}


def dkeys(p):
    if p not in _DK:
        d = ds(p)
        _DK[p] = [dkey(p, s) for s in d.dates]
    return _DK[p]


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


def pred_at(p, code, tgt_ord, W=None):
    """在 <= tgt 的最后时点，用该周期最优模板长度做预测，返回主档位（或指定 W）的摘要"""
    d = ds(p)
    if code not in d.idx:
        return None
    j = d.idx[code]
    ks = dkeys(p)
    i = bisect.bisect_right(ks, tgt_ord) - 1
    if i < 10:
        return None
    L = min(LEN[p], i + 1)
    i0 = i - L + 1
    if not np.isfinite(d.Lg[i0:i + 1, j]).all():
        return None
    try:
        r = eng(p).analog(p, code, i0, i, 0.85, w=PRESETS["heavy"], multi=False)
    except Exception:
        return None
    ww = W if W is not None else MAIN_H[p]
    s = next((x for x in r["stats"] if x["W"] == ww), None)
    if s is None:
        return None
    return {"med": s.get("fmed", s["median"]), "win": s["win"],
            "p10": s.get("fp10", s["p10"]), "p90": s.get("fp90", s["p90"]),
            "W": ww}


def main(N=60, seed=777):
    dd = ds("d")
    codes = [c for c in dd.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)
    J = 60
    recs = []
    done, t0 = 0, time.time()
    for code in codes:
        if done >= N:
            break
        j = dd.idx[code]
        ok = np.where(np.isfinite(dd.Lg[:, j]))[0]
        if len(ok) < 250 + J + 20:
            continue
        i1 = int(rng.integers(int(ok[0]) + 250, int(ok[-1]) - J))
        tgt = dkeys("d")[i1]
        act = float(np.expm1(dd.Lg[i1 + J, j] - dd.Lg[i1, j])) * 100
        if not np.isfinite(act):
            continue
        pd_ = pred_at("d", code, tgt, W_CAL["d"])
        pw = pred_at("w", code, tgt, W_CAL["w"])
        pm = pred_at("m", code, tgt, W_CAL["m"])
        if pd_ is None:
            continue
        recs.append({"d": pd_, "w": pw, "m": pm, "act": act})
        done += 1
        if done % 20 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    print(f"\n=== {len(recs)} 个样本（{dd.dates[0]}~{dd.dates[-1]} 区间内随机时点，"
          f"共同 horizon ≈ 3 个月）===\n")

    def report(name, vals):
        a = np.array(vals)
        p, act = a[:, 0], a[:, 1]
        lo, hi = a[:, 2], a[:, 3]
        print(f"{name:<16}{len(a):>5}{np.mean(np.abs(p-act)):>8.1f}"
              f"{np.mean((p>0)==(act>0))*100:>8.1f}%{spearman(p,act):>8.3f}"
              f"{np.mean((act>=lo)&(act<=hi))*100:>8.1f}%")

    print(f"{'方案':<16}{'样本':>5}{'MAE':>8}{'方向命中':>9}{'相关':>8}{'覆盖':>8}")
    report("日线单独", [(r["d"]["med"], r["act"], r["d"]["p10"], r["d"]["p90"]) for r in recs])
    w3 = [r for r in recs if r["w"]]
    if w3:
        report("周线单独", [(r["w"]["med"], r["act"], r["w"]["p10"], r["w"]["p90"]) for r in w3])
    m3 = [r for r in recs if r["m"]]
    if m3:
        report("月线单独", [(r["m"]["med"], r["act"], r["m"]["p10"], r["m"]["p90"]) for r in m3])

    full = [r for r in recs if r["w"] and r["m"]]
    if len(full) >= 30:
        eq = [(np.mean([r["d"]["med"], r["w"]["med"], r["m"]["med"]]), r["act"],
               np.mean([r["d"]["p10"], r["w"]["p10"], r["m"]["p10"]]),
               np.mean([r["d"]["p90"], r["w"]["p90"], r["m"]["p90"]])) for r in full]
        report("三周期等权", eq)

        wk = [IC[("d", W_CAL["d"])], IC[("w", W_CAL["w"])], IC[("m", W_CAL["m"])]]
        s_ = sum(wk)
        wk = [w / s_ for w in wk]
        wt = []
        for r in full:
            med = wk[0] * r["d"]["med"] + wk[1] * r["w"]["med"] + wk[2] * r["m"]["med"]
            lo = wk[0] * r["d"]["p10"] + wk[1] * r["w"]["p10"] + wk[2] * r["m"]["p10"]
            hi = wk[0] * r["d"]["p90"] + wk[1] * r["w"]["p90"] + wk[2] * r["m"]["p90"]
            wt.append((med, r["act"], lo, hi))
        report("按历史相关加权", wt)
        print(f"（权重：日线 {wk[0]:.2f} / 周线 {wk[1]:.2f} / 月线 {wk[2]:.2f}）")

        # 只看三周期方向一致的那些样本
        agree = [r for r in full if (r["d"]["med"] > 0) == (r["w"]["med"] > 0) == (r["m"]["med"] > 0)]
        if len(agree) >= 20:
            print()
            report("一致样本·日线", [(r["d"]["med"], r["act"], r["d"]["p10"], r["d"]["p90"]) for r in agree])
            report("一致样本·加权", [(wk[0]*r["d"]["med"]+wk[1]*r["w"]["med"]+wk[2]*r["m"]["med"],
                                 r["act"],
                                 wk[0]*r["d"]["p10"]+wk[1]*r["w"]["p10"]+wk[2]*r["m"]["p10"],
                                 wk[0]*r["d"]["p90"]+wk[1]*r["w"]["p90"]+wk[2]*r["m"]["p90"])
                                for r in agree])
            print(f"  （三周期同向的样本 {len(agree)}/{len(full)} = {len(agree)/len(full)*100:.0f}%）")


if __name__ == "__main__":
    a = sys.argv[1:]
    main(int(a[0]) if a else 60)


