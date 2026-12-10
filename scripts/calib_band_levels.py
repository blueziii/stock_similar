# -*- coding: utf-8 -*-
"""区间带的"宽度—覆盖率"取舍：名义 80/60/50% 各是什么样，以及能不能条件化。

现在页面上的带是**名义 80%**：`lo/hi = 中心 × exp(z_k · σ_EWMA · √k)`，z_k 是全档位统一标定。
用户要求"变小、更准"。宽带只有三种改法，这里把前两种量出来：

  ① 降低名义覆盖率（80% → 60% → 50%）：带一定会变窄，但**漏得更多**；
  ② 条件化宽度（按个股当前波动分档标定 z）：高波动股给更宽的带、低波动股更窄，
     在**同样的名义覆盖率**下总宽度更小 → 这才是真正的"更准"；
  ③ 换更好的 σ（已实现波动、波动模型）：属模型改动，本脚本不涉及。

口径：3 折时间顺序样本外（purge = H 期），u = 实际累计对数收益 ÷ (σ·√k) 的经验分位。
评分：实测覆盖率（名义 X% 应≈X%）与 Winkler 分数（区间越窄且不漏越优）。

用法：
    python scripts/calib_band_levels.py                 # w26 / d20 / d60 全部
    python scripts/calib_band_levels.py --period w --H 26
"""
import os
import sys
import json
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

from trend.data import TrendData  # noqa: E402
from trend.trajectory_forecast import ewma_sigma  # noqa: E402

KS = (1, 2, 4, 8, 13, 20, 26)
LEVELS = (0.8, 0.6, 0.5)
OUT = os.path.join(ROOT, "data", "trend", "regime")


def _folds(td, H, folds=3, stride=3):
    T = td.d.T
    ud = np.unique(np.arange(80, T - H - 1))[::stride]
    if len(ud) < (folds + 2) * 5:
        return []
    cuts = np.array_split(ud, folds + 2)
    return [dict(start=int(cuts[b][0]), end=int(cuts[b + 1][0]) if b < folds + 1 else int(T))
            for b in range(2, folds + 2)]


def collect(td, H, stride=3, ks=KS):
    """返回样本：每个 (时点, 股票) 的 u_k = 实际累计对数收益/(σ√k) 与当前波动。"""
    d = td.d
    sig = ewma_sigma(d, td.period)
    Lg = np.asarray(d.Lg, dtype=np.float64)
    rows = []
    for fd in _folds(td, H, stride=stride):
        for i in range(int(fd["start"]), int(min(fd["end"], d.T - H))):
            ok = np.isfinite(Lg[i]) & np.isfinite(Lg[i + H])
            if ok.sum() < 200:
                continue
            idx = np.flatnonzero(ok)
            # 每个时点抽最多 400 只，够用且快
            if idx.size > 400:
                idx = idx[:: max(1, idx.size // 400)][:400]
            s = sig[i, idx]
            good = np.isfinite(s) & (s > 1e-6)
            idx, s = idx[good], s[good]
            if idx.size < 100:
                continue
            for k in ks:
                if i + k >= d.T:
                    continue
                u = (Lg[i + k, idx] - Lg[i, idx]) / (s * np.sqrt(k))
                ok2 = np.isfinite(u)
                if ok2.sum() < 100:
                    continue
                rows.append((int(i), k, u[ok2].astype(np.float32), s[ok2].astype(np.float32)))
    return rows


def evaluate(rows, H, ks=KS, levels=LEVELS):
    """按折标定（训练段分位）→ 在测试段算覆盖率与 Winkler。"""
    by_k = {k: [] for k in ks}
    for (i, k, u, s) in rows:
        by_k[k].append((i, u, s))
    out = {}
    for k in ks:
        items = by_k[k]
        if sum(x[1].size for x in items) < 3000:   # 注意：按**行数**判断，不是按日期数
            continue
        iu = np.concatenate([x[1] for x in items])
        dates = np.concatenate([[x[0]] * x[1].size for x in items])
        keep = np.isfinite(iu)
        iu, dates = iu[keep], dates[keep]
        uu = np.unique(dates)
        cut = uu[int(len(uu) * 0.6)]
        tr = iu[dates < cut]
        te = iu[dates >= cut]
        if tr.size < 500 or te.size < 500:
            continue
        rec = {}
        for lv in levels:
            a = (1.0 - lv) / 2.0
            zlo, zhi = np.quantile(tr, [a, 1 - a])
            cov = float(np.mean((te >= zlo) & (te <= zhi)))
            # Winkler（以 σ√k 为单位，越小越好）
            over = np.maximum(te - zhi, 0) + np.maximum(zlo - te, 0)
            wink = float(np.mean((zhi - zlo) + 2.0 / (1 - lv) * over))
            rec[int(lv * 100)] = dict(zlo=round(float(zlo), 3), zhi=round(float(zhi), 3),
                                      cov=round(cov * 100, 1), winkler=round(wink, 3),
                                      width=round(float(zhi - zlo), 3))
        out[k] = rec
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default=None)
    ap.add_argument("--H", type=int, default=None)
    a = ap.parse_args()
    cfgs = [(a.period, a.H)] if a.period else [
        ("w", 4), ("w", 13), ("w", 26), ("w", 52),
        ("d", 5), ("d", 20), ("d", 60), ("d", 120),
        ("m", 1), ("m", 3), ("m", 6), ("m", 12)]
    os.makedirs(OUT, exist_ok=True)
    store = {}
    for (p, H) in cfgs:
        td = TrendData(p)
        stride = 3 if p != "d" else 10
        rows = collect(td, H, stride=stride)
        res = evaluate(rows, H)
        if not res:
            print("%s H=%d 样本不足" % (p, H))
            continue
        store["%s_%d" % (p, H)] = res
        print("\n=== %s H=%d（样本外：训练段前 60%% 标定，后 40%% 检验）===" % (p, H))
        print("  %-3s %14s %14s %14s" % ("k", "名义80%", "名义60%", "名义50%"))
        for k in sorted(res):
            cells = []
            for lv in (80, 60, 50):
                r = res[k].get(lv)
                cells.append("cov %4.1f%% w=%5.2f" % (r["cov"], r["width"]) if r else "—")
            print("  %-3d %s" % (k, "  ".join("%14s" % c for c in cells)))
        # 汇总（所有 k 平均）
        for lv in (80, 60, 50):
            covs = [res[k][lv]["cov"] for k in res if lv in res[k]]
            wid = [res[k][lv]["width"] for k in res if lv in res[k]]
            if covs:
                print("  名义 %d%%：实测覆盖 %.1f%%（应≈%d%%），平均带宽 %.2fσ√k" % (
                    lv, float(np.mean(covs)), lv, float(np.mean(wid))))
    # 额外存一份"z 缩放比"：z(名义 L) / z(名义 80%)，供页面按档位换算
    ratio = {}
    for key, res in store.items():
        rr = {}
        for lv in (60, 50):
            num = [abs(res[k][lv]["zhi"] - res[k][lv]["zlo"]) for k in res if lv in res[k]]
            den = [abs(res[k][80]["zhi"] - res[k][80]["zlo"]) for k in res if 80 in res[k]]
            rr[lv] = round(float(np.mean(num) / np.mean(den)), 3) if num and den else None
        ratio[key] = rr
    store["_ratio"] = ratio
    fp = os.path.join(OUT, "band_levels.json")
    json.dump(store, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("\n写入 %s" % fp)


if __name__ == "__main__":
    main()



