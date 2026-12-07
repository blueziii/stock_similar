# -*- coding: utf-8 -*-
"""归因分析：预测为什么不准。

把误差拆成三块，分别计它们贡献了多少：
  1. 大盘那一段   —— 预测"相似片段之后的大盘中位" vs 实际大盘
  2. 个股超额那段 —— 预测"相对大盘多涨多少" vs 实际超额
  3. 平滑损失     —— 用中位数/均值预测，天然只能给"中心"，实现值在分布两翼

另外判断"是否已达信息上限"：
  如果把单个模板的残差标准差，和"这 300 段相似片段自身分布的宽度"比，
  两者接近 → 说明再改算法也提不动了（预测分布就是宽）；
  残差 >> 片段间宽度 → 说明"当期环境和历史片段环境不同"是主因。

用法：python scripts/attrib_lab.py [样本数]
"""
import os, sys, time
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "web"))
from engine import Engine, PRESETS, MAIN_H


def rankdata(x):
    x = np.asarray(x, dtype=float)
    o = np.argsort(x, kind="mergesort")
    r = np.empty(len(x)); r[o] = np.arange(1, len(x) + 1, dtype=float)
    xs = x[o]; i = 0
    while i < len(xs):
        j = i
        while j + 1 < len(xs) and xs[j + 1] == xs[i]:
            j += 1
        if j > i:
            r[o[i:j + 1]] = (i + 1 + j + 1) / 2.0
        i = j + 1
    return r


def sp(a, b):
    ok = np.isfinite(a) & np.isfinite(b)
    if ok.sum() < 15:
        return float("nan")
    ra, rb = rankdata(a[ok]), rankdata(b[ok])
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return float("nan")
    return float(np.corrcoef(ra, rb)[0, 1])


def run(N=120, period="w", L=52, seed=1234):
    E = Engine(period)
    d = E.get(period)
    w = PRESETS["heavy"]
    W = MAIN_H[period]
    codes = [c for c in d.codes if not c.startswith("bj")]
    rng = np.random.default_rng(seed)
    rng.shuffle(codes)

    R = []
    done, t0 = 0, time.time()
    for code in codes:
        if done >= N:
            break
        j0 = d.idx[code]
        ok = np.where(np.isfinite(d.Lg[:, j0]))[0]
        if len(ok) < L + 130:
            continue
        lo, hi = int(ok[0]) + L, int(ok[-1]) - 130
        if hi <= lo:
            continue
        i1 = int(rng.integers(lo, hi))
        try:
            r = E.analog(period, code, i1 - L + 1, i1, 0.85, w=w, multi=False)
        except Exception:
            continue
        s = next((x for x in r["stats"] if x["W"] == W), None)
        if s is None or i1 + W >= d.T:
            continue
        act = float(np.expm1(d.Lg[i1 + W, j0] - d.Lg[i1, j0])) * 100
        b = float(d.base_at(W)[i1])
        if not (np.isfinite(act) and np.isfinite(b)):
            continue
        act_base = float(np.expm1(b)) * 100
        R.append(dict(
            pred=s.get("fmed", s["median"]), pbase=s.get("bmed"), pex=s.get("emed"),
            act=act, abase=act_base, aex=act - act_base,
            halfwidth=(s["p90"] - s["p10"]) / 2.563,   # 近似片段间标准差
            win=s["win"], n=s["n"]))
        done += 1
        if done % 40 == 0:
            print(f"  {done}/{N} {time.time()-t0:.0f}s", flush=True)

    a = {k: np.array([r[k] for r in R], dtype=float) for k in R[0]}
    print(f"\n=== {len(R)} 个模板（{period}，模板 {L} 期，主档位 {W}）===")

    def mae(x, y):
        return float(np.mean(np.abs(x - y)))

    print("\n【一】总误差")
    print(f"  预测中位 vs 实际         MAE {mae(a['pred'], a['act']):5.1f}pt　"
          f"残差标准差 {np.std(a['act'] - a['pred']):5.1f}pt")

    print("\n【二】拆成两段，各自的误差")
    print(f"  ① 大盘：预测 vs 实际      MAE {mae(a['pbase'], a['abase']):5.1f}pt　"
          f"相关 {sp(a['pbase'], a['abase']):+.3f}")
    print(f"  ② 超额：预测 vs 实际      MAE {mae(a['pex'], a['aex']):5.1f}pt　"
          f"相关 {sp(a['pex'], a['aex']):+.3f}")
    print(f"  两段误差平方占比：大盘 {np.var(a['abase']-a['pbase'])/np.var(a['act']-a['pred'])*100:.0f}%"
          f"　超额 {np.var(a['aex']-a['pex'])/np.var(a['act']-a['pred'])*100:.0f}%")

    print("\n【三】方差由谁主导")
    print(f"  实际总收益的方差 {np.var(a['act']):6.1f}pt²")
    print(f"  其中大盘那段占 {np.var(a['abase'])/np.var(a['act'])*100:5.0f}%"
          f"（实际收益与大盘的相关 {sp(a['act'], a['abase']):+.3f}）")
    print(f"  超额那段占     {np.var(a['aex'])/np.var(a['act'])*100:5.0f}%")

    print("\n【四】是否已达信息上限")
    res = np.std(a['act'] - a['pred'])
    print(f"  单个模板的残差标准差     {res:5.1f}pt")
    print(f"  这 300 段相似片段自身的分布宽度 {np.mean(a['halfwidth']):5.1f}pt（1σ 近似）")
    print(f"  比值 {res/np.mean(a['halfwidth']):.2f}"
          f"　→ {'残差主要来自片段分布本身（再改算法也提不动）' if res/np.mean(a['halfwidth']) < 1.3 else '残差明显超出片段分布 → 当期环境与历史片段不同是主因'}")

    print("\n【五】平滑损失")
    print(f"  预测值的分散度 {np.std(a['pred']):5.1f}pt　实际值的分散度 {np.std(a['act']):5.1f}pt"
          f"　比值 {np.std(a['pred'])/np.std(a['act']):.2f}")
    print(f"  实际落在预测 10~90 区间内 {np.mean((a['act'] >= a['pred'] - (a['halfwidth']*1.28)*0.78) & (a['act'] <= a['pred'] + (a['halfwidth']*1.28)*1.32))*100:.0f}%")

    print("\n【六】按实际涨跌幅分组看误差（大跌的时候最容易错？）")
    qs = np.quantile(a['act'], [0.25, 0.5, 0.75])
    for nm, sel in (("实际最差 25%", a['act'] <= qs[0]),
                    ("实际中间 50%", (a['act'] > qs[0]) & (a['act'] <= qs[2])),
                    ("实际最好 25%", a['act'] > qs[2])):
        if sel.sum() < 10:
            continue
        print(f"  {nm:<12} n={sel.sum():>3}　实际均值 {np.mean(a['act'][sel]):+6.1f}%　"
              f"预测均值 {np.mean(a['pred'][sel]):+6.1f}%　MAE {mae(a['pred'][sel], a['act'][sel]):5.1f}pt")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(int(a[0]) if a else 120)
