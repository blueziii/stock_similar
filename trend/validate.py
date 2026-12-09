# -*- coding: utf-8 -*-
"""趋势引擎的验收：严格时间顺序样本外 + Purge + 分组消融 + 时间块 bootstrap。

验收口径（沿用前面几轮定下的规矩）：
  - 折间 Purge：训练样本的标签必须在测试段开始前成熟（`didx + H <= test_start`）；
  - 只报 Macro-F1 / Balanced Acc / MCC / Brier / LogLoss，不报"总体准确率"；
  - 每次消融用**同一批测试样本**，特征组只增不减（A ⊂ B ⊂ C）；
  - 置信区间用**连续时点块** bootstrap（同一时点股票相关、相邻时点标签重叠）。

用法：
    python -m trend.validate --period w --H 13 --stride 2 --folds 3 --model lgbm
    python -m trend.validate --smoke          # 小样本快速冒烟
"""
import os
import sys
import json
import time
import argparse

import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score, matthews_corrcoef, log_loss

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)

from trend.data import TrendData, CLS_NAMES, FEATURE_GROUP  # noqa: E402
from trend.model import fit_predict  # noqa: E402
from trend.calib import calibrate, compare_calibration, regime_edges, regime_of  # noqa: E402
from trend import ENGINE_VERSION  # noqa: E402

OUT = os.path.join(ROOT, "data", "trend")
ABLATIONS = {"A": ("A",), "AB": ("A", "B"), "ABC": ("A", "B", "C"),
             "ABCD": ("A", "B", "C", "D")}


def acc_at_cov(p, y, covs=(0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0)):
    """**选择性预测**：只对"最有把握的那部分"出结论，看命中率随覆盖率怎么变。

    两种口径都给：
      · `cls`  ：三分类命中（预测类别 == 实际类别），把握度 = max(p)
      · `dir`  ：只看上涨/下跌（震荡样本剔除），把握度 = |p(涨) − p(跌)|
    返回 {coverage: 命中率}，以及"要达到 target 最少需要放弃多少样本"。

    为什么必须这么报：整体命中率被"震荡"这个大类稀释，而且没有方向能力时整体就是 50%。
    但如果有排序能力，**放弃一部分样本**之后命中率可以显著高于 50%——
    这时只能说"在最有把握的 X% 上命中 Y%"，不能说"模型准确率 Y%"。
    """
    out = {}
    y = np.asarray(y)
    p = np.asarray(p, dtype=float)
    if p.ndim != 2 or p.shape[1] < 2 or len(y) < 200:
        return out
    # --- 二分类（如"最强 30% vs 最弱 30%"）：只有方向口径，没有"震荡" ---
    if p.shape[1] == 2:
        conf = p.max(axis=1)
        pred = p.argmax(axis=1)
        ok = np.isfinite(conf) & (y >= 0)
        idx_all = np.where(ok)[0]
        if len(idx_all) < 200:
            return out
        order = idx_all[np.argsort(-conf[idx_all])]
        nn = len(idx_all)
        dirs = {}
        for c in covs:
            k = max(1, int(round(nn * c)))
            idx = order[:k]
            dirs[f"{int(round(c*100))}%"] = round(float(np.mean(pred[idx] == y[idx])) * 100, 1)
        out["dir"] = dirs
        out["dir_all"] = dirs.get("100%")
        out["dir_n"] = int(nn)
        for c in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1, 0.05):
            k = max(1, int(round(nn * c)))
            idx = order[:k]
            hit = float(np.mean(pred[idx] == y[idx])) * 100
            if hit >= 70.0:
                out["dir_reach70"] = dict(coverage_pct=round(c * 100, 1), acc_pct=round(hit, 1))
                break
        else:
            out["dir_reach70"] = None
        return out
    if p.shape[1] < 3:
        return out
    # --- 三分类 ---
    conf = p.max(axis=1)
    pred = p.argmax(axis=1)
    ok = np.isfinite(conf) & (y >= 0)
    order = np.argsort(-np.where(ok, conf, -np.inf))
    n = int(ok.sum())
    cls = {}
    for c in covs:
        k = max(1, int(round(n * c)))
        idx = order[:k]
        cls[f"{int(round(c*100))}%"] = round(float(np.mean(pred[idx] == y[idx])) * 100, 1)
    out["cls"] = cls
    # --- 方向（剔除震荡）---
    m = ok & (y != 1)
    if m.sum() >= 200:
        pu, pd = p[:, 2], p[:, 0]
        c2 = np.abs(pu - pd)
        pm = (pu > pd).astype(int)          # 1=看涨 0=看跌
        idx_all = np.where(m)[0]
        order2 = idx_all[np.argsort(-c2[idx_all])]
        nn = len(idx_all)
        dirs = {}
        for c in covs:
            k = max(1, int(round(nn * c)))
            idx = order2[:k]
            hit = float(np.mean((pm[idx] == 1) == (y[idx] == 2))) * 100
            dirs[f"{int(round(c*100))}%"] = round(hit, 1)
        out["dir"] = dirs
        # 达到 70% 需要放弃多少
        hit_all = None
        for c in (1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.15, 0.1):
            k = max(1, int(round(nn * c)))
            idx = order2[:k]
            hit = float(np.mean((pm[idx] == 1) == (y[idx] == 2))) * 100
            if hit_all is None:
                hit_all = hit
            if hit >= 70.0:
                out["dir_reach70"] = dict(coverage_pct=round(c * 100, 1), acc_pct=round(hit, 1))
                break
        else:
            out["dir_reach70"] = None
        out["dir_all"] = round(hit_all, 1) if hit_all is not None else None
        out["dir_n"] = int(nn)
    return out


def evaluate(p, y):
    pred = p.argmax(axis=1)
    return dict(
        macro_f1=float(f1_score(y, pred, average="macro")),
        bal_acc=float(balanced_accuracy_score(y, pred)),
        mcc=float(matthews_corrcoef(y, pred)),
        brier=float(np.mean(np.sum((p - np.eye(3)[y]) ** 2, axis=1))),
        logloss=float(log_loss(y, p, labels=[0, 1, 2])),
        n=int(len(y)),
        dist={CLS_NAMES[k]: round(float(np.mean(y == k)), 3) for k in (0, 1, 2)},
        pred_dist={CLS_NAMES[k]: round(float(np.mean(pred == k)), 3) for k in (0, 1, 2)},
    )


def block_boot_ci(metric_fn, y, p1, p0, didx, L=2, n_boot=200, seed=7):
    """连续时点块 bootstrap：p1 相对 p0 的指标差（正=更好）的 95% 区间。"""
    uniq = sorted(set(didx.tolist()))
    nb = len(uniq)
    if nb < 5:
        return np.nan, np.nan, np.nan
    rng = np.random.default_rng(seed)
    idx_of = {u: np.flatnonzero(didx == u) for u in uniq}
    vals = []
    for _ in range(n_boot):
        picks = []
        while len(picks) < nb:
            st = int(rng.integers(0, nb))
            picks += [uniq[(st + k) % nb] for k in range(L)]
        # 重复抽中的块必须**重复计入**。原来用 `np.isin(didx, picks)` 只做了集合判断，
        # 等于每次重抽都"随机丢掉一部分块"，抽样方差被低估（实测 CI 只有正确口径的 78%），
        # 而"ABC 相对 A 有没有增量"的唯一硬判据就是这个 CI。
        # 同一 bug 在 trend/path_market.py 里已经按 `np.concatenate` 修过，这里是它的副本。
        sel = np.concatenate([idx_of[p] for p in picks[:nb]] if nb else [np.array([], dtype=int)])
        if sel.size < 200:
            continue
        try:
            vals.append(metric_fn(y[sel], p1[sel]) - metric_fn(y[sel], p0[sel]))
        except Exception:
            continue
    if not vals:
        return np.nan, np.nan, np.nan
    v = np.array(vals)
    return float(np.mean(v)), float(np.percentile(v, 2.5)), float(np.percentile(v, 97.5))


def macro_f1_of(y, p):
    return float(f1_score(y, p.argmax(axis=1), average="macro"))


def run(period="w", H=13, stride=2, folds=3, model="lgbm", tau_c=0.5,
        min_train_dates=8, seed=0, smoke=False, save=True, min_hist=80):
    t0 = time.time()
    td = TrendData(period)
    print(f"[{ENGINE_VERSION}] {period} 周期，目标 {H} 期，stride {stride}，模型 {model}")
    P = td.panel(H=H, stride=stride, tau_c=tau_c, min_hist=min_hist)
    X, y, dates, didx = P["X"], P["y"], P["dates"], P["didx"]
    feats = P["features"]
    udates = sorted(set(dates.tolist()))
    print(f"面板：{X.shape[0]} 行 × {X.shape[1]} 特征，{len(udates)} 个时点"
          f"（{udates[0]} ~ {udates[-1]}）　类别占比 "
          + " ".join(f"{CLS_NAMES[k]}={np.mean(y == k):.2f}" for k in (0, 1, 2))
          + f"　构建 {time.time()-t0:.0f}s")

    # ---- 折划分：按时间顺序，测试段逐折后移 ----
    n = len(udates)
    test_size = max(3, int(round(n / (folds + 1))))
    res = {"engine": ENGINE_VERSION, "period": period, "H": H, "stride": stride,
           "model": model, "tau_c": tau_c, "n_rows": int(X.shape[0]),
           "n_dates": n, "folds": []}

    for f in range(folds):
        te_start = n - (folds - f) * test_size
        te_end = te_start + test_size
        if te_start < min_train_dates:
            continue
        te_dates = udates[te_start:te_end]
        te_mask = np.isin(dates, te_dates)
        te_start_i = int(didx[te_mask].min())
        # Purge：训练标签必须在测试段开始前成熟
        tr_mask = (didx + H <= te_start_i)
        if tr_mask.sum() < 3000:
            continue
        yte = y[te_mask]
        prior = np.bincount(y[tr_mask], minlength=3) / max(1, tr_mask.sum())
        p_prior = np.tile(prior, (len(yte), 1))
        trivial = evaluate(p_prior, yte)
        line = [f"折 {f+1}: 训练 {int(tr_mask.sum())} 行 / 测试 {int(te_mask.sum())} 行"
                f"（测试 {te_dates[0]} ~ {te_dates[-1]}）"]
        fold = {"fold": f + 1, "train_rows": int(tr_mask.sum()), "test_rows": int(te_mask.sum()),
                "test_dates": [te_dates[0], te_dates[-1]],
                "trivial_prior": trivial, "ablations": {}}
        prev_p = None
        for ab, groups in ABLATIONS.items():
            cols = [i for i, fn in enumerate(feats) if FEATURE_GROUP[fn] in groups]
            m, p = fit_predict(model, X[tr_mask][:, cols], y[tr_mask], X[te_mask][:, cols],
                               seed=seed)
            met = evaluate(p, y[te_mask])
            fold["ablations"][ab] = met
            line.append(f"    {ab:<3} feats={len(cols):<3} macroF1={met['macro_f1']:.3f} "
                        f"balAcc={met['bal_acc']:.3f} MCC={met['mcc']:.3f} Brier={met['brier']:.3f}")
            if ab == "A":
                fold["_pA"] = p
            if ab == "ABC":
                fold["_test_p"] = p
            if ab == "ABCD":
                fold["_pABCD"] = p
        # 相对 A 组 / 相对 ABC 的 CI
        if "_pABCD" in fold:
            gm2, lo2, hi2 = block_boot_ci(macro_f1_of, y[te_mask], fold["_pABCD"], fold["_test_p"],
                                          didx[te_mask], L=2)
            fold["gain_ABCD_vs_ABC"] = dict(mean=gm2, lo=lo2, hi=hi2)
            line.append(f"    ABCD − ABC 的 Macro-F1 增量 {gm2:+.4f}  95%CI [{lo2:+.4f}, {hi2:+.4f}]")
        # 概率校准（参数只用训练段内部切出的校准子段）
        try:
            import numpy as np2
            tr_i = didx[tr_mask]
            thr = float(np2.quantile(tr_i, 0.8))
            fit_mask = tr_mask & (didx < thr)
            cal_mask = tr_mask & (didx >= thr)
            best_key = "ABCD" if "_pABCD" in fold else "ABC"
            cols_best = [i for i, fn in enumerate(feats)
                         if FEATURE_GROUP[fn] in ABLATIONS[best_key]]
            if fit_mask.sum() > 20000 and cal_mask.sum() > 2000:
                _, p_cal_only = fit_predict(model, X[fit_mask][:, cols_best], y[fit_mask],
                                            X[cal_mask][:, cols_best], seed=seed)
                p_best = fold["_pABCD"] if best_key == "ABCD" else fold["_test_p"]
                calres = calibrate(p_cal_only, y[cal_mask], p_best, y[te_mask])
                # 分组标定：按「当时的市场 20 期动量」分 5 档（分位点只用训练段）
                col_mom = feats.index("mkt_mom20") if "mkt_mom20" in feats else 0
                edges = regime_edges(X[fit_mask][:, col_mom])
                g_cal = regime_of(X[cal_mask][:, col_mom], edges)
                g_te = regime_of(X[te_mask][:, col_mom], edges)
                prior_tr = np.bincount(y[fit_mask], minlength=3) / max(1, fit_mask.sum())
                gc = compare_calibration(p_cal_only, y[cal_mask], g_cal, prior_tr,
                                         p_best, y[te_mask], g_te)
                calres["grouped"] = dict(brier=gc["grouped"], n_groups=gc["n_groups"],
                                         params=gc["params"], edges=[float(x) for x in edges])
                fold["calibration"] = dict(group=best_key, **calres)
                line.append("    概率校准（" + best_key + "）："
                            f"raw Brier={calres['raw']['brier']:.4f} → "
                            f"temp={calres['temp']['brier']:.4f} / "
                            f"prior={calres['prior']['brier']:.4f} / "
                            f"temp+prior={calres['temp+prior']['brier']:.4f} / "
                            f"分组={gc['grouped']:.4f}（{gc['n_groups']} 组）"
                            f"　先验基准={calres['prior_only']['brier']:.4f}"
                            f"　(T={calres['params']['T']:.2f}, λ={calres['params']['lam']:.2f})")
        except Exception as e:
            line.append(f"    概率校准失败：{e}")

        # 相对 A 组的 CI（ABC 的增量价值）
        gm, lo, hi = block_boot_ci(macro_f1_of, y[te_mask], fold["_test_p"], fold["_pA"],
                                   didx[te_mask], L=2)
        fold["gain_ABC_vs_A"] = dict(mean=gm, lo=lo, hi=hi)
        line.append(f"    基准（只用训练集类别先验）macroF1={trivial['macro_f1']:.3f} "
                    f"MCC={trivial['mcc']:.3f} Brier={trivial['brier']:.3f}")
        line.append(f"    ABC − A 的 Macro-F1 增量 {gm:+.4f}  95%CI [{lo:+.4f}, {hi:+.4f}]")
        # 方向命中：把三分类的"上涨/下跌"当二分类看（震荡不计入）。
        # 必须在这里算 —— 下面的 pop 会把预测数组从 fold 里删掉（JSON 不存大数组）。
        # 注意 `_test_p` 是**概率矩阵 (n,3)**（0=下跌 1=震荡 2=上涨），要先取 argmax 成类别。
        try:
            yt = np.asarray(y[te_mask])
            pp = np.asarray(fold["_test_p"], dtype=float)
            if pp.ndim == 2 and pp.shape[1] >= 3:
                cls = pp.argmax(axis=1)
                m = np.isfinite(yt) & (yt != 1)
                if m.sum() > 100:
                    hit = float(np.mean((cls[m] == 2) == (yt[m] == 2)))
                    base = max(float(np.mean(yt[m] == 2)), float(np.mean(yt[m] == 0)))
                    fold["dir_hit"] = round(hit * 100, 1)
                    fold["dir_base"] = round(base * 100, 1)
                    fold["dir_n"] = int(m.sum())
                    line.append(f"    方向命中（不含震荡，n={m.sum()}）{hit*100:.1f}%"
                                f"　永远猜多数方向 {base*100:.1f}%")
                    # 选择性预测：只在最有把握的样本上出结论时，命中率能到多少
                    aac = acc_at_cov(pp, yt)
                    if aac:
                        fold["acc_at_cov"] = aac
                        if aac.get("dir"):
                            line.append("    选择性命中（方向，放弃把握不足的样本）："
                                        + "  ".join(f"{k}→{v}%" for k, v in aac["dir"].items()))
                            r70 = aac.get("dir_reach70")
                            line.append("    达到 70% 需要：" +
                                        (f"只保留最有把握的 {r70['coverage_pct']}% 样本"
                                         if r70 else "**任何覆盖率都到不了 70%**")
                                        + f"（全样本方向命中 {aac.get('dir_all')}%）")
        except Exception as e:
            line.append(f"    方向命中算不出：{e!r}")
        fold.pop("_test_p", None); fold.pop("_pA", None); fold.pop("_pABCD", None)
        res["folds"].append(fold)
        print("\n".join(line), flush=True)

    # ---- 汇总结论 ----
    print("\n=== 汇总（各折的 ABC 组） ===")
    f1s = [fd["ablations"]["ABC"]["macro_f1"] for fd in res["folds"]]
    gains = [fd["gain_ABC_vs_A"] for fd in res["folds"]]
    if f1s:
        print("Macro-F1 各折：" + "  ".join(f"{x:.3f}" for x in f1s)
              + f"　均值 {np.mean(f1s):.3f}")
        print("ABC−A 增量：" + "  ".join(f"{g['mean']:+.4f}[{g['lo']:+.4f},{g['hi']:+.4f}]"
                                        for g in gains))
    # 方向命中：逐折"预测涨跌 vs 实际涨跌"（三分类里 2=上涨、0=下跌，1=震荡不计入）
    hits = [fd["dir_hit"] for fd in res["folds"] if "dir_hit" in fd]
    bases = [fd["dir_base"] for fd in res["folds"] if "dir_base" in fd]
    if hits:
        print("方向命中（不含震荡）各折：" + "  ".join(f"{x:.1f}%" for x in hits)
              + (f"　永远猜多数方向 " + "  ".join(f"{x:.1f}%" for x in bases) if bases else ""))
    res["summary"] = dict(macro_f1_mean=float(np.mean(f1s)) if f1s else None,
                          dir_hit=hits, dir_base=bases, gains=gains)
    if save:
        os.makedirs(OUT, exist_ok=True)
        fp = os.path.join(OUT, f"validate_{period}_H{H}_{model}.json")
        with open(fp, "w", encoding="utf-8") as fh:
            json.dump(res, fh, ensure_ascii=False, indent=1, default=float)
        print(f"\n结果已写入 {fp}")
    print(f"总用时 {time.time()-t0:.0f}s")
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=13)
    # 多周期对照：一次跑多个预测档位，最后并排给 Macro-F1 / 方向命中 / ABC−A 增量。
    # 用户复核要求"评估收益、方向和**不同预测周期**"——单独跑 --H 只能看到一个档位。
    ap.add_argument("--horizons", default="",
                    help="逗号分隔的多个档位，例如 13,26,52（给了它就用不到 --H）")
    ap.add_argument("--stride", type=int, default=2)
    ap.add_argument("--folds", type=int, default=3)
    ap.add_argument("--model", default="lgbm")
    ap.add_argument("--tau-c", type=float, default=0.5)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--min-hist", type=int, default=80)
    a = ap.parse_args()
    if a.smoke:
        run(period="w", H=13, stride=6, folds=2, model="logit", min_train_dates=6, save=False)
    elif a.horizons.strip():
        Hs = [int(x) for x in a.horizons.split(",") if x.strip()]
        rows = []
        for H in Hs:
            print(f"\n{'='*16} H={H} {'='*16}", flush=True)
            r = run(period=a.period, H=H, stride=a.stride, folds=a.folds,
                    model=a.model, tau_c=a.tau_c, min_hist=a.min_hist)
            s = (r or {}).get("summary") or {}
            gains = s.get("gains") or []
            rows.append(dict(
                H=H, f1=s.get("macro_f1_mean"),
                dir=s.get("dir_hit") or [], base=s.get("dir_base") or [],
                gain_minus=([round(g["lo"], 4) for g in gains] if gains else []),
                gain_pos=([bool(g["lo"] > 0) for g in gains] if gains else [])))
        print(f"\n{'='*16} 多档位对照（{a.period}） {'='*16}")
        print(f"  {'H':>4}{'Macro-F1均值':>14}{'方向命中各折':>22}{'猜多数各折':>18}"
              f"{'ABC−A 增量全部为正':>20}")
        for r in rows:
            d = "/".join(f"{x:.1f}%" for x in r["dir"]) or "—"
            b = "/".join(f"{x:.1f}%" for x in r["base"]) or "—"
            allpos = ("是" if all(r["gain_pos"]) else "否") if r["gain_pos"] else "—"
            f1 = f"{r['f1']:.3f}" if r["f1"] is not None else "—"
            print(f"  {r['H']:>4}{f1:>14}{d:>22}{b:>18}{allpos:>20}")
        print("  注：方向命中 = 三分类里「上涨/下跌」的二分类正确率（震荡不计入）；"
              "统计量未处理重叠窗口，跨档位比较只看相对高低")
    else:
        run(period=a.period, H=a.H, stride=a.stride, folds=a.folds, model=a.model,
            tau_c=a.tau_c, min_hist=a.min_hist)
