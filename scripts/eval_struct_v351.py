# -*- coding: utf-8 -*-
"""V3.51 收口：**四类短期走势结构**的条件预测，同一套预注册判据。

与 `eval_rebound.py`（回调后反弹）共用判据，只是把"事件 + 标签"换成另外四类：

| 代号 | 事件（只用 as_of 及之前） | 主标签（要成熟） | 单位 |
|---|---|---|---|
| `cont` | 近 5 期涨幅 ≥ 该折训练段 80% 分位（短期强势上涨） | 未来 H 期的**继续拓展高度** `max_{k≤H} L[t+k] − L[t]` | pp |
| `brk`  | 创 K 期新高且突破幅度 ≥ 0.5σ（`L[t] ≥ max(L[t−K..t−1])`） | 同上（突破后还能走多高） | pp |
| `rng`  | 效率比 ER ≤ 训练段 20% 分位（最近 K 期最"磨"的震荡） | **上沿突破幅度** `max_{k≤H} L[t+k] − max(L[t−K..t])`（可负） | pp |
| `dur`  | 当前已连续同向 ≥ 2 根（趋势正在走） | 未来**同向延续根数**（0..H） | 期 |

基线（每个 study 都在同一批样本上跑）：
  `Z`  零（不延续 / 不突破 / 立刻停）
  `C0` 训练段中位（主基线）
  `C1` 按**该 study 自己的强度变量**三分位分档中位（ret5 / 突破幅度 / ER / 当前 run）
  `C2` 波动标定 `k·σ√H`（只对 pp 单位的标签有意义，`dur` 跳过）
模型：`M1` 只用 6 维结构特征、`M2` 面板 42 维 + 结构。

判据（与 V3.51 主协议一致，三条同时满足才算有增量）：
  1. 每一折都比 `C0` 好；2. 配对差按日期块 bootstrap 的 95% CI 上界 < 0；3. Holm 后 p<0.05。

用法：
    python scripts/eval_struct_v351.py --all
    python scripts/eval_struct_v351.py --period w --H 26 --studies cont,brk
"""
import os
import sys
import json
import time
import argparse

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
for _p in (ROOT, HERE, os.path.join(ROOT, "web")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import warnings  # noqa: E402
warnings.filterwarnings("ignore")

from trend.data import TrendData  # noqa: E402
from trend.path_predict import load_or_build_panel, PANEL_H  # noqa: E402
from trend.trajectory_forecast import ewma_sigma  # noqa: E402
from trend.progress import Progress, fmt_sec  # noqa: E402
from prediction_v2.experiments.model_benchmark import _folds  # noqa: E402
from eval_regime_path import block_bootstrap, holm  # noqa: E402
from eval_rebound import _lgbm, _pred  # noqa: E402

CFG = [("w", 13, 3), ("w", 26, 3), ("d", 20, 10)]
STUDY_DESC = {
    "cont": "短期上涨之后的延续",
    "brk": "突破之后的真实延续性",
    "rng": "震荡区间的上沿变化",
    "dur": "趋势持续时间（同向还能走多久）",
}
VARIANTS = ["Z", "C0", "C1", "C2", "M1", "M2"]
VDESC = {"Z": "零", "C0": "训练段中位（主基线）", "C1": "按强度分档中位",
         "C2": "波动标定 k·σ√H", "M1": "LightGBM 结构特征", "M2": "LightGBM 面板42+结构"}


# ---------------------------------------------------------------- 公共表

def build_table(td, H):
    """面板行 + 结构量 + 成熟标签原料（全部因果）。"""
    d = td.d
    T = int(d.T)
    stride = {"d": 10, "w": 3, "m": 1}.get(td.period, 3)
    P = load_or_build_panel(td, PANEL_H.get(td.period, H), stride, 40, require_label=False)
    X = np.asarray(P["X"], dtype=np.float32)
    didx = np.asarray(P["didx"])
    jidx = np.asarray(P["jidx"])
    n = didx.size
    K = int(H)

    def lg(off):
        """t + off 的对数价（越界给 nan）。"""
        idx = didx + off
        ok = (idx >= 0) & (idx <= T - 1)
        v = np.asarray(d.Lg[np.clip(idx, 0, T - 1), jidx], dtype=np.float64)
        return np.where(ok, v, np.nan)

    L0 = lg(0)
    fut = np.full((n, H), np.nan)
    for k in range(1, H + 1):
        fut[:, k - 1] = lg(k)
    mat = np.isfinite(fut).all(axis=1)

    # 历史段的最高/最低/累计涨跌/效率比（只用 as_of 及之前）
    hi_prev = np.full(n, -np.inf)
    hi_incl = np.full(n, -np.inf)
    lo_incl = np.full(n, np.inf)
    absum = np.zeros(n)
    for off in range(K + 1):
        v = lg(-off)
        ok = np.isfinite(v)
        if off >= 1:
            hi_prev = np.where(ok & (v > hi_prev), v, hi_prev)
        hi_incl = np.where(ok & (v > hi_incl), v, hi_incl)
        lo_incl = np.where(ok & (v < lo_incl), v, lo_incl)
        if off >= 1:
            p = lg(-off + 1)
            absum = absum + np.where(np.isfinite(v) & np.isfinite(p), np.abs(p - v), 0.0)
    L_K = lg(-K)
    net = L0 - L_K
    eff = np.abs(net) / np.where(absum > 1e-9, absum, np.nan)       # 效率比：越接近 0 越"磨"
    ret5 = L0 - lg(-5)

    # 结构特征 6 维（与 eval_rebound 同口径 + 补 ER / 区间宽度）
    rv5 = np.full(n, np.nan)
    rv20 = np.full(n, np.nan)
    r5 = np.column_stack([lg(-k + 1) - lg(-k) for k in range(1, 6)])
    rv5 = np.nanstd(r5, axis=1)
    r20 = np.column_stack([lg(-k + 1) - lg(-k) for k in range(1, 21)])
    rv20 = np.nanstd(r20, axis=1)
    ma20 = np.nanmean(np.column_stack([lg(-k) for k in range(20)]), axis=1)
    rng_w = hi_incl - lo_incl                                    # 当前 K 期振幅
    S = np.column_stack([L0 - hi_prev, rv5, rv5 / np.where(rv20 > 1e-9, rv20, np.nan),
                         L0 - ma20, eff, rng_w]).astype(np.float32)

    dates = np.asarray([str(x) for x in d.dates], dtype=object)[didx]
    return dict(X=X, S=S, didx=didx, jidx=jidx, dates=dates, L0=L0, fut=fut, mat=mat,
                ret5=ret5, hi_prev=hi_prev, hi_incl=hi_incl, lo_incl=lo_incl,
                eff=eff, rng_w=rng_w, T=T)


def study_data(tb, study, H):
    """返回 dict(strength=事件强度（dur 用当前 run）, label=标签, unit=单位)。"""
    L0, fut = tb["L0"], tb["fut"]
    if study == "cont":
        return dict(strength=tb["ret5"], label=np.max(fut, axis=1) - L0, unit="pp")
    if study == "brk":
        return dict(strength=L0 - tb["hi_prev"], label=np.max(fut, axis=1) - L0, unit="pp")
    if study == "rng":
        # strength = -ER（越"磨"越大，方便统一用"高分位=事件"）
        return dict(strength=-tb["eff"],
                    label=np.max(fut, axis=1) - tb["hi_incl"], unit="pp")
    if study == "dur":
        diff = fut - L0[:, None]
        s0 = np.sign(diff[:, 0])
        run = np.zeros(fut.shape[0])
        for i in range(fut.shape[0]):
            s = s0[i]
            if s == 0 or not np.isfinite(s):
                continue
            k = 0
            while k < H and np.isfinite(diff[i, k]) and np.sign(diff[i, k]) == s:
                k += 1
            run[i] = k
        return dict(strength=tb["run_now"], label=run, unit="期")
    raise ValueError(study)



def run_config(period="w", H=26, studies=tuple(STUDY_DESC), folds_used=(0, 1, 2),
               seed=0, verbose=True, pg=None):
    td = TrendData(period)
    d = td.d
    T = int(d.T)
    tb = build_table(td, H)
    sig = ewma_sigma(d, period)
    # 当前 run（历史方向，因果）：连续同向根数，最多 10 根
    dd = np.asarray(d.dates)
    r_now = np.zeros(tb["didx"].size)
    for off in range(0, 10):
        a = np.asarray(d.Lg[np.clip(tb["didx"] - off, 0, T - 1), tb["jidx"]], dtype=np.float64)
        b = np.asarray(d.Lg[np.clip(tb["didx"] - off - 1, 0, T - 1), tb["jidx"]], dtype=np.float64)
        s = np.where(np.isfinite(a) & np.isfinite(b), np.sign(a - b), 0.0)
        if off == 0:
            s_now = s
            r_now = (s != 0).astype(np.float64)
        else:
            r_now += ((s == s_now) & (s != 0)).astype(np.float64)
    tb["run_now"] = r_now

    fl = _folds(td, H, folds=3, stride={"d": 10, "w": 3, "m": 1}.get(period, 3),
                min_hist=max(80, 2 * H))
    if not fl:
        print("  折切不出来", flush=True)
        return None
    out = dict(period=period, H=H, studies={})
    if verbose:
        print("\n=== %s H=%d：面板行 %d，标签成熟 %d ==="
              % (period, H, tb["X"].shape[0], int(tb["mat"].sum())), flush=True)

    for study in studies:
        sd = study_data(tb, study, H)
        strength = sd["strength"]
        label = sd["label"]
        unit = sd["unit"]
        rows = []
        for fo in folds_used:
            fo = int(fo)
            if fo >= len(fl):
                continue
            fd = fl[fo]
            cutoff = int(fd["start"]) - 1
            te_lo, te_hi = int(fd["start"]), int(min(fd["end"], T - H - 1))
            tr_m = tb["mat"] & (tb["didx"] + H <= cutoff) & np.isfinite(label) & np.isfinite(strength)
            if tr_m.sum() < 5000:
                continue
            # ---- 事件阈值：只用该折训练段 ----
            if study == "cont":
                thr = float(np.nanquantile(strength[tr_m], 0.80))
                ev_tr, ev_te = tr_m & (strength >= thr), None
            elif study == "brk":
                thr = float(0.5 * np.nanmedian(sig[tb["didx"][tr_m], tb["jidx"][tr_m]]))
                ev_tr, ev_te = tr_m & (strength >= thr), None
            elif study == "rng":
                thr = float(np.nanquantile(strength[tr_m], 0.80))     # strength = -ER，高分位=最磨
                ev_tr, ev_te = tr_m & (strength >= thr), None
            else:                                                     # dur
                thr = 2.0
                ev_tr, ev_te = tr_m & (strength >= thr), None
            te_m = tb["mat"] & (tb["didx"] >= te_lo) & (tb["didx"] < te_hi) & np.isfinite(label)
            if study == "cont":
                ev_te = te_m & (strength >= thr)
            elif study == "brk":
                ev_te = te_m & (strength >= thr)
            elif study == "rng":
                ev_te = te_m & (strength >= thr)
            else:
                ev_te = te_m & (strength >= thr)
            if ev_tr.sum() < 500 or ev_te.sum() < 100:
                if verbose:
                    print("  %s 折%d 事件不足（训练 %d / 测试 %d），跳过"
                          % (study, fo, int(ev_tr.sum()), int(ev_te.sum())), flush=True)
                continue

            y_tr, y_te = label[ev_tr], label[ev_te]
            st_tr, st_te = strength[ev_tr], strength[ev_te]
            s_tr = sig[tb["didx"][ev_tr], tb["jidx"][ev_tr]]
            s_te = sig[tb["didx"][ev_te], tb["jidx"][ev_te]]
            sq = np.sqrt(H)

            preds = {"Z": np.zeros_like(y_te),
                     "C0": np.full(y_te.size, float(np.median(y_tr)))}
            e1, e2 = np.quantile(st_tr, [1 / 3, 2 / 3])
            c1 = np.full(y_te.size, float(np.median(y_tr)))
            for msk_tr, msk_te in ((st_tr <= e1, st_te <= e1),
                                   ((st_tr > e1) & (st_tr <= e2), (st_te > e1) & (st_te <= e2)),
                                   (st_tr > e2, st_te > e2)):
                if msk_tr.sum() >= 30:
                    c1[msk_te] = float(np.median(y_tr[msk_tr]))
            preds["C1"] = c1
            if unit == "pp":
                ok = np.isfinite(s_tr) & (s_tr > 0)
                k = (float(np.median(y_tr[ok] / (s_tr[ok] * sq))) if ok.sum() >= 100
                     else float(np.median(y_tr)))
                s2 = np.where(np.isfinite(s_te) & (s_te > 0), s_te,
                              float(np.nanmedian(s_tr[ok])) if ok.any() else 1.0)
                preds["C2"] = k * s2 * sq
            ytr = np.log1p(np.maximum(y_tr, -0.99)) if unit == "pp" else y_tr
            m1 = _lgbm(tb["S"][ev_tr], ytr, seed=seed)
            p1 = _pred(m1, tb["S"][ev_te])
            preds["M1"] = np.expm1(p1) if unit == "pp" else p1
            m2 = _lgbm(np.column_stack([tb["X"][ev_tr], tb["S"][ev_tr]]), ytr, seed=seed)
            p2 = _pred(m2, np.column_stack([tb["X"][ev_te], tb["S"][ev_te]]))
            preds["M2"] = np.expm1(p2) if unit == "pp" else p2

            scale = 100.0 if unit == "pp" else 1.0
            dates_te = tb["dates"][ev_te]
            du = np.unique(dates_te)
            block = int(np.ceil(H / max(1, {"d": 10, "w": 3}.get(period, 3)))) + 1
            agg = {v: float(np.mean(np.abs(preds[v] - y_te) * scale))
                   for v in VARIANTS if v in preds}
            e0 = np.abs(preds["C0"] - y_te) * scale
            stats, pl, pb = {}, [], []
            for v in ("C1", "C2", "M1", "M2"):
                if v not in preds:
                    continue
                diff = np.abs(preds[v] - y_te) * scale - e0
                bb = block_bootstrap(list(dates_te), diff, du, block, n_boot=800, seed=seed)
                stats[v] = bb
                if bb:
                    pl.append(min(bb["p"], 1.0))
                    pb.append(v)
            hh = holm(pl, pb) if pl else {}
            rows.append(dict(idx=fo, n_train=int(ev_tr.sum()), n_test=int(ev_te.sum()),
                             thr=round(float(thr), 5), unit=unit, mae=agg,
                             paired=stats, holm=hh,
                             label_median=float(np.median(y_te))))
            if verbose:
                print("\n  ── %s H=%d 折%d：训练 %d / 测试 %d 个事件样本"
                      % (study, H, fo, int(ev_tr.sum()), int(ev_te.sum())), flush=True)
                print("     %-20s %9s %10s" % ("方法", "MAE", "相对C0"), flush=True)
                for v in VARIANTS:
                    if v not in agg:
                        continue
                    print("     %-20s %9.2f %10s" % ("%s %s" % (v, VDESC[v]), agg[v],
                          ("%+0.2f" % (agg[v] - agg["C0"])) if v != "C0" else "——"), flush=True)
                for v in ("C1", "C2", "M1", "M2"):
                    b, h2 = stats.get(v), hh.get(v, {})
                    if not b:
                        continue
                    print("       %-3s %+6.2f  CI [%+6.2f, %+6.2f]  p=%.3f  Holm=%.3f %s"
                          % (v, b["mean"], b["lo"], b["hi"], h2.get("p_raw", np.nan),
                             h2.get("p_holm", np.nan), "✔" if h2.get("sig") else ""), flush=True)
        out["studies"][study] = dict(desc=STUDY_DESC[study], unit=rows[0]["unit"] if rows else "pp",
                                     folds=rows)
        if pg is not None:
            pg.tick(extra="（%s H=%d %s）" % (period, H, study))
    return out


def summarize(allres):
    """按预注册判据给出每个 (档位, study, 变体) 的结论。"""
    print("\n" + "=" * 96)
    print("  收口表：「每折都优于 C0」的折数（分母＝有效折数）；只有全胜且显著才算通过")
    print("=" * 96)
    print("  %-6s %-6s %-5s %-4s " % ("周期", "档位", "study", "折数")
          + " ".join("%-10s" % v for v in ("C1", "C2", "M1", "M2")))
    for res in allres:
        for study, sd in res["studies"].items():
            folds = sd["folds"]
            if not folds:
                continue
            cells = []
            for v in ("C1", "C2", "M1", "M2"):
                got = [f for f in folds if v in f["mae"]]
                if not got:
                    cells.append("%-10s" % "—")
                    continue
                win = sum(1 for f in got if f["mae"][v] < f["mae"]["C0"])
                sig = sum(1 for f in got if f["holm"].get(v, {}).get("sig"))
                mark = "✔通过" if (win == len(got) and sig >= 1) else ""
                cells.append("%-10s" % ("%d/%d%s" % (win, len(got), "!" if sig else "")))
            print("  %-6s H=%-4d %-5s %-4d " % (res["period"], res["H"], study, len(folds))
                  + " ".join(cells))
    print("\n  注：格式 胜折数/有效折数（! = 至少一折 Holm 后显著）。只有「全胜且显著」才算通过。")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--folds", default="0,1,2")
    ap.add_argument("--studies", default=",".join(STUDY_DESC))
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    cfg = CFG if a.all else [(a.period, a.H, 3)]
    studies = tuple(x.strip() for x in a.studies.split(",") if x.strip())
    folds = tuple(int(x) for x in a.folds.split(","))
    pg = Progress(total=len(cfg) * len(studies), label="进度")
    t0 = time.time()
    out = []
    MARK = "①②③④⑤"
    for i, (p, h, st) in enumerate(cfg, 1):
        print("\n########## 档位 %s %s H=%d ##########" % (MARK[min(i, 5) - 1], p, h), flush=True)
        r = run_config(p, h, studies=studies, folds_used=folds, pg=pg)
        if r:
            out.append(r)
    fp = a.out or os.path.join(ROOT, "data", "trend", "struct_v351.json")
    os.makedirs(os.path.dirname(fp), exist_ok=True)
    json.dump(out, open(fp, "w", encoding="utf-8"), ensure_ascii=False, indent=1, default=float)
    pg.finish("全部档位跑完")
    summarize(out)
    print("结果写入 %s（用时 %s）" % (fp, fmt_sec(time.time() - t0)), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
