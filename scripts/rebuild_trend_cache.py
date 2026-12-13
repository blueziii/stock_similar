# -*- coding: utf-8 -*-
"""按界面档位重建趋势引擎的三类缓存。

界面能选到的档位（`engine.HZ_STD`）：周 4/13/26/52、日 5/20/60/120、月 1/3/6/12/24。
每个档位要重建三个东西，它们现在都带签名，数据/参数/版本一变就得重建：

    path_cache_{period}_{H}.pkl   逐期分位模型 + 三分类 + 标定（path_predict.get_cache）
    path_sim_{period}_{H}.pkl     walk-forward 残差池 + 折模型 + 最终骨架（path_sim.build）
    path_band_{period}_{H}.json   波动带 z_k 标定（path_band.calibrate_z）

为什么要做成脚本而不是懒加载：`path_sim.build` 要几秒到几分钟，`calibrate_z` 要几秒，
放在 HTTP 请求里会把页面卡住。数据更新之后跑一遍这个脚本，页面就永远是秒开。

用法：
    python scripts/rebuild_trend_cache.py                 # 全部三个周期 × 全部档位
    python scripts/rebuild_trend_cache.py --period w      # 只做周线
    python scripts/rebuild_trend_cache.py --period w --horizon 26 --only sim
    python scripts/rebuild_trend_cache.py --skip band     # 不动波动带
    python scripts/rebuild_trend_cache.py --jobs 3        # 按档位并行（建议 2~3）

已有效的缓存会自动跳过（三处都有签名校验），所以重复跑只有秒级。
"""
import os
import sys
import time
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

# 正式重建一律使用**固定折锚点**：折边界只由绝对期数决定，新数据进来不会把
# 历史时点挪到别的折里（否则同一个 as_of 的模型/残差池/紫线都会变，
# `scripts/check_causal_rebuild.py` 就是用来守这条不变式的）。
# 显式设置而不是依赖默认值：默认值以后可能再变，而"正式产物用哪种锚点"必须是写死的决定。
os.environ["SIM_FOLD_ANCHOR"] = "fixed"

for _f in (sys.stdout, sys.stderr):
    try:
        _f.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HORIZONS = {"d": [5, 20, 60, 120], "w": [4, 13, 26, 52], "m": [1, 3, 6, 12, 24]}
# 建库顺序：先建最常被打开的（页面默认周线 26、日线 60），冷门档位排后面。
# 后台重建时用户先看到的是这些，剩下的慢慢补齐。
PRIORITY = [("w", 26), ("w", 52), ("w", 13), ("d", 60), ("d", 20),
            ("m", 12), ("w", 4), ("d", 5), ("d", 120), ("m", 3), ("m", 24),
            ("m", 6), ("m", 1)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="", help="d / w / m，空=全部")
    ap.add_argument("--horizon", type=int, default=0, help="只做一个档位")
    ap.add_argument("--only", default="cache,sim,band", help="cache,sim,band 的子集")
    ap.add_argument("--skip", default="", help="要跳过的步骤，逗号分隔")
    ap.add_argument("--jobs", type=int, default=1,
                    help="并行进程数。**实测不划算**（月线三档 28.7s → 33.7s）："
                         "每进程都要重新 import + 建数据视图 + 读面板，还要抢显存。默认 1")
    a = ap.parse_args()
    want = {x.strip() for x in a.only.split(",") if x.strip()}
    want -= {x.strip() for x in a.skip.split(",") if x.strip()}

    periods = [a.period] if a.period else ["w", "d", "m"]
    if a.horizon:
        tasks = [(p, a.horizon) for p in periods]
    else:                                    # 按 PRIORITY 排序，先建常用的
        sel = set(periods)
        tasks = [(p, H) for p, H in PRIORITY if p in sel]
        # 补上 PRIORITY 里没列到的档位（防止以后加档位忘了同步）
        for p in periods:
            for H in HORIZONS.get(p, []):
                if (p, H) not in tasks:
                    tasks.append((p, H))

    t_all = time.time()
    if a.jobs > 1 and len(tasks) > 1:
        import subprocess
        import concurrent.futures as cf

        def run_one(period, H):
            cmd = [sys.executable, os.path.abspath(__file__),
                   "--period", period, "--horizon", str(H),
                   "--only", ",".join(sorted(want))]
            t0 = time.time()
            p = subprocess.run(cmd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
            tail = [ln.strip() for ln in (p.stdout or "").splitlines()
                    if ("就绪" in ln or "跳过" in ln or "失败" in ln)]
            return period, H, time.time() - t0, p.returncode, tail

        print(f"并行 {a.jobs} 进程 × {len(tasks)} 个档位", flush=True)
        from trend.progress import Progress
        pg = Progress(total=len(tasks), label="进度")
        with cf.ThreadPoolExecutor(max_workers=a.jobs) as ex:
            for period, H, dt, rc, tail in ex.map(lambda t: run_one(*t), tasks):
                print(f"  {period} H={H:<4} {dt:6.0f}s rc={rc} " + " | ".join(tail), flush=True)
                pg.tick(extra=f"（{period} H={H}）")
        pg.finish("全部档位跑完")
        print(f"\n全部完成，合计 {time.time()-t_all:.0f}s", flush=True)
        return

    from engine import Engine
    from trend.data import TrendData
    from trend.progress import Progress, fmt_sec
    pg = Progress(total=len(tasks), label="进度")
    E = Engine("w")                         # 三个周期共用一个 Engine，省一半内存
    for period, H in tasks:
        td = TrendData(period, engine=E)
        t0 = time.time()
        print(f"\n=== {period} H={H} ===", flush=True)
        if "cache" in want:
            from trend.path_predict import get_cache
            b = get_cache(td, H=H, verbose=True)
            print(f"  path_cache 就绪：{len(b.get('reg') or {})} 个节点，"
                  f"{time.time()-t0:.0f}s", flush=True)
        if "sim" in want:
            from trend.path_sim import build, sim_path, _load_cache, cache_ok
            b0 = _load_cache(td, H)
            ok0, why0 = cache_ok(b0, td, H)
            if ok0:
                print(f"  path_sim 已有效（{os.path.getsize(sim_path(period, H))/1e6:.1f} MB），跳过",
                      flush=True)
            else:
                print(f"  重建 path_sim：{why0 or '无缓存'}", flush=True)
                build(period, H, verbose=True)
                print(f"  path_sim 就绪：{os.path.getsize(sim_path(period, H))/1e6:.1f} MB",
                      flush=True)
        if "band" in want:
            from trend.path_band import calibrate_z, try_z
            z = try_z(period, H, td=td)
            if z is not None:
                print(f"  band z 已有效（{z.get('calibrated_at')}），跳过", flush=True)
            else:
                z = calibrate_z(period, H, verbose=False)
                print(f"  band z 就绪：{z['fitted_rows']:,} 行，标定到 {z['fitted_to']}",
                      flush=True)
        print(f"  本档位共 {time.time()-t0:.0f}s", flush=True)
        pg.tick(extra=f"（{period} H={H}）")
    prune_stale(tasks, want)
    pg.finish("全部档位跑完")
    print(f"\n全部完成，合计 {time.time()-t_all:.0f}s", flush=True)


def prune_stale(tasks, want, keep_recent=2):
    """删掉**签名已过期**的面板缓存。

    面板一份 100~170MB，签名里带 `data_sig`（行情变了就变）与特征版本，
    每次重建都会生成新文件名，旧文件永远没人删——实测 `data/trend/` 里躺着
    39 份 panel（4.3GB），而真正在用的每个周期只有一份。
    这里按"当前签名"反算该留哪些，其余删除；`keep_recent` 额外保留最近生成的几份，
    以防刚跑完某一档位、另一档位还没重建时把还在用的文件删掉。
    """
    if "cache" not in want and "sim" not in want:
        return
    try:
        from trend.path_predict import _panel_sig, data_sig, load_or_build_panel
        from trend.path_sim import PANEL_H, PANEL_MIN_HIST
        from trend.data import TrendData
        from web.engine import Engine
    except Exception as e:
        print(f"  清理跳过（import 失败：{e}）", flush=True)
        return
    CACHE_DIR = os.path.join(ROOT, "data", "trend")
    if not os.path.isdir(CACHE_DIR):
        return
    keep = set()
    E = Engine("w")
    for period in sorted({p for p, _ in tasks}):
        td = TrendData(period, engine=E)
        ds = data_sig(td)
        stride = {"d": 10, "w": 3, "m": 1}.get(period, 3)
        mh = PANEL_MIN_HIST.get(period, 40)
        for H in sorted({h for p, h in tasks if p == period}):
            sig = _panel_sig(period, PANEL_H.get(period, H), stride, mh, ds, False)
            keep.add(f"panel_{period}_{PANEL_H.get(period, H)}_{stride}_{sig}.npz")
    files = [f for f in os.listdir(CACHE_DIR) if f.startswith("panel_") and f.endswith(".npz")]
    stale = [f for f in files if f not in keep]
    # 同周期同档位保留最近生成的 keep_recent 份（避免误删正在用的）
    by_key = {}
    for f in stale:
        parts = f.split("_")
        by_key.setdefault(tuple(parts[:3]), []).append(f)
    victims = []
    for k, fs in by_key.items():
        fs.sort(key=lambda x: os.path.getmtime(os.path.join(CACHE_DIR, x)), reverse=True)
        victims += fs[keep_recent:]
    freed = 0
    for f in victims:
        p = os.path.join(CACHE_DIR, f)
        try:
            freed += os.path.getsize(p)
            os.remove(p)
        except OSError:
            pass
    if victims:
        print(f"\n清理过期面板 {len(victims)} 份，释放 {freed/1e9:.2f} GB"
              f"（当前签名需要 {len(keep)} 份）", flush=True)


if __name__ == "__main__":
    main()
