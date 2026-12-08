# -*- coding: utf-8 -*-
"""按界面档位重建趋势引擎的三类缓存。

界面能选到的档位（`engine.HZ_STD`）：周 4/13/26/52、日 5/20/60/120、月 1/3/6/12。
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
"""
import os
import sys
import time
import argparse

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

for _f in (sys.stdout, sys.stderr):
    try:
        _f.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HORIZONS = {"d": [5, 20, 60, 120], "w": [4, 13, 26, 52], "m": [1, 3, 6, 12]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="", help="d / w / m，空=全部")
    ap.add_argument("--horizon", type=int, default=0, help="只做一个档位")
    ap.add_argument("--only", default="cache,sim,band", help="cache,sim,band 的子集")
    ap.add_argument("--skip", default="", help="要跳过的步骤，逗号分隔")
    a = ap.parse_args()
    want = {x.strip() for x in a.only.split(",") if x.strip()}
    want -= {x.strip() for x in a.skip.split(",") if x.strip()}

    from engine import Engine
    from trend.data import TrendData
    E = Engine("w")                         # 三个周期共用一个 Engine，省一半内存
    periods = [a.period] if a.period else ["w", "d", "m"]
    t_all = time.time()
    for period in periods:
        hs = [a.horizon] if a.horizon else HORIZONS.get(period, [])
        td = TrendData(period, engine=E)
        for H in hs:
            t0 = time.time()
            print(f"\n=== {period} H={H} ===", flush=True)
            if "cache" in want:
                from trend.path_predict import get_cache
                b = get_cache(td, H=H, verbose=True)
                print(f"  path_cache 就绪：{len(b.get('reg') or {})} 个节点，"
                      f"{time.time()-t0:.0f}s", flush=True)
            if "sim" in want:
                from trend.path_sim import build, sim_path
                build(period, H, verbose=True)
                print(f"  path_sim 就绪：{os.path.getsize(sim_path(period, H))/1e6:.1f} MB", flush=True)
            if "band" in want:
                from trend.path_band import calibrate_z
                z = calibrate_z(period, H, verbose=False)
                print(f"  band z 就绪：{z['fitted_rows']:,} 行，"
                      f"标定到 {z['fitted_to']}", flush=True)
            print(f"  本档位共 {time.time()-t0:.0f}s", flush=True)
    print(f"\n全部完成，合计 {time.time()-t_all:.0f}s", flush=True)


if __name__ == "__main__":
    main()
