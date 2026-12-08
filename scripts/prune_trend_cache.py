# -*- coding: utf-8 -*-
"""清理 data/trend 里的孤儿缓存（默认只报告，加 --apply 才删）。

两类垃圾：
  1. **同一 (周期, H, stride) 的旧面板**：面板指纹里含行情签名与特征清单，
     数据一更新就换一个新文件名，老文件没人再读，日/周面板每个 80~160MB。
  2. **界面档位之外的模型缓存**：`path_cache/path_sim` 里 H 不在
     `{"d":[5,20,60,120],"w":[4,13,26,52],"m":[1,3,6,12]}` 的，只可能是实验残留。

用法：
    python scripts/prune_trend_cache.py              # 只看
    python scripts/prune_trend_cache.py --apply      # 真删
    python scripts/prune_trend_cache.py --apply --keep-off-ui   # 连实验档位一起删
"""
import os
import re
import sys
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

TD = os.path.join(ROOT, "data", "trend")
UI = {"d": [5, 20, 60, 120], "w": [4, 13, 26, 52], "m": [1, 3, 6, 12]}
PANEL_RE = re.compile(r"^panel_([dwm])_(\d+)_(\d+)_([0-9a-f]+)\.npz$")
CACHE_RE = re.compile(r"^path_(?:cache|sim)_([dwm])_H?(\d+)\.pkl$")


def human(n):
    return f"{n/1024/1024:.1f} MB"


def live_panels():
    """当前代码真正会读到的面板文件名集合（不能靠"留最新"猜——同一 (周期,H,stride)
    可能同时有两份在用：path_cache 要标签成熟的面板，path_sim/path_band 不要）。"""
    from trend.path_predict import _panel_sig, data_sig, PANEL_H
    from trend.data import TrendData
    live = set()
    for period, hs in UI.items():
        t = TrendData(period)
        stride = {"d": 10, "w": 3, "m": 1}.get(period, 3)
        dsig = data_sig(t)
        # path_cache：每个界面档位一份（require_label=True）
        for H in hs:
            mh = min(80, max(40, H))
            sig = _panel_sig(period, H, stride, mh, dsig, True)
            live.add(f"panel_{period}_{H}_{stride}_{sig}.npz")
        # path_sim / path_band：每周期共用 panel_H，但 min_hist 随 H 变（40 / H 较大时 = H）
        for H in hs + [PANEL_H.get(period, hs[-1])]:
            mh = min(80, max(40, H))
            sig = _panel_sig(period, PANEL_H.get(period, H), stride, mh, dsig, False)
            live.add(f"panel_{period}_{PANEL_H.get(period, H)}_{stride}_{sig}.npz")
    return live


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--apply", action="store_true", help="真的删除（默认只报告）")
    ap.add_argument("--keep-off-ui", action="store_true", help="保留界面档位之外的实验缓存")
    a = ap.parse_args()
    if not os.path.isdir(TD):
        print("没有 data/trend")
        return 1

    # ---- 1) 当前代码用不到的面板 ----
    live = live_panels()
    stale = []
    for fn in os.listdir(TD):
        if not PANEL_RE.match(fn):
            continue
        if fn not in live:
            stale.append(os.path.join(TD, fn))
    print("=== 用不到的面板（按当前代码的指纹重算，不是猜的）===")
    print(f"  在用的 {len([f for f in os.listdir(TD) if PANEL_RE.match(f) and f in live])} 份，"
          f"可以清 {len(stale)} 份")
    tot = 0
    for f in sorted(stale):
        sz = os.path.getsize(f)
        tot += sz
        print(f"  {os.path.basename(f):44s} {human(sz)}")
    print(f"  合计可回收 {human(tot)}\n")

    # ---- 2) 界面档位之外的模型缓存 ----
    offui = []
    for fn in os.listdir(TD):
        m = CACHE_RE.match(fn)
        if not m:
            continue
        period, H = m.group(1), int(m.group(2))
        if H not in UI.get(period, []):
            offui.append(os.path.join(TD, fn))
    print("=== 界面档位之外的模型缓存 ===")
    tot2 = 0
    for f in sorted(offui):
        sz = os.path.getsize(f)
        tot2 += sz
        print(f"  {os.path.basename(f):44s} {human(sz)}")
    print(f"  合计 {human(tot2)}"
          f"{'（--keep-off-ui 生效，不删）' if a.keep_off_ui else ''}\n")

    targets = list(stale) + ([] if a.keep_off_ui else offui)
    if not a.apply:
        print(f"以上共 {len(targets)} 个文件 / {human(tot + (0 if a.keep_off_ui else tot2))}，"
              f"加 --apply 才会真删。")
        return 0
    n = 0
    for f in targets:
        try:
            os.remove(f)
            n += 1
        except OSError as e:
            print(f"  删除失败 {os.path.basename(f)}：{e}")
    print(f"已删除 {n} 个文件")
    return 0


if __name__ == "__main__":
    sys.exit(main())
