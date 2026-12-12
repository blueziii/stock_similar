# -*- coding: utf-8 -*-
"""一键更新数据：抓最新行情 → 重建三套缓存 → 重建特征/大盘状态/成交量。

用法：
    python scripts/update_data.py            # 全量（含抓取，慢，几十分钟）
    python scripts/update_data.py --fast     # 跳过抓取，只用现有 sina_all.pkl 重建（几秒到几分钟）
    python scripts/update_data.py --only fetch,cache   # 只跑指定步骤（fetch/cache/feat/market/volume/events）
    python scripts/update_data.py --with-events        # 连事件/公告一起抓（访问巨潮/东财，慢）
"""
import os
import sys
import time
import subprocess
import collections

# Windows 控制台默认 GBK，子进程输出的中文/替换字符会让 print 崩掉，统一成 utf-8
for _f in (sys.stdout, sys.stderr):
    try:
        _f.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

HERE = os.path.dirname(os.path.abspath(__file__))
PY = sys.executable
# 让子进程也用 utf-8 输出，避免父进程解码时产生替换字符
ENV = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")

STEPS = [
    ("fetch", "抓取全量行情（新浪）", "fetch_sina_all.py", True),
    # 新浪的日 K 收盘后经常滞后（2026-12-11 收盘后仍停在 12-10），补一步用腾讯/东财
    # 把最新一根补齐。这步很快（约 2 分钟）且是 --fast 也要跑的，否则"更新数据"
    # 跑完页面还是昨天的日期。
    ("patch", "补齐最新日线（腾讯/东财兜底）", "patch_latest_from_em.py", False),
    ("cache", "重建 日/周/月 缓存", "build_cache_v2.py", False),
    ("feat", "重建特征通道（量比/振幅/KDJ/MACD）", "build_feat.py", False),
    ("market", "重建大盘状态矩阵", "build_market_state.py", False),
    ("volume", "重建成交量矩阵", "build_volume.py", False),
    # 事件/公告只有加了 --with-events 才抓（要访问巨潮/东财，慢）
    ("events", "抓取业绩预告与增减持（近 90 天）", "fetch_events_recent.py", True),
]


def main():
    args = sys.argv[1:]
    fast = "--fast" in args
    with_events = "--with-events" in args
    if not with_events:
        STEPS[:] = [x for x in STEPS if x[0] != "events"]
    only = None
    for idx, a in enumerate(args):
        if a.startswith("--only="):
            only = {x.strip() for x in a.split("=", 1)[1].split(",") if x.strip()}
        elif a == "--only" and idx + 1 < len(args):
            # 文档里写的 `--only fetch,cache`（空格写法）原来完全不生效 →
            # only=None → 跑全量（含 20 分钟抓取）。两种写法都支持。
            only = {x.strip() for x in args[idx + 1].split(",") if x.strip()}

    steps = [s for s in STEPS if (only is None or s[0] in only) and not (fast and s[3])]
    if not steps:
        print("没有要执行的步骤")
        return 1

    total_t0 = time.time()
    for i, (key, name, script, _slow) in enumerate(steps, 1):
        path = os.path.join(HERE, script)
        if not os.path.exists(path):
            print(f"进度 {i}/{len(steps)} 跳过（找不到 {script}）", flush=True)
            continue
        print(f"进度 {i}/{len(steps)} 开始：{name} …", flush=True)
        t0 = time.time()
        # 子脚本的输出**逐行转发**（原来 capture_output 只在结束时打印最后 3 行，
        # 抓行情那步要几十分钟，上层拿不到任何进度）。fetch_sina_all 每 200 只打印一次，
        # 不会刷屏；全部转发出来的另一个好处是上层能做进度条。
        tail = collections.deque(maxlen=6)
        try:
            p = subprocess.Popen([PY, path], cwd=HERE, stdout=subprocess.PIPE,
                                 stderr=subprocess.STDOUT, env=ENV, text=True,
                                 encoding="utf-8", errors="replace", bufsize=1)
        except Exception as e:
            print(f"    启动失败：{e!r}", flush=True)
            return 1
        for ln in p.stdout:
            ln = (ln or "").replace("\ufffd", "?").rstrip()
            if not ln:
                continue
            tail.append(ln)
            print("    " + ln, flush=True)
        rc = p.wait()
        if rc != 0:
            print(f"    失败（exit {rc}）：", flush=True)
            for ln in list(tail)[-5:]:
                print("    " + ln, flush=True)
            return 1
        print(f"    完成，{time.time()-t0:.1f}s", flush=True)

    print(f"全部完成，合计 {time.time()-total_t0:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())

