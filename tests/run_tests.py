# -*- coding: utf-8 -*-
"""无第三方依赖的测试运行器（本机没有 pytest）。

发现 tests/test_*.py，调用里面所有 `test_*` 函数：
    PASS / SKIP / FAIL（带 traceback），最后给汇总，失败时退出码 1。

也可以直接用 pytest 跑（函数名就是标准 pytest 用例）。

用法：
    python tests/run_tests.py            # 全部
    python tests/run_tests.py lookahead  # 只跑文件名含该子串的
"""
import os
import sys
import time
import importlib.util
import traceback

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))
sys.path.insert(0, HERE)

for _f in (sys.stdout, sys.stderr):
    try:
        _f.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass


def load_module(fp, name):
    spec = importlib.util.spec_from_file_location(name, fp)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def main(pat=""):
    from _util import Skip
    from trend.progress import Progress, fmt_sec
    files = sorted(f for f in os.listdir(HERE)
                   if f.startswith("test_") and f.endswith(".py") and pat in f)
    if not files:
        print("没有匹配的测试文件")
        return 1
    # 先把所有用例列出来（进度要知道总数），再一个个跑。
    tasks = []
    for fn in files:
        mod = load_module(os.path.join(HERE, fn), fn[:-3])
        for nm in sorted(x for x in dir(mod) if x.startswith("test_")):
            f = getattr(mod, nm)
            if callable(f):
                tasks.append((fn, nm, f))
    n_pass = n_fail = n_skip = 0
    t_all = time.time()
    fails = []
    pg = Progress(total=len(tasks), label="进度")
    cur = None
    for fn, nm, f in tasks:
        if fn != cur:
            cur = fn
            print(f"\n── {fn} " + "─" * max(0, 50 - len(fn)))
        t0 = time.time()
        try:
            msg = f() or ""
            n_pass += 1
            print(f"  PASS {nm}  ({time.time()-t0:.1f}s)  {msg}")
        except Skip as e:
            n_skip += 1
            print(f"  SKIP {nm}  {e}")
        except Exception as e:
            n_fail += 1
            fails.append((fn, nm, traceback.format_exc()))
            print(f"  FAIL {nm}  {type(e).__name__}: {e}")
        pg.tick()
    print("\n" + "=" * 60)
    print(f"通过 {n_pass} / 跳过 {n_skip} / 失败 {n_fail}，合计 {fmt_sec(time.time()-t_all)}")
    pg.finish("用例跑完")
    for fn, nm, tb in fails:
        print(f"\n### {fn}::{nm}\n{tb}")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else ""))
