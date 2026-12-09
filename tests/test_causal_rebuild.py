# -*- coding: utf-8 -*-
"""慢测试入口：**改未来行情 → 重建全部缓存 → 历史预测必须一字不差**。

真正的逻辑在 `scripts/check_causal_rebuild.py`（要复制数据、重建两份缓存，约 3~5 分钟），
所以这里只做一件轻量的包装：默认跳过，`TREND_SLOW_TEST=1` 时才真的跑。

为什么必须单独有这个测试：`test_no_lookahead.py` 里那些断言只能验证**数据通路**
（改 `d.Lg`、改内存里的残差行、改缓存里的 eps），覆盖不到"从行情文件重建面板/模型/残差池"
这一段。而 2026-12 这次抓到的三个真问题都只在这一段里显形：

  1. 残差池的随机子抽样（`rng.choice`）—— 池子多大取决于未来数据多长；
  2. fixed 锚点下"最后一折"的右端用了 `d.T` 且把"唯一时点数"和"K 线下标"混用；
  3. 模拟随机种子掺进了缓存签名 —— 数据一更新，同一历史时点的 500 条抽样整批换掉。

用法：
    TREND_SLOW_TEST=1 python tests/run_tests.py        # 只跑慢测试也可以写 -k causal
    python scripts/check_causal_rebuild.py             # 直接跑脚本看详细数字
"""
import os
import subprocess
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _util import require, Skip  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_rebuild_is_causal_under_future_change():
    """截断未来行情并重建全部缓存后，同一历史时点的紫线与骨架必须逐点相同。"""
    if os.environ.get("TREND_SLOW_TEST", "") not in ("1", "true", "True", "on"):
        raise Skip("慢测试（约 3~5 分钟）：设 TREND_SLOW_TEST=1 才跑")

    script = os.path.join(ROOT, "scripts", "check_causal_rebuild.py")
    require(os.path.exists(script), f"缺少 {script}")
    env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
    p = subprocess.run([sys.executable, script, "--period", "w", "--H", "26"],
                       capture_output=True, text=True, encoding="utf-8",
                       errors="replace", env=env, cwd=ROOT, timeout=1800)
    tail = "\n".join((p.stdout or "").strip().splitlines()[-12:])
    require(p.returncode == 0,
            "因果重建检查未通过（返回码 %d）：\n%s\n%s" % (p.returncode, tail, (p.stderr or "")[-800:]))
    require("PASS" in (p.stdout or ""), f"脚本没有报 PASS：\n{tail}")
    return tail.splitlines()[-1].strip()
