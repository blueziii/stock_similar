# -*- coding: utf-8 -*-
"""统一的长任务进度输出（给桌面端 `dsh-plugin-job-progress` 插件读）。

为什么长这样：插件**只读任务自己的输出**，认这几种写法里的**最后一次**匹配
（见 `dsh-plugin-job-progress/DEVELOPMENT.md`）：

    进度 3/10          45%          3 of 10          第 3 步 / 共 10 步

并拒绝 `total ≤ 0` / `total > 1000` / `done > total` / 后面紧跟 `/` 的（挡 `2024/12/11`）。
所以本模块的约定是：

  1. 一行里**只有一对**数字，形式固定为 `进度 done/total`；
  2. `done` 单调递增（跨档位、跨折都用同一个全局计数，否则进度条会往回跳）；
  3. 步骤/档位编号用圈号 ①②③④ 或纯文字，**绝不写成 `1/4`**——那会被当成真实进度。

用法：

    from trend.progress import Progress, fmt_sec

    pg = Progress(total=len(tasks), label="进度")
    for t in tasks:
        do_one(t)
        pg.tick()                 # 完成一个 → 打印一行
    pg.finish()                   # 打印 100% 与总用时

逐样本的循环（几千次）用 `tick(quiet_step=N)` 控制打印频率，别把日志刷爆：

    pg = Progress(total=n_samples, every=n_samples // 20)
"""
import sys
import time


def fmt_sec(s):
    """秒数 → 可读时长（120 → 2m00s）。"""
    s = int(round(max(0.0, float(s))))
    if s < 60:
        return "%ds" % s
    if s < 3600:
        return "%dm%02ds" % (s // 60, s % 60)
    return "%dh%02dm" % (s // 3600, (s % 3600) // 60)


def bar(done, total, width=20):
    """纯方块进度条（**不带数字**，免得和 `进度 n/m` 抢解析）。"""
    total = max(1, int(total))
    f = int(round(width * min(1.0, done / total)))
    return "[%s%s]" % ("█" * f, "░" * (width - f))


def progress_line(done, total, t0, label="进度", extra=""):
    """一行进度：`进度 done/total [条] 已用 … 约剩 …`。"""
    done = int(done)
    total = max(1, int(total))
    el = time.time() - t0
    eta = (el / done * (total - done)) if done > 0 else float("nan")
    return "  %s %d/%d %s 已用 %s 约剩 %s%s" % (
        label, done, total, bar(done, total), fmt_sec(el),
        fmt_sec(eta) if done > 0 else "—", (" " + extra) if extra else "")


class Progress:
    """全局单调计数器。`tick()` 会打印，`peek()` 只累加不打印。

    total: 全部工作量（跨档位/跨折的总数，别用单折的数——否则进度条会来回跳）
    every: 每累加多少打印一次（None = 每次 tick 都打印）
    """

    def __init__(self, total, every=None, label="进度", stream=None, enabled=True):
        self.total = max(1, int(total))
        self.done = 0
        self.every = int(every) if every else None
        self.label = label
        self.stream = stream or sys.stdout
        self.enabled = enabled
        self.t0 = time.time()

    def peek(self, n=1):
        """只累加，不打印。"""
        self.done = min(self.total, self.done + int(n))
        return self.done

    def tick(self, n=1, extra=""):
        self.peek(n)
        if self.enabled and (not self.every or self.done % self.every == 0
                             or self.done >= self.total):
            self.show(extra=extra)
        return self.done

    def show(self, extra=""):
        if not self.enabled:
            return
        print(progress_line(self.done, self.total, self.t0, self.label, extra),
              file=self.stream, flush=True)

    def finish(self, text="完成"):
        if not self.enabled:
            return
        self.done = self.total
        print("  %s %d/%d %s %s，总用时 %s" % (
            self.label, self.total, self.total, bar(1, 1), text,
            fmt_sec(time.time() - self.t0)), file=self.stream, flush=True)
