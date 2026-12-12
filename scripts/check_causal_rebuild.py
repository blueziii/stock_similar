# -*- coding: utf-8 -*-
"""慢测试：**改掉未来行情 → 重建全部缓存 → 历史时点的预测必须一字不差**。

这是用户复核时点名的"更严格的因果测试"。单元测试（`tests/test_no_lookahead.py`）只能验证
数据通路（改 `d.Lg`、改缓存里的残差行），覆盖不到"从数据文件重建整条链路"这一段。
这里做的事：

  1. 把周线要用的数据文件复制到临时目录；
  2. 按 `T1 = i* + H + 30` 截断出第二份数据（= i* 之后那段"还没发生"）；
  3. 两份数据**各自重建**面板 + walk-forward 折模型 + 残差池（`path_sim.build`）；
  4. 在同一个历史时点 i* 上跑 `simulate()`，两次结果必须**逐点相同**。

为什么必须 `SIM_FOLD_ANCHOR=fixed`：默认的 `frac` 按样本长度等分，截断后折边界整体左移，
i* 会落到另一折、用另一套模型 —— 那不是泄漏，是"锚点跟着数据漂"。用固定期数锚点后，
折边界只由**绝对期数**决定，i* 所属的折与训练窗口在两次重建里完全一致，差异只可能来自泄漏。

同时验证了折锚点设计本身：如果这一步过不了，说明"历史预测不可复现"这个问题没解决。

用法：
    python scripts/check_causal_rebuild.py            # 默认周线 H=26
    python scripts/check_causal_rebuild.py --H 13 --code sz300979
"""
import argparse
import os
import shutil
import sys
import tempfile

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "web"))

for _f in (sys.stdout, sys.stderr):
    try:
        _f.reconfigure(encoding="utf-8", errors="replace")
    except Exception:
        pass

FILES_NPZ = ["cache_{p}.npz"]
FILES_NPY = ["ohlc_{p}.npy", "feat_{p}.npy", "market_{p}.npy"]
FILES_JSON = ["industry.json", "universe.json"]


def _prepare_dir(ddir, period, T1=None):
    """把某个周期的数据文件复制（或按 T1 截断）到 ddir。T1=None 表示原样复制。"""
    src = os.path.join(ROOT, "data")
    os.makedirs(ddir, exist_ok=True)
    for name in FILES_JSON:
        fp = os.path.join(src, name)
        if os.path.exists(fp):
            shutil.copy2(fp, os.path.join(ddir, name))
    for tmpl in FILES_NPZ:
        name = tmpl.format(p=period)
        src_fp = os.path.join(src, name)
        if not os.path.exists(src_fp):
            raise RuntimeError(f"缺少 {src_fp}，先跑 scripts/update_data.py --fast")
        z = dict(np.load(src_fp, allow_pickle=False))
        if T1 is None:
            np.savez(os.path.join(ddir, name), **z)
            continue
        Tfull = np.asarray(z["Lg"]).shape[0]
        zt = {}
        for k, v in z.items():
            arr = np.asarray(v)
            if arr.ndim >= 1 and arr.shape[0] == Tfull:
                zt[k] = arr[:T1]        # 时间维在第一维：Lg/dates/date_last/last_raw
            else:
                zt[k] = arr
        np.savez(os.path.join(ddir, name), **zt)
    for tmpl in FILES_NPY:
        name = tmpl.format(p=period)
        src_fp = os.path.join(src, name)
        if not os.path.exists(src_fp):
            continue
        a = np.load(src_fp)
        axis = 1 if a.ndim == 3 else 0     # ohlc/feat 是 (N,T,4)；market 是 (T,5)
        if T1 is None:
            np.save(os.path.join(ddir, name), a)
        else:
            np.save(os.path.join(ddir, name),
                    np.take(a, np.arange(min(T1, a.shape[axis])), axis=axis))
    # 事件库不复制：两份数据共用同一份只读公告（`trend/events.py` 用 EVENT_DIR 常量，
    # 与行情数据目录解耦），这样 ev_* 特征在两次重建里完全一致。


class _Bend:
    """把各模块的数据/缓存路径临时指向某个目录。"""

    def __init__(self, data_dir, out_dir):
        self.data_dir = data_dir
        self.out_dir = out_dir
        self.saved = {}

    def __enter__(self):
        import engine as eng_mod
        import prediction_v2.data as p2mod
        import trend.path_sim as ps
        import trend.path_predict as pp
        import trend.path_band as pb
        import trend.events as evmod
        os.makedirs(self.out_dir, exist_ok=True)
        for mod, attr in ((eng_mod, "DATA"), (p2mod, "DATA"), (evmod, "DATA")):
            if hasattr(mod, attr):
                self.saved[(mod.__name__, attr)] = getattr(mod, attr)
                setattr(mod, attr, self.data_dir)
        for mod, attr in ((ps, "OUT"), (pp, "CACHE_DIR"), (pb, "OUT")):
            self.saved[(mod.__name__, attr)] = getattr(mod, attr)
            setattr(mod, attr, self.out_dir)
        # 事件库按需重建（路径变了）
        if hasattr(evmod, "_BOOK"):
            self.saved[("evbook", "_BOOK")] = evmod._BOOK
            evmod._BOOK = None
        return self

    def __exit__(self, *a):
        import engine as eng_mod
        import prediction_v2.data as p2mod
        import trend.path_sim as ps
        import trend.path_predict as pp
        import trend.path_band as pb
        import trend.events as evmod
        for (mname, attr), v in self.saved.items():
            if mname == "evbook":
                evmod._BOOK = v
                continue
            mod = {"engine": eng_mod, "prediction_v2.data": p2mod, "trend.path_sim": ps,
                   "trend.path_predict": pp, "trend.path_band": pb, "trend.events": evmod}[mname]
            setattr(mod, attr, v)
        return False


def main(period="w", H=26, code=None, verbose=True):
    import trend.path_sim as ps
    from trend.data import TrendData
    from trend.path_sim import build, simulate
    from trend.progress import Progress, fmt_sec
    import engine as eng_mod          # 与 trend/data.py 用的是同一个模块对象（不是 web.engine）
    from engine import Engine

    src = os.path.join(ROOT, "data")
    z0 = np.load(os.path.join(src, f"cache_{period}.npz"), allow_pickle=False)
    T = int(z0["Lg"].shape[0])

    # 折锚点固定（否则截断会让边界整体移动，测的就不是泄漏了）。
    # 折长必须**由完整样本算一次、两次重建共用同一个数**，否则两次的边界还是不一样。
    os.environ["SIM_FOLD_ANCHOR"] = "fixed"
    stride = {"d": 10, "w": 3, "m": 1}.get(period, 3)
    n_uidx = max(1, T // stride)
    fold_len = max(8, n_uidx // 4)
    ps.FIXED_FOLD_LEN = dict(ps.FIXED_FOLD_LEN)
    ps.FIXED_FOLD_LEN[period] = fold_len
    # 折数也要钉住：`nb` 是由 `len(uidx)//fold_len - 1` 现算的，截断后 uidx 变短 →
    # nb 变少 → 最后一折的右端被数据末端裁掉（V3.10 为使缓存不随数据长度变化而刻意如此），
    # 于是两张折几何天然不同，比出来的差异并不是未来信息。这里把 nb 固定成完整样本的值。
    nb_pin = max(2, int(n_uidx // fold_len) - 1)
    os.environ["SIM_FOLD_NB"] = str(nb_pin)

    if verbose:
        print(f"[因果重建] {period} H={H}: T={T}，折锚点 = fixed，折长 = {fold_len} 期"
              f"（由完整样本算一次，两次重建共用）")

    tmp = tempfile.mkdtemp(prefix="causal_")
    # 五个阶段：准备两份数据 + 各重建一次缓存 + 比较。进度按阶段走（重建内部不打印）。
    pg = Progress(total=5, label="进度", enabled=verbose)
    try:
        outs = {}

        # ---- 第一步：重建 full，并从它的折几何里挑一个 i* ----
        # i* 必须落在**两份重建都存在的第一折**里（截断后折数变少，后面的折会消失）。
        full = os.path.join(tmp, "full")
        _prepare_dir(full, period)
        pg.tick(extra="（准备完整数据）")
        with _Bend(full, os.path.join(tmp, "out_full")):
            E = Engine(period)
            td = TrendData(period, engine=E)
            if verbose:
                print(f"  [full] T={td.T} 末根={td.d.dates[-1]} → 重建 path_sim …", flush=True)
            build(period, H, verbose=False)
            pg.tick(extra="（重建完整样本缓存）")
            b_full = ps._load_cache(td, H)
            blocks = (b_full or {}).get("blocks") or []
            if not blocks:
                print("  [full] 没有可用的样本外折 → 无法比较")
                return 2
            f0 = blocks[0]
            i_star = int((int(f0["start"]) + int(f0["end"])) // 2)
            # 截断点要保证"截断后第一折的几何不变"。第一折的右端 = 第三个切点，
            # 也就是第二折的右端；所以截到"第二折右端 + H + 10"就够，且必须 ≥ 它。
            # （原来固定用 f0.end + H + 10：数据一长、nb 一多，截断后连第二折都不存在，
            #   第一折的右端被末端裁掉 → 两张折几何不同 → 误报泄漏。）
            if len(blocks) >= 2:
                T1 = int(blocks[1]["end"]) + H + 10
            else:
                T1 = int(f0["end"]) + H + 10
            T1 = min(T1, T - 1)
            code_use = code or _pick(td)
            sim = simulate(td, code_use, as_of_index=i_star, H=H)
            if not sim:
                print(f"  [full] i*={i_star} 没有可用情景 → 无法比较")
                return 2
            outs["full"] = dict(p=[round(float(q["price"]), 6) for q in sim["medoid"]],
                                t=[round(float(q["price"]), 6) for q in sim["trend_path"]],
                                as_of=sim["as_of"], model=sim["model_used"],
                                bias=sim.get("bias_sum_pct"), pool=sim.get("pool_matured"),
                                version=sim.get("sim_version"))
            fold_txt = (f"第一折 didx[{f0['start']},{f0['end']}) → "
                        f"i*={i_star}（{sim['as_of']}），截断到 T1={T1}")
        if T1 >= T:
            print(f"  样本太短：T1={T1} >= T={T}，无法截断")
            return 2
        if verbose:
            print(f"  {fold_txt}")

        # ---- 第二步：截断数据、重建、在同一 i* 上比较 ----
        trunc = os.path.join(tmp, "trunc")
        _prepare_dir(trunc, period, T1)
        pg.tick(extra="（准备截断数据）")
        with _Bend(trunc, os.path.join(tmp, "out_trunc")):
            E = Engine(period)
            td = TrendData(period, engine=E)
            if verbose:
                print(f"  [trunc] T={td.T} 末根={td.d.dates[-1]} → 重建 path_sim …", flush=True)
            build(period, H, verbose=False)
            pg.tick(extra="（重建截断样本缓存）")
            sim = simulate(td, code_use, as_of_index=i_star, H=H)
            if not sim:
                print(f"  [trunc] i*={i_star} 没有可用情景（模型/残差池不足）→ 无法比较")
                return 2
            outs["trunc"] = dict(p=[round(float(q["price"]), 6) for q in sim["medoid"]],
                                 t=[round(float(q["price"]), 6) for q in sim["trend_path"]],
                                 as_of=sim["as_of"], model=sim["model_used"],
                                 bias=sim.get("bias_sum_pct"), pool=sim.get("pool_matured"),
                                 version=sim.get("sim_version"))
        a, b = outs["full"], outs["trunc"]
        same_p = a["p"] == b["p"]
        same_t = a["t"] == b["t"]
        pg.tick(extra="（比对完成）")
        print(f"\n  full : as_of={a['as_of']} 模型={a['model']} 池={a['pool']} 偏差={a['bias']}%")
        print(f"  trunc: as_of={b['as_of']} 模型={b['model']} 池={b['pool']} 偏差={b['bias']}%")
        print(f"\n  紫线逐点相同: {same_p}    骨架逐点相同: {same_t}")
        if not same_p:
            print(f"    full 前 6 点 {a['p'][:6]}")
            print(f"    trunc前 6 点 {b['p'][:6]}")
            print("\n结论：**FAIL** —— 截掉 i* 之后的行情会改变 i* 的预测，链路里还有未来信息")
            return 1
        print(f"\n结论：**PASS** —— 截断 {T - T1} 根未来 K 线并重建全部缓存后，"
              f"{a['as_of']} 的紫线（{len(a['p'])} 点）与骨架完全一致")
        return 0
    finally:
        if os.environ.get("KEEP_TMP"):
            print(f"临时目录保留在 {tmp}")
        else:
            shutil.rmtree(tmp, ignore_errors=True)


def _pick(td):
    d = td.d
    for c in ("sz300979", "sh600519", "sz000001"):
        if c in d.idx:
            return c
    return str(d.codes[0])


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", default="w")
    ap.add_argument("--H", type=int, default=26)
    ap.add_argument("--code", default=None)
    a = ap.parse_args()
    sys.exit(main(a.period, a.H, a.code))
