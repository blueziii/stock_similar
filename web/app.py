# -*- coding: utf-8 -*-
"""动态相似形态网站后端 v2（日/周/月，模板可在 K 线图上自选）。"""
import os, sys, gc, re, math, time, json, subprocess, threading
from functools import lru_cache
from flask import Flask, jsonify, request, make_response, send_from_directory
from flask.json.provider import DefaultJSONProvider
from engine import Engine, UNIT, PRESETS, DEFAULT_W, TMPL_LEN, MAIN_H

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
app = Flask(__name__, static_folder=os.path.join(HERE, "static"), static_url_path="")


def _json_safe(o):
    """把 NaN / ±Infinity 换成 null。

    Python 的 json 默认会写出裸的 NaN / Infinity，这不是合法 JSON，
    浏览器 JSON.parse 直接抛 "Unexpected token 'N'"。风险估计在样本不足时会返回
    nan（见 prediction_v2/baseline.py），一路发到前端就报这个错。
    """
    if isinstance(o, float):
        return o if math.isfinite(o) else None
    if isinstance(o, dict):
        return {k: _json_safe(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_json_safe(v) for v in o]
    if isinstance(o, (str, int, bool)) or o is None:
        return o
    item = getattr(o, "item", None)            # numpy 标量
    if callable(item):
        try:
            return _json_safe(item())
        except Exception:
            pass
    tolist = getattr(o, "tolist", None)          # numpy 数组
    if callable(tolist):
        try:
            return _json_safe(tolist())
        except Exception:
            pass
    return o


class _SafeJSON(DefaultJSONProvider):
    def dumps(self, obj, **kwargs):
        kwargs.setdefault("allow_nan", False)    # 有漏网的 NaN 就报错，别再默默产出坏 JSON
        return super().dumps(_json_safe(obj), **kwargs)


app.json = _SafeJSON(app)
E = Engine("w")
print("engine ready:", [(p, s.T, s.N) for p, s in E.sets.items()], flush=True)

# ---- prediction_v2（独立预测/验证引擎，见 docs/experiments.md「V2.1」~「V2.3」）----
sys.path.insert(0, os.path.join(HERE, ".."))
_P2 = {}


_TD = {}


def _td(period):
    """Trend Engine 的数据视图（复用同一个 Engine，行业数据也复用）。"""
    if period not in _TD:
        from trend.data import TrendData
        _TD[period] = TrendData(period, engine=E)
    return _TD[period]


def _p2(period):
    """按周期惰性构建 prediction_v2 的数据视图（行业指数等），复用同一个 Engine。"""
    if period not in _P2:
        from prediction_v2.data import P2Data
        _P2[period] = P2Data(period, engine=E)
    return _P2[period]


def _warm_periods(delay=3.0):
    """后台预热另外两个周期：切到日线/月线时不用现等 DataSet 加载。

    日线的 ohlc(144MB)+feat(72MB)+三套累积矩阵，首次加载要 2~3 秒，
    期间任何请求都得等——预热把这段挪到启动后的空闲时间。纯只读加载，不影响正确性。
    """
    time.sleep(delay)
    for p in ("d", "m"):
        try:
            _td(p)
            _p2(p)
        except Exception:
            pass

# ---- 数据更新 ----
UPD = {"running": False, "step": "", "log": [], "ok": None,
       "started": None, "finished": None,
       # 进度条相关
       "percent": None, "step_idx": 0, "step_n": 0, "step_name": "", "detail": "",
       "eta_sec": None,
       # 单只核对期间不挡其他接口（还没动 cache_*.npz），进到重建才挡
       "blocking": False, "changed": None}
_UPD_LOCK = threading.Lock()

# 各步骤的典型耗时（秒），只用来把"第几步"换算成进度百分比，不参与任何计算
_STEP_COST = [("抓取全量行情", 1500), ("缓存", 130), ("特征", 70),
              ("大盘", 15), ("成交量", 35), ("业绩预告", 120), ("增减持", 120)]


def _step_cost(name):
    for k, v in _STEP_COST:
        if k in name:
            return v
    return 60


# 趋势缓存（path_cache/path_sim/band z）在行情一更新就全部过期，现算一次要 30~60 秒
# （日线更久）。放后台重建，用户就不用等"进入这个档位要现算一次"。
_TREND_REBUILDING = {"on": False}
_REBUILD_LOCK = os.path.join(HERE, "..", "data", "trend", ".rebuild.lock")


def _take_rebuild_lock():
    """跨**进程**去重：`_TREND_REBUILDING` 只是本进程的变量。

    Flask 起来时如果用了 reloader/多 worker、或者用户手动跑了一次
    `scripts/rebuild_trend_cache.py`，就可能有两条重建在同时写同一批缓存
    （现在写入是原子的，但会互相覆盖、白跑二十分钟）。锁文件带 pid 与时间，
    超过 2 小时视为残留。
    """
    try:
        os.makedirs(os.path.dirname(_REBUILD_LOCK), exist_ok=True)
        if os.path.exists(_REBUILD_LOCK):
            try:
                age = time.time() - os.path.getmtime(_REBUILD_LOCK)
            except OSError:
                age = 0
            if age < 7200:
                return False
            os.remove(_REBUILD_LOCK)
        fd = os.open(_REBUILD_LOCK, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        os.write(fd, f"{os.getpid()} {time.time():.0f}".encode())
        os.close(fd)
        return True
    except FileExistsError:
        return False
    except Exception:
        return True          # 拿不到锁文件也要能重建，宁可重复也不卡死


def _release_rebuild_lock():
    try:
        os.remove(_REBUILD_LOCK)
    except Exception:
        pass


def _rebuild_trend_async(reason=""):
    if _TREND_REBUILDING["on"]:
        return
    if not _take_rebuild_lock():
        UPD["log"].append("已有另一个进程在重建趋势缓存，这次不重复启动")
        return
    _TREND_REBUILDING["on"] = True
    try:
        script = os.path.join(HERE, "..", "scripts", "rebuild_trend_cache.py")
        if not os.path.exists(script):
            return
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        UPD["log"].append("趋势缓存已过期，后台重建中（不影响看图，重建完自动生效）")
        p = subprocess.Popen([sys.executable, script], stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, env=env, text=True,
                             encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            line = (line or "").rstrip()
            if not line:
                continue
            UPD["log"].append("趋势缓存｜" + line)
            UPD["log"] = UPD["log"][-300:]
        p.wait()
        UPD["log"].append("趋势缓存重建完成")
    except Exception as e:
        UPD["log"].append("趋势缓存重建失败：%r" % (e,))
    finally:
        _TREND_REBUILDING["on"] = False
        _release_rebuild_lock()


_STEP_NAME = {"fetch": "抓取全量行情", "cache": "重建 日/周/月 缓存", "feat": "重建特征通道",
              "market": "重建大盘状态矩阵", "volume": "重建成交量矩阵", "events": "抓取业绩预告与增减持"}


def _run_update(fast, only="", code=""):
    """跑数据更新。三种模式：
      code 给定 → 先只抓这一只股票，再 --fast 重建缓存；
      only 给定 → 只跑指定步骤（fetch/cache/feat/market/volume/events）；
      都没有   → 全量（fast=False）或只重建（fast=True）。
    """
    update_script = os.path.join(HERE, "..", "scripts", "update_data.py")
    fetch_one = os.path.join(HERE, "..", "scripts", "fetch_one.py")
    ok = False
    # Windows 下 ohlc_*.npy 是以 mmap 方式打开的，被占用时无法覆盖。
    # 必须显式关掉 mmap 句柄（光 gc 不够），并清掉所有缓存引用。
    for _s in list(E.sets.values()):
        _o = getattr(_s, "ohlc", None)
        try:
            if _o is not None and getattr(_o, "_mmap", None) is not None:
                _o._mmap.close()
        except Exception:
            pass
    E.sets.clear()
    E.cur = None
    _P2.clear()
    _TD.clear()
    _calc.cache_clear()
    gc.collect()

    # 计划（决定进度百分比的分母），与 scripts/update_data.py 的 STEPS 对应
    if code:
        frames = [[sys.executable, fetch_one, code, "--check"],
                  [sys.executable, update_script, "--fast"]]
        plan = ["抓取 %s 行情" % code, "重建 日/周/月 缓存", "重建特征通道",
                "重建大盘状态矩阵", "重建成交量矩阵"]
        bases = [0, 1]          # 每个子命令里 [i/N] 的序号要加上这个偏移
    else:
        cmd0 = [sys.executable, update_script] + (["--fast"] if fast else [])
        if only:
            cmd0.append("--only=" + only)
            plan = [_STEP_NAME.get(k, k) for k in only.split(",") if k.strip()]
            # 事件/公告步骤只有加 --with-events 才会被 update_data 执行
            # （它要访问巨潮/东财，很慢，默认跳过）。以前这里从不传，于是
            # `only=events` 会被 update_data 判成"没有要执行的步骤"、退出码 1、页面报"更新失败"，
            # 而 app.py 的步骤名里却一直写着"抓取业绩预告与增减持"——一条永远走不到的死路径。
            if any(k.strip() == "events" for k in only.split(",")):
                cmd0.append("--with-events")
        elif fast:
            plan = ["重建 日/周/月 缓存", "重建特征通道", "重建大盘状态矩阵", "重建成交量矩阵"]
        else:
            plan = ["抓取全量行情", "重建 日/周/月 缓存", "重建特征通道",
                    "重建大盘状态矩阵", "重建成交量矩阵"]
        frames, bases = [cmd0], [0]

    costs = [_step_cost(n) for n in plan]
    total_cost = float(sum(costs)) or 1.0
    st = dict(cur=-1, intra=0.0, real=False, t0=time.time())
    t_start = time.time()

    def _publish():
        cur, intra = st["cur"], st["intra"]
        done = sum(costs[:cur]) if cur > 0 else 0.0
        if cur >= 0:
            done += costs[cur] * max(0.0, min(1.0, intra))
        pct = 100.0 if UPD.get("finished") else max(0.0, min(99.0, done / total_cost * 100))
        el = time.time() - t_start
        UPD["percent"] = round(pct, 1)
        UPD["elapsed"] = round(el, 1)
        UPD["eta_sec"] = (round(el / pct * (100 - pct), 1) if pct >= 3 and pct < 100 else None)

    def _enter(idx):
        idx = max(0, min(len(plan) - 1, int(idx)))
        st.update(cur=idx, intra=0.0, real=False, t0=time.time())
        UPD["step_idx"] = idx + 1
        UPD["step_n"] = len(plan)
        UPD["step_name"] = plan[idx]
        UPD["step"] = plan[idx]
        UPD["detail"] = ""
        _publish()

    # 没有细粒度进度的步骤（重建缓存/特征/…）由心跳按时间推进；
    # 有真实进度的（fetch 的 n/5581）只按真实值走，不伪造。
    _stop = threading.Event()

    def _tick():
        while not _stop.wait(1.0):
            if not UPD["running"]:
                break
            if st["cur"] >= 0 and not st["real"]:
                st["intra"] = min(0.92, (time.time() - st["t0"]) / max(1.0, costs[st["cur"]]))
                _publish()

    threading.Thread(target=_tick, daemon=True).start()

    new_bars = None

    def run_cmd(cmd_i, base=0):
        nonlocal new_bars
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        p = subprocess.Popen(cmd_i, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            line = (line or "").rstrip()
            if not line:
                continue
            UPD["log"].append(line)
            UPD["log"] = UPD["log"][-300:]
            s = line.strip()
            m = re.match(r"^\[(\d+)/(\d+)\]\s+(.*?)…?$", s)
            if m:
                _enter(base + int(m.group(1)) - 1)
                continue
            if s.startswith("完成，") or s.startswith("失败") or "全部完成" in s:
                if s.startswith("完成，") and st["cur"] >= 0:
                    st["intra"] = 1.0
                    _publish()
                continue
            m2 = re.search(r"(\d+)\s*/\s*(\d+)\s+ok=", s)      # fetch 的真实进度
            if m2:
                a, b = int(m2.group(1)), int(m2.group(2))
                if b > 0:
                    st.update(intra=min(1.0, a / b), real=True)
                    UPD["detail"] = s[:80]
                    _publish()
                continue
            m4 = re.search(r"__new__=(\d)", s)
            if m4:
                new_bars = bool(int(m4.group(1)))
                UPD["changed"] = new_bars
                continue
            # 曾经这里有一条 `re.search(r"(\d+(?:\.\d+)?)%", s)` 的兜底，把任何百分数
            # 都当成"本步进度"。而 build_feat 每周期都会打印
            # `有效比例 vol=86% amp=90% …`，于是第一行就把进度顶到 86%、还置 real=True
            # 把按时间推进的心跳关掉 → 进度条卡死。这些步骤本来就没有真实百分比进度，
            # 一律交给心跳（_STEP_COST + _tick）按时间推进，不再从日志里猜。
            UPD["detail"] = s[:80]
            _publish()
        return p.wait()

    UPD["blocking"] = not code          # 全量/重建模式一开始就挡；单只核对先不挡
    try:
        for fi, cmd_i in enumerate(frames):
            if fi > 0:
                UPD["blocking"] = True      # 进到"重建缓存"才真的动数据文件
            _enter(bases[fi])
            rc = run_cmd(cmd_i, base=bases[fi])
            if rc != 0:
                UPD["log"].append("子进程退出码 %d" % rc)
                ok = False
                break
            st["intra"] = 1.0
            _publish()
            if code and fi == 0:
                UPD["changed"] = bool(new_bars)
                if not new_bars:
                    # 没有新 K 线：整个更新到此为止，不重建缓存
                    ok = True
                    UPD["step_name"] = "%s 已是最新" % code
                    UPD["step"] = UPD["step_name"]
                    break
        else:
            ok = True
    except Exception as e:
        UPD["log"].append("失败：%r" % (e,))
    finally:
        _stop.set()
    if not ok:
        UPD["step"] = "更新失败"
    UPD["running"] = False
    UPD["ok"] = ok
    UPD["finished"] = time.time()
    UPD["percent"] = 100.0 if ok else UPD.get("percent")
    if UPD.get("changed") is None:
        UPD["changed"] = True
    UPD["blocking"] = False
    if ok:
        # 强制重载，让新数据生效
        E.sets.clear()
        # 行情变了 → 趋势缓存全部过期。后台重训，别让用户第一次点开等 30~60 秒。
        if os.environ.get("TREND_REBUILD_AFTER_UPDATE", "1") != "0":
            threading.Thread(target=_rebuild_trend_async, daemon=True).start()


@app.before_request
def _guard_updating():
    """更新数据期间挡住业务接口（数据文件正被重写）。"""
    if UPD["running"] and UPD.get("blocking") and request.path.startswith("/api/") \
            and not request.path.startswith("/api/update"):
        return jsonify({"error": "正在更新数据，请稍后再试"}), 503


@app.post("/api/update")
def update_start():
    fast = request.args.get("fast", "1") == "1"
    only = request.args.get("only", "").strip()
    code = request.args.get("code", "").strip()
    with _UPD_LOCK:
        if UPD["running"]:
            return jsonify({"error": "正在更新中，请稍等"}), 409
        UPD.update(running=True, step="启动…", log=[], ok=None,
                   started=time.time(), finished=None,
                   percent=0.0, step_idx=0, step_n=0, step_name="", detail="",
                   eta_sec=None, elapsed=0.0, blocking=False, changed=None)
    threading.Thread(target=_run_update, args=(fast, only, code), daemon=True).start()
    return jsonify({"ok": True, "fast": fast, "only": only, "code": code})


@app.get("/api/trend/track")
def trend_track():
    """预测误差追踪：已成熟的历史预测 vs 实际走势。

    `horizon`：只结算页面正在看的那个档位。同一 as_of 在 4 个档位各记一条，
    不同 horizon 的难度差极大，混在一起按条数加权会让命中率主要由"点了哪些档位"决定。
    """
    period = request.args.get("period")
    recent = int(request.args.get("recent", 30))
    hv = request.args.get("horizon", "").strip()
    horizon = int(hv) if hv else None
    try:
        from trend.pred_track import evaluate, evaluate_roll
        td = None
        try:
            td = _td(period or "w")        # 复用同一份数据视图，别再 new 一个全量 DataSet
        except Exception:
            td = None
        out = evaluate(period, recent, td=td, horizon=horizon)
        try:
            out["roll"] = evaluate_roll(recent, td=td)
        except Exception as e:
            out["roll"] = {"n": 0, "note": repr(e)}
        return jsonify(out)
    except Exception as e:
        return jsonify({"error": repr(e)})


@app.get("/api/trend/replay")
def trend_replay():
    """历史预测回放：把过去某一天模型会画的紫线与后来真实走势对比。"""
    period = request.args.get("period", "w")
    code = request.args.get("code")
    back = int(request.args.get("back", 13))
    H = int(request.args.get("horizon", 26))
    if not code:
        return jsonify({"error": "缺少 code"})
    try:
        from trend.replay import replay
        return jsonify(replay(_td(period), code, back, H))
    except Exception as e:
        return jsonify({"error": repr(e)})


@app.get("/api/update/status")
def update_status():
    d = E.get("w")
    return jsonify({"running": UPD["running"], "step": UPD["step"], "ok": UPD["ok"],
                    "log": UPD["log"][-8:],
                    "started": UPD["started"], "finished": UPD["finished"],
                    # 进度条
                    "percent": UPD.get("percent"), "stepIdx": UPD.get("step_idx"),
                    "stepN": UPD.get("step_n"), "stepName": UPD.get("step_name"),
                    "detail": UPD.get("detail"), "etaSec": UPD.get("eta_sec"),
                    "elapsed": UPD.get("elapsed"),
                    "blocking": bool(UPD.get("blocking")), "changed": UPD.get("changed"),
                    "lastDate": d.dates[-1], "stocks": d.N})

@app.route("/")
def index():
    """页面骨架。顺手做两件事，专治"改了前端但浏览器还在用旧文件"：

    1. 给 app.js / app.css 的 URL 加 `?v=<文件 mtime>`——文件一改 URL 就变，
       浏览器必然重新下载，不依赖任何缓存头；
    2. 在报头渲染构建时间，出问题时一眼能看出当前跑的是哪一版。
    """
    fp = os.path.join(HERE, "static", "index.html")
    try:
        with open(fp, encoding="utf-8") as fh:
            html = fh.read()
    except OSError:
        return "index.html 缺失", 500
    static_dir = os.path.join(HERE, "static")

    def _vt(name):
        try:
            return int(os.path.getmtime(os.path.join(static_dir, name)))
        except OSError:
            return 0

    v_js, v_css = _vt("app.js"), _vt("app.css")
    stamp = time.strftime("%m-%d %H:%M", time.localtime(max(v_js, v_css)))
    html = html.replace('href="/app.css"', 'href="/app.css?v=%d"' % v_css)
    html = html.replace('src="/app.js"', 'src="/app.js?v=%d"' % v_js)
    html = html.replace("__BUILD__", "构建 %s" % stamp)
    r = make_response(html)
    r.headers["Content-Type"] = "text/html; charset=utf-8"
    r.headers["Cache-Control"] = "no-store, max-age=0, must-revalidate"
    return r


@app.after_request
def _no_cache_api(resp):
    # 前端改动频繁：页面、JS、CSS 一律禁止缓存。
    # 只给 "/" 和 /api/* 加 no-store 不够——/app.js 走的是 Flask 默认的
    # "Cache-Control: no-cache + ETag"，浏览器可能直接复用 bfcache 或启发式缓存，
    # 于是前端改了样式、用户刷新后看到的还是旧代码（"是不是没重启服务端"就是这么来的）。
    p = request.path
    if p.startswith("/api/") or p == "/" or p.endswith((".js", ".css", ".html")):
        resp.headers["Cache-Control"] = "no-store, max-age=0, must-revalidate"
        resp.headers["Pragma"] = "no-cache"
        resp.headers.pop("ETag", None)          # 去掉 ETag，避免 304 拿回旧版本
    return resp


@app.route("/api/stocks")
def stocks():
    d = E.get(request.args.get("period", "w"))
    return jsonify({"last": d.dates[-1],
                    "stocks": [{"code": c, "name": n}
                               for c, n in zip(d.codes, d.names)]})


@app.get("/api/overview")
def overview():
    period = request.args.get("period", "w")
    code = request.args.get("code", "").strip()
    d = E.get(period)
    if code not in d.idx:
        return jsonify({"error": "该周期下没有这只股票"}), 400
    j = d.idx[code]
    ok = [i for i in range(d.T) if np_ok(d.Lg[i, j])]
    if not ok:
        return jsonify({"error": "该股无数据"}), 400
    i0, i1 = ok[0], ok[-1] + 1
    return jsonify({
        "unit": UNIT[period],
        "code": code, "name": d.names[j], "offset": i0,
        "dates": d.dates[i0:i1], "ohlc": d.bars(j, i0, i1),
        "T": i1 - i0,
        # 默认自动选取的模板长度（实测最优）与主结论档位
        "tmplLen": int(TMPL_LEN.get(period, 52)),
        "mainW": int(MAIN_H.get(period, 13)),
    })


def np_ok(v):
    return v == v and v not in (float("inf"), float("-inf"))


@lru_cache(maxsize=512)
def _calc(period, code, i0, i1, thr, wmode):
    # as_of=i1：候选片段的后续收益必须完整发生在 i1 之前（V2.0 修的时间边界）。
    # 预测最新一根时 i1 就是最后一期，与旧口径完全等价；只有拖历史区间时才不同。
    return E.analog(period, code, i0, i1, thr, w=PRESETS.get(wmode, DEFAULT_W), as_of=i1)


@app.get("/api/analog")
def analog():
    """形态比对。只回页面真正用到的字段。

    engine.analog 内部还会算出 stats（各档位统计）、forecast/fan/percentiles（区间与扇形）、
    matches/cands（命中的片段）、cases（相似案例），这些是 V2.0~V2.5 那批实验的产物：
    页面早就不用它们了（相似案例改由 /api/v2/report 提供，区间与扇形未通过验收已撤下），
    留着会把响应撑到 54 KB、其中九成是死重量。所以这里做一次投影，只回：
    单元 / 档位 / 样本数 + target 里的 K 线与真实后续。
    """
    period = request.args.get("period", "w")
    code = request.args.get("code", "").strip()
    wmode = request.args.get("wmode", "balance")
    try:
        i0 = int(request.args.get("i0", -1))
        i1 = int(request.args.get("i1", -1))
        thr = float(request.args.get("thr", 0.85))
    except ValueError:
        return jsonify({"error": "参数不合法"}), 400
    thr = max(0.5, min(thr, 0.99))
    t0 = time.time()
    try:
        r = _calc(period, code, i0, i1, thr, wmode)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": "计算失败：%s" % e}), 500
    t = r.get("target") or {}
    return jsonify({
        "unit": UNIT[period],
        "horizon": int(r["horizon"]),
        "mainW": int(r["mainW"]),
        "total": int(r["total"]),          # 候选片段数（去时间重叠之前）
        "effN": int(r["effN"]),            # 去时间重叠之后的有效段数
        "wmode": wmode,
        "elapsed": round(time.time() - t0, 2),
        "target": {k: t.get(k) for k in
                   ("name", "code", "start", "end", "price", "L", "ohlc", "later", "gap", "real")},
    })


@app.get("/api/v2/report")
def v2_report():
    """V2 报告：三段分解 + 校准后的区间/概率 + 风险（波动、两种回撤）+ 可信度。

    与 /api/analog 用同一套选区：可选传 i0/i1（拖选的历史区间），
    不传就用最新一根 + 默认模板长度。
    """
    period = request.args.get("period", "w")
    code = request.args.get("code", "").strip()
    wv = request.args.get("W", "").strip()
    try:
        from prediction_v2.report import build_report
        p2 = _p2(period)
        d = p2.d
        as_of = tmpl = None
        if request.args.get("i1"):
            i1 = int(request.args.get("i1"))
            i1 = max(0, min(i1, d.T - 1))
            as_of = i1
            if request.args.get("i0"):
                i0 = max(0, min(int(request.args.get("i0")), i1))
                tmpl = i1 - i0 + 1
        r = build_report(p2, code, as_of=as_of, W=int(wv) if wv else None,
                         tmpl_len=tmpl)
        return jsonify(r)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": "计算失败：%s" % e}), 500


@app.get("/api/trend/path")
def trend_path():
    """Trend Path：未来多节点价格路径（紫色线的数据源）+ 三分类状态。"""
    period = request.args.get("period", "w")
    code = request.args.get("code", "").strip()
    hv = request.args.get("horizon", "").strip()
    av = request.args.get("as_of_index", "").strip()
    try:
        from trend.path_predict import predict as tp_predict
        td = _td(period)
        H = int(hv) if hv else 13
        as_of = int(av) if av else None
        return jsonify(tp_predict(td, code, as_of_index=as_of, H=H))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": "路径预测失败：%s" % e}), 500


@app.get("/api/trend/strength")
def trend_strength():
    """同行业强弱分位（周线）：量价 + 基本面 + 事件的横截面模型打分。

    口径（见 prediction_v2/reports/fundamentals-2026-12-10.md 的 V3.39~V3.42）：
      · 标签 = 同日截面未来 H 期收益最强 30%；purged 3 折样本外验收；
      · 十分位标定**必须**用样本外（`scripts/build_strength.py` 里的 OOS 折），
        用训练段自评会把多空差虚高 3~4 倍；
      · 实测：十分位单调 0.930/0.948/0.941（H=13/26/52），多空 +8.0/+12.5/+16.9%，
        只做多（最强 10% − 全市场）+2.55/+4.25/+5.47%，p 全部 0.0000。
      · **这不是目标价**：它只说"同行业里谁更强"，不说"价格会到多少"。
    """
    period = request.args.get("period", "w")
    code = (request.args.get("code") or "").strip()
    fp = os.path.join(ROOT, "data", "trend", "strength", period + ".json")
    if not os.path.exists(fp):
        return jsonify({"error": "该周期还没有强弱快照（先跑 scripts/build_strength.py）",
                        "period": period}), 404
    try:
        j = json.load(open(fp, encoding="utf-8"))
    except Exception as e:                                # noqa: BLE001
        return jsonify({"error": "强弱快照读取失败：%s" % str(e)[:80]}), 500
    hs = j.get("horizons") or {}
    out = dict(period=period, built_at=j.get("built_at"),
               calibration="样本外 purged 3 折", horizons={})
    for H, v in hs.items():
        out["horizons"][H] = dict(as_of=v.get("as_of"), deciles=v.get("deciles"),
                                  mkt_mean_pct=v.get("mkt_mean_pct"),
                                  calibration=v.get("calibration"))
        if code:
            out["horizons"][H]["self"] = (v.get("stocks") or {}).get(code)
    if code:
        out["code"] = code
        out["found"] = any(out["horizons"][H].get("self") for H in out["horizons"])
    return jsonify(out)


@app.get("/api/trend/band")
def trend_band():
    """零漂移中心 + EWMA 波动带（P1-b 验证过的那套）。

    中心不预测涨跌（=当前价水平），上下界 = 当前价 × exp(z_k · σ · √k)，
    σ 是该股自己的 EWMA(λ=0.94) 波动，z_k 取**该时点当时能看到的那一版**标定
    （按时间分版本，历史时点不会用上未来样本的分位数）。
    验收：日线 3/3 折、周线 2/3 折的 Winkler 优于常数分位区间，覆盖 76~84%（名义 80%）。
    """
    period = request.args.get("period", "w")
    code = request.args.get("code", "").strip()
    hv = request.args.get("horizon", "").strip()
    av = request.args.get("as_of_index", "").strip()
    if not code:
        return jsonify({"error": "缺少 code"}), 400
    try:
        from trend.path_band import ewma_band
        td = _td(period)
        H = int(hv) if hv else 26
        as_of = int(av) if av else None
        if (request.args.get("mode") or "").strip() in ("shape", "fuse"):
            # 画法②：中心 = 零漂移 + 标定幅度的形态（有回踩/反弹，但不携带方向）。
            # 只在"最近几根"可用：更早的时点，形态检索池会用到 as_of 之后的成熟片段。
            from trend.band_shape import shape_band
            sb = shape_band(td, code, H=H, as_of_index=as_of,\
                                  mode=(request.args.get("mode") or "shape").strip(),
                                  level=float(request.args.get("level") or 0.6))
            if not sb.get("available"):
                return jsonify({"error": sb.get("reason") or "该时点不提供形态中心",
                                "mode": "shape", "as_of_index": as_of,
                                "horizon": H}), 409
            try:
                from trend.path_predict import _future_dates
                sb["future_dates"] = _future_dates(td, int(sb.get("as_of_index")), H)
            except Exception:
                pass
            return jsonify(sb)
        out = ewma_band(td, code, H=H, as_of_index=as_of)
        if out is None:
            # 区分两种"没有带"：① 这个档位的标定还不存在/已过期（数据或口径变了，
            # 等后台 rebuild_trend_cache 跑完就会恢复）；② 时点太早、当时还没有成熟样本。
            # 以前两种情况都回一句"该时点还没有足够成熟的样本"，把"缓存过期"说成"历史太早"。
            from trend.path_band import try_z
            stale = try_z(td.period, H, td=td) is None
            msg = ("该档位的波动带还没标定，或标定已因行情/口径变化过期；"
                   "后台重建完成后会自动恢复（也可手动跑 scripts/rebuild_trend_cache.py）"
                   if stale else
                   "该时点还没有足够成熟的样本用于标定波动带"
                   "（历史时点只允许用当时已成熟的分位数）")
            return jsonify({"error": msg, "stale": bool(stale),
                            "as_of_index": as_of, "horizon": H}), 409
        # 横轴日期（和数据里已有的那几期用真实日期，其余外推）
        try:
            from trend.path_predict import _future_dates
            out["future_dates"] = _future_dates(td, int(out.get("as_of_index")), H)
        except Exception:
            pass
        return jsonify(out)
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": "波动带计算失败：%s" % e}), 500


if __name__ == "__main__":
    # 启动后后台预热日/月线（大约多占 600MB 内存，可用内存足够时很划算）
    if os.environ.get("TREND_WARM", "1") != "0":
        threading.Thread(target=_warm_periods, daemon=True).start()
    app.run(host="127.0.0.1", port=8600, threaded=True)




