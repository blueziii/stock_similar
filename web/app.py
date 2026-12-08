# -*- coding: utf-8 -*-
"""动态相似形态网站后端 v2（日/周/月，模板可在 K 线图上自选）。"""
import os, sys, gc, time, subprocess, threading
from functools import lru_cache
from flask import Flask, jsonify, request, make_response, send_from_directory
from engine import Engine, UNIT, PRESETS, DEFAULT_W, TMPL_LEN, MAIN_H

HERE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(HERE, "static"), static_url_path="")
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

# ---- 数据更新 ----
UPD = {"running": False, "step": "", "log": [], "ok": None,
       "started": None, "finished": None}
_UPD_LOCK = threading.Lock()


def _run_update(fast):
    script = os.path.join(HERE, "..", "scripts", "update_data.py")
    cmd = [sys.executable, script] + (["--fast"] if fast else [])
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
    try:
        env = dict(os.environ, PYTHONIOENCODING="utf-8", PYTHONUTF8="1")
        p = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=env,
                             text=True, encoding="utf-8", errors="replace", bufsize=1)
        for line in p.stdout:
            line = line.rstrip()
            if not line:
                continue
            UPD["log"].append(line)
            UPD["log"] = UPD["log"][-300:]
            UPD["step"] = line.strip()[:120]
        p.wait()
        ok = (p.returncode == 0)
    except Exception as e:
        UPD["log"].append("失败：%r" % (e,))
    if not ok:
        UPD["step"] = "更新失败"
    UPD["running"] = False
    UPD["ok"] = ok
    UPD["finished"] = time.time()
    if ok:
        # 强制重载，让新数据生效
        E.sets.clear()


@app.before_request
def _guard_updating():
    """更新数据期间挡住业务接口（数据文件正被重写）。"""
    if UPD["running"] and request.path.startswith("/api/") \
            and not request.path.startswith("/api/update"):
        return jsonify({"error": "正在更新数据，请稍后再试"}), 503


@app.post("/api/update")
def update_start():
    fast = request.args.get("fast", "1") == "1"
    with _UPD_LOCK:
        if UPD["running"]:
            return jsonify({"error": "正在更新中，请稍等"}), 409
        UPD.update(running=True, step="启动…", log=[], ok=None,
                   started=time.time(), finished=None)
    threading.Thread(target=_run_update, args=(fast,), daemon=True).start()
    return jsonify({"ok": True, "fast": fast})


@app.get("/api/trend/track")
def trend_track():
    """预测误差追踪：已成熟的历史预测 vs 实际走势。"""
    period = request.args.get("period")
    recent = int(request.args.get("recent", 30))
    try:
        from trend.pred_track import evaluate, evaluate_roll
        out = evaluate(period, recent)
        try:
            out["roll"] = evaluate_roll(recent)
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
                    "lastDate": d.dates[-1], "stocks": d.N})

@app.route("/")
def index():
    # 前端改动频繁：明确禁止缓存，避免浏览器拿着旧 JS 看旧图
    r = make_response(send_from_directory(os.path.join(HERE, "static"), "index.html"))
    r.headers["Cache-Control"] = "no-store, max-age=0"
    return r


@app.after_request
def _no_cache_api(resp):
    if request.path.startswith("/api/") or request.path == "/":
        resp.headers["Cache-Control"] = "no-store, max-age=0"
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


@app.get("/api/trend/band")
def trend_band():
    """零漂移中心 + EWMA 波动带（P1-b 验证过的那套）。

    中心不预测涨跌（=当前价水平），上下界 = 当前价 × exp(z_k · σ · √k)，
    σ 是该股自己的 EWMA(λ=0.94) 波动，z_k 由训练集标准化残差分位标定。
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
        return jsonify(ewma_band(td, code, H=H, as_of_index=as_of))
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": "波动带计算失败：%s" % e}), 500


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8600, threaded=True)


