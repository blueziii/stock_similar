# -*- coding: utf-8 -*-
"""动态相似形态网站后端 v2（日/周/月，模板可在 K 线图上自选）。"""
import os, sys, gc, time, bisect, datetime, subprocess, threading
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from flask import Flask, jsonify, request, make_response, send_from_directory
from engine import Engine, UNIT, PRESETS, DEFAULT_W, TMPL_LEN, MAIN_H

HERE = os.path.dirname(os.path.abspath(__file__))
app = Flask(__name__, static_folder=os.path.join(HERE, "static"), static_url_path="")
E = Engine("w")
print("engine ready:", [(p, s.T, s.N) for p, s in E.sets.items()], flush=True)

# ---- prediction_v2（独立预测/验证引擎，见 README「V2.1」~「V2.3」）----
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
    _DK.clear()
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
        _DK.clear()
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

# ---- 多周期融合 ----
# 把「当前周期主档位的日历长度」映射到另外两个周期最接近的档位
MTF_CAL = {("d", "w"): 13, ("d", "m"): 3,
           ("w", "d"): 120, ("w", "m"): 6,
           ("m", "d"): 60, ("m", "w"): 13}
# 各档位在严格样本外口径下的排序相关（scripts/validate_oos.py，2026-12-07）。
# 严格口径下这些相关全部约等于 0（周线 -0.01~0.14，日线 -0.08~0.19，月线更小），
# 已经不能当权重用了 —— 所以多周期融合改成等权，只是把三个周期的区间取平均，
# 不再宣称「按历史准确度加权」。
MTF_IC = {("d", 60): 1.0, ("d", 120): 1.0,
          ("w", 13): 1.0, ("w", 26): 1.0,
          ("m", 3): 1.0, ("m", 6): 1.0}
_DK = {}


def _dkey(p, s):
    if p == "w":
        y, w = int(s[:4]), int(s[5:])
        return datetime.date.fromisocalendar(y, w, 5).toordinal()
    if p == "m":
        return datetime.date(int(s[:4]), int(s[5:7]), 28).toordinal()
    return datetime.date(*map(int, s.split("-"))).toordinal()


def _dkeys(p):
    if p not in _DK:
        _DK[p] = [_dkey(p, s) for s in E.get(p).dates]
    return _DK[p]


def _mtf_one(code, period, tgt, p):
    """算另外一个周期在同一时点、相近 horizon 的预测（供并行调用）"""
    W = MTF_CAL.get((period, p))
    dp = E.get(p)
    if W is None or code not in dp.idx:
        return None
    j = dp.idx[code]
    i = bisect.bisect_right(_dkeys(p), tgt) - 1
    if i < 20:
        return None
    L = min(int(TMPL_LEN.get(p, 52)), i + 1)
    try:
        r = _calc(p, code, i - L + 1, i, 0.85, "heavy")
    except Exception:
        return None
    s = next((x for x in r["stats"] if x["W"] == W), None)
    if s is None:
        return None
    return p, {"med": s.get("fmed", s["median"]), "win": s["win"],
               "p10": s.get("fp10", s["p10"]), "p90": s.get("fp90", s["p90"]),
               "W": W, "unit": UNIT[p], "date": dp.dates[i],
               "ic": MTF_IC.get((p, W), 0.5)}


def _mtf(code, period, i1):
    """另外两个周期在同一时点、相近 horizon 的预测（两周期并行）"""
    tgt = _dkeys(period)[i1]
    todo = [p for p in ("d", "w", "m") if p != period]
    out = {}
    with ThreadPoolExecutor(max_workers=len(todo)) as ex:
        for res in ex.map(lambda p: _mtf_one(code, period, tgt, p), todo):
            if res:
                out[res[0]] = res[1]
    return out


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


@app.get("/api/multi")
def multi():
    """同一只股票，日/周/月三个周期各按最优配置跑一遍，做对照。"""
    code = request.args.get("code", "").strip()
    out = []
    for p in ("d", "w", "m"):
        d = E.get(p)
        rec = {"period": p, "unit": UNIT[p]}
        if code not in d.idx:
            rec["error"] = "该周期无数据"
            out.append(rec)
            continue
        j = d.idx[code]
        ok = [i for i in range(d.T) if np_ok(d.Lg[i, j])]
        if len(ok) < 40:
            rec["error"] = "历史太短"
            out.append(rec)
            continue
        i1 = int(ok[-1])
        L = min(int(TMPL_LEN.get(p, 52)), len(ok))
        i0 = max(int(ok[0]), i1 - L + 1)
        try:
            r = _calc(p, code, i0, i1, 0.85, "heavy")
        except Exception as e:
            rec["error"] = "计算失败：%s" % e
            out.append(rec)
            continue
        s = next((x for x in r["stats"] if x["W"] == r["mainW"]), None)
        if s is None:
            rec["error"] = "样本不足"
            out.append(rec)
            continue
        rec.update({
            "L": i1 - i0 + 1, "start": d.dates[i0], "end": d.dates[i1],
            "price": r["target"]["price"], "W": r["mainW"],
            "med": s.get("fmed", s["median"]), "win": s["win"],
            "p10": s.get("fp10"), "p90": s.get("fp90"),
            "base": s.get("bmed"), "ex": s.get("emed"),
            "cons": r["consensus"], "n": s["n"],
        })
        out.append(rec)
    return jsonify({"code": code, "items": out})


@app.get("/api/analog")
def analog():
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
    # 主计算和「另外两个周期」互相独立，并行跑
    try:
        with ThreadPoolExecutor(max_workers=2) as _ex:
            _f_main = _ex.submit(_calc, period, code, i0, i1, thr, wmode)
            _f_mtf = _ex.submit(_mtf, code, period, i1)
            r = _f_main.result()
            try:
                _mtf_res = _f_mtf.result()
            except Exception:
                _mtf_res = {}
    except ValueError as e:
        return jsonify({"error": str(e)}), 400
    except Exception as e:
        return jsonify({"error": "计算失败：%s" % e}), 500
    r = dict(r)
    r["wmode"] = wmode
    r["elapsed"] = round(time.time() - t0, 2)
    r["mtf"] = _mtf_res or {}
    cur = next((s for s in r["stats"] if s["W"] == r.get("mainW")), None)
    parts = []
    if cur is not None:
        parts.append({"p": period, "unit": UNIT[period], "W": r["mainW"],
                      "wt": MTF_IC.get((period, r["mainW"]), 0.5),
                      "med": cur.get("fmed", cur["median"]), "win": cur["win"],
                      "p10": cur.get("fp10", cur["p10"]),
                      "p90": cur.get("fp90", cur["p90"])})
    for p, v in r["mtf"].items():
        parts.append({"p": p, "unit": v["unit"], "W": v["W"], "wt": v["ic"],
                      "med": v["med"], "win": v["win"],
                      "p10": v["p10"], "p90": v["p90"]})
    sw = sum(x["wt"] for x in parts)
    if len(parts) > 1 and sw > 0:
        r["fusion"] = {
            "med": round(sum(x["wt"] * x["med"] for x in parts) / sw, 1),
            "win": round(sum(x["wt"] * x["win"] for x in parts) / sw),
            "p10": round(sum(x["wt"] * x["p10"] for x in parts) / sw, 1),
            "p90": round(sum(x["wt"] * x["p90"] for x in parts) / sw, 1),
            "parts": [{"p": x["p"], "unit": x["unit"], "W": x["W"],
                       "med": x["med"], "win": x["win"],
                       "wt": round(x["wt"] / sw, 3)} for x in parts],
        }
    return jsonify(r)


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


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8600, threaded=True)


