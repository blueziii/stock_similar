# -*- coding: utf-8 -*-
"""用新浪「不复权周线/日线 + 复权因子」重建等比前复权数据（替代腾讯失真数据）。"""
import bisect, contextlib, json, os, pickle, re, sys, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120"}


def get(u, timeout=25, retries=3):
    for a in range(retries):
        try:
            return urllib.request.urlopen(
                urllib.request.Request(u, headers=UA), timeout=timeout
            ).read().decode("utf-8", "ignore")
        except Exception:
            time.sleep(0.3 * (a + 1))
    return None


# datalen 原来写死 1023 —— 这是接口的上限参数，直接导致：
#   日线只有 2022-09 以来约 1023 个交易日（4 年）
#   周线只有 2006-12 以来约 1023 周（20 年）
# 实测可以调到 8000，日线能拿到 6000+ 条（茅台 2001 年上市至今全历史）。
DLEN = {"d": 8000, "w": 4000}


def kline(sym, scale):
    n = DLEN["w"] if scale == 1200 else DLEN["d"]
    u = ("https://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
         f"CN_MarketData.getKLineData?symbol={sym}&scale={scale}&ma=no&datalen={n}")
    t = get(u)
    if not t or not t.strip().startswith("["):
        return []
    try:
        arr = json.loads(t)
    except Exception:
        return []
    out = []
    for r in arr:
        try:
            o, h, l, c = (float(r["open"]), float(r["high"]),
                          float(r["low"]), float(r["close"]))
        except Exception:
            continue
        if c > 0 and o > 0:
            out.append((r["day"], o, c, h, l, float(r.get("volume") or 0)))
    return out


def factor(sym):
    t = get(f"https://finance.sina.com.cn/realstock/company/{sym}/qfq.js")
    if not t:
        return []
    m = re.search(r"=\s*(\{.*\})", t, re.S)
    if not m:
        return []
    try:
        d = json.loads(m.group(1))
    except Exception:
        return []
    out = [(e["d"], float(e["f"])) for e in d["data"]]
    out.sort()
    return out


def adjust(rows, fac):
    """前复权价 = 不复权价 / f(t)。

    `qfq.js` 的 data 是**按事件日期升序**的累积因子表：日期 e 上的 f 表示
    「e 当天及之后、下一个事件之前」应当使用的除数（最新事件之后为 1.0）。
    所以某根 K 线的除数 = **最后一个事件日期 <= 该 K 线日期** 的 f；
    早于第一个事件的 K 线沿用表首的 f（新浪会把表首补成 1900-01-01 兜底）。

    旧实现取的是"第一个 >= 该 K 线日期"的因子（`ds[j] < d` 循环），
    等于把每一段的除数提前了一个事件：除权当天的跳空完全没被消掉，
    反而在下一个事件日凭空补出一个反向跳变。实测（2019 年后日线）：
    全市场 `|对数日收益| > 0.27`（超过 30% 涨跌停）的格子从 4,958 降到 407，
    其中 2,467 个原本就紧贴除权日（sz002594 2024-07-30 +197%、2025-07-29 -67%）。
    见 docs/audit-2026-12-09.md P0-1。
    """
    if not fac:
        return rows
    ds = [x[0] for x in fac]
    fs = [x[1] for x in fac]
    res = []
    for d, o, c, h, l, v in rows:
        j = bisect.bisect_right(ds, d) - 1
        f = fs[j] if j >= 0 else fs[0]
        if f <= 0:
            f = 1.0
        res.append((d, o / f, c / f, h / f, l / f, v))
    return res


def work(sym):
    wk = kline(sym, 1200)
    dy = kline(sym, 240)
    fa = factor(sym)
    if not wk and not dy:
        return sym, None
    return sym, {"w": adjust(wk, fa), "d": adjust(dy, fa), "f": fa}


PKL = os.path.join(DATA, "sina_all.pkl")


@contextlib.contextmanager
def pkl_lock(timeout=900, stale=1800):
    """独占 `sina_all.pkl` 的读-改-写（**跨进程**）。

    `fetch_one.py` / `fetch_sina_all.py` / 网页后台都可能同时改这一个文件：
    读进来 1.2GB → 改一只 → 写回去，中间任何一次并发都会丢掉对方的更新（经典 lost update），
    而且不会有任何报错。用 O_EXCL 建锁文件；超过 stale 秒的锁视为上次崩溃残留。
    """
    lp = PKL + ".lock"
    t0 = time.time()
    fd = None
    while True:
        try:
            fd = os.open(lp, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
            os.write(fd, f"{os.getpid()} {time.time():.0f}".encode())
            break
        except FileExistsError:
            try:
                age = time.time() - os.path.getmtime(lp)
            except OSError:
                age = 0.0
            if age > stale:
                try:
                    os.remove(lp)
                except OSError:
                    pass
                continue
            if time.time() - t0 > timeout:
                raise RuntimeError(f"等待 {lp} 超时（{timeout}s），可能有另一个抓取进程在跑")
            time.sleep(1.0)
    try:
        yield lp
    finally:
        if fd is not None:
            try:
                os.close(fd)
            except OSError:
                pass
        try:
            os.remove(lp)
        except OSError:
            pass


def _save_atomic(snap):
    """原子写：先写 .tmp 再 os.replace。原来直接 `pickle.dump(out, open(PKL,'wb'))`，
    中途崩溃/断电就把 1.1GB 的唯一样本库写成半截，且没有备份。
    """
    tmp = PKL + ".tmp"
    with open(tmp, "wb") as fh:
        pickle.dump(snap, fh, protocol=pickle.HIGHEST_PROTOCOL)
    os.replace(tmp, PKL)


def _load_existing():
    """读已有个股库（用于合并）。抓取失败时**不能**让库变小。"""
    if not os.path.exists(PKL):
        return {}
    try:
        with open(PKL, "rb") as fh:
            old = pickle.load(fh)
        return old if isinstance(old, dict) else {}
    except Exception as e:
        print(f"⚠ 旧库读取失败（{e}），将整体重写", flush=True)
        return {}


def main(limit=None):
    uni = json.load(open(os.path.join(DATA, "universe.json"), encoding="utf-8"))
    syms = [u["s"] for u in uni]
    if limit:
        syms = syms[:limit]
    # 与旧库合并：这样"这次没抓到"的股票保留上一版数据，而不是被空值/半截结果覆盖掉。
    # 原来每 200 只就把**当前进度**的 dict 直接覆盖写盘，一次限流就能让股票池缩水，
    # 而且退出码照样是 0，脚本链看不出来。
    snap = _load_existing()
    n_old = len(snap)
    out, fail = {}, []
    t0 = time.time()
    with ThreadPoolExecutor(8) as ex:
        for i, (s, r) in enumerate(ex.map(work, syms), 1):
            if r:
                out[s] = r
                snap[s] = r
            else:
                fail.append(s)
            if i % 200 == 0:
                # 进度标记给桌面端 job-progress 插件读；总只数 5581 > 插件上限 1000，
                # 所以这里报**百分比**而不是 `i/5581`（插件对 total>1000 直接拒收）。
                print(f"进度 {100.0 * i / max(1, len(syms)):.0f}% 已处理 {i} 只 / "
                      f"共 {len(syms)} 只，ok={len(out)} fail={len(fail)} "
                      f"{time.time()-t0:.0f}s", flush=True)
                _save_atomic(snap)
    _save_atomic(snap)
    n_keep = len(snap) - len(out)
    print(f"done 抓到 {len(out)}，失败 {len(fail)}，库内合计 {len(snap)}"
          f"（其中 {n_keep} 只沿用旧数据，旧库原有 {n_old} 只），{time.time()-t0:.0f}s", flush=True)
    if fail:
        print(f"未能抓到：{fail[:12]}{' …' if len(fail) > 12 else ''}", flush=True)
    # 失败率过高时返回非 0：调用方（update_data / 网页后台）要能看见"这次更新其实没成功"。
    if len(syms) >= 200 and len(fail) > max(20, int(0.05 * len(syms))):
        print(f"⚠ 失败率 {100.0*len(fail)/len(syms):.1f}% 过高，判定本次抓取失败", flush=True)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main(int(sys.argv[1]) if len(sys.argv) > 1 else None) or 0)
