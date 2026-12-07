# -*- coding: utf-8 -*-
"""抓新浪的申万行业分类 → data/industry.json（股票 → 申万一级/二级行业名）。

为什么用新浪：东财 push2 接口在本机不通（直连和本地代理都失败），新浪可以。
新浪的节点树里有申万一级（`sw1_`，31 个）和二级（`sw2_`，131 个）行业成分，
一次抓完，之后 build_industry.py 用它算行业指数与行业超额。

用法：
    python scripts/fetch_industry.py
"""
import os
import json
import time
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(HERE, "..", "data")
UA = {"User-Agent": "Mozilla/5.0", "Referer": "http://finance.sina.com.cn"}
NODES = ("http://money.finance.sina.com.cn/quotes_service/api/json_v2.php/"
         "Market_Center.getHQNodes")
MEMBERS = ("http://vip.stock.finance.sina.com.cn/quotes_service/api/json_v2.php/"
           "Market_Center.getHQNodeData?page={page}&num=100&sort=symbol&asc=1"
           "&node={node}&_s_r_a=page")
LEVELS = (("sw1", "申万一级"), ("sw2", "申万二级"))


def get(url, tries=3):
    for k in range(tries):
        try:
            req = urllib.request.Request(url, headers=UA)
            return urllib.request.urlopen(req, timeout=25).read().decode("utf-8", "replace")
        except Exception:
            if k == tries - 1:
                raise
            time.sleep(1.5 * (k + 1))


def walk(node, out):
    """在嵌套节点树里找 [名称, 空, 节点码] 形式的叶子。"""
    if isinstance(node, list):
        if (len(node) == 3 and isinstance(node[0], str) and isinstance(node[1], str)
                and isinstance(node[2], str) and len(node[2]) > 3):
            out.append((node[0], node[2]))
            return
        for x in node:
            walk(x, out)


def fetch_node(node):
    """取一个行业节点的全部成分股代码。"""
    out, page = [], 1
    while True:
        rows = json.loads(get(MEMBERS.format(page=page, node=node)))
        if not rows:
            break
        out += [str(r.get("symbol", "")) for r in rows if r.get("symbol")]
        if len(rows) < 100:
            break
        page += 1
        time.sleep(0.12)
    return out


def main():
    leaves = []
    walk(json.loads(get(NODES)), leaves)
    mp, counts = {}, {}
    for pref, label in LEVELS:
        nodes = [(nm, nd) for nm, nd in leaves if nd.startswith(pref + "_")]
        print(f"\n{label}：{len(nodes)} 个行业")
        for nm, nd in nodes:
            try:
                syms = fetch_node(nd)
            except Exception as e:
                print(f"  {nm} 失败：{e}")
                continue
            for s in syms:
                mp.setdefault(s, {})[pref] = nm
            counts["%s:%s" % (pref, nm)] = len(syms)
            print(f"  {nm:<12} {len(syms):>4} 只", flush=True)
            time.sleep(0.12)
    both = sum(1 for v in mp.values() if "sw1" in v)
    os.makedirs(DATA, exist_ok=True)
    fp = os.path.join(DATA, "industry.json")
    with open(fp, "w", encoding="utf-8") as f:
        json.dump({"source": "新浪节点树 sw1/sw2（申万一级/二级）", "map": mp,
                   "counts": counts}, f, ensure_ascii=False)
    print(f"\n覆盖 {len(mp)} 只（其中有一级行业 {both} 只）→ {fp}")


if __name__ == "__main__":
    main()
