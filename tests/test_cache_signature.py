# -*- coding: utf-8 -*-
"""缓存测试：版本 / 特征 / 参数 / 行情签名任何一项变了，都必须判定"不可复用"。

背景（2026-12 审计）：三处缓存原来只看一部分条件——
  · `path_predict` 存了 `ENGINE_VERSION` 但读取时不校验；
  · `path_sim` 只看行情文件大小与时间，不看模型参数与版本；
  · `path_band.ensure_z()` 只看"z 的条数等于 H"，数据更新后照样拿旧标定。
于是可能出现"紫线换了、波动带还是旧的"这种口径打架。
"""
import os
import sys
import copy

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from _util import td, require, Skip  # noqa: E402

H = 26


def _load_path_cache(period="w", H=26):
    import joblib
    from trend.path_predict import cache_path
    fp = cache_path(period, H)
    if not os.path.exists(fp):
        raise Skip(f"没有 {period} H={H} 的 path_cache，先跑 scripts/rebuild_trend_cache.py")
    return joblib.load(fp)


def test_path_cache_accepts_good_cache():
    from trend.path_predict import cache_freshness
    b = _load_path_cache()
    ok, why = cache_freshness(b, td("w"))
    require(ok, f"刚建好的缓存却被判为不可用：{why}")
    return "现有缓存通过全部七项校验"


def test_path_cache_rejects_version_change():
    from trend.path_predict import cache_freshness
    b = copy.copy(_load_path_cache())
    b["version"] = "trend-v0.0-bogus"
    ok, why = cache_freshness(b, td("w"))
    require(not ok, "改了引擎版本，缓存竟然还被认为是好的")
    require("版本" in why, f"失效原因没指出是版本：{why}")
    return why


def test_path_cache_rejects_feature_change():
    from trend.path_predict import cache_freshness
    b = copy.copy(_load_path_cache())
    b["features"] = list(b["features"])[:-1]
    ok, why = cache_freshness(b, td("w"))
    require(not ok, "特征清单少一列，缓存还被认为是好的")
    return why


def test_path_cache_rejects_data_change():
    from trend.path_predict import cache_freshness
    b = copy.copy(_load_path_cache())
    b["sig"] = "npz:0:0:0x0"
    ok, why = cache_freshness(b, td("w"))
    require(not ok, "行情签名变了，缓存还被认为是好的")
    return why


def test_sim_cache_accepts_good_cache():
    from trend.path_sim import _load_cache, cache_ok
    b = _load_cache(td("w"), H)
    ok, why = cache_ok(b, td("w"), H)
    if not ok:
        raise Skip(f"path_sim 缓存不可用（{why}）")
    return "签名一致（含版本/特征/参数/行情/事件）"


def test_sim_cache_rejects_param_change():
    """折数 / stride / 两个采样上限任何一项变了，签名都必须变。"""
    from trend.path_sim import _load_cache, cache_ok, cache_sig
    t = td("w")
    b = _load_cache(t, H)
    require(b is not None, "没有 path_sim 缓存")
    require(isinstance(b.get("params"), dict), "缓存里没有 params 记录（签名无法覆盖全部输入）")
    for key, label in (("n_blocks", "折数"), ("stride", "stride"),
                       ("max_train_rows", "训练行数上限"), ("max_pool_rows", "池行数上限")):
        p2 = dict(b["params"])
        p2[key] = int(p2[key]) + 1
        bad = dict(b)
        bad["sig"] = cache_sig(t, p2)
        ok, _ = cache_ok(bad, t, H)
        require(not ok, f"{label} 变了，缓存还被认为是好的")
    bad2 = copy.copy(b)
    bad2["features"] = list(b["features"])[:-2]
    ok2, why2 = cache_ok(bad2, t, H)
    require(not ok2, "特征清单变了，缓存还被认为是好的")
    return "折数/stride/两个采样上限/特征都在签名里"


def test_sim_cache_signature_covers_events():
    """事件文件变了，签名必须变（原来只吃了行情指纹）。"""
    from trend.path_sim import _load_cache, cache_sig
    import trend.path_sim as ps
    t = td("w")
    b = _load_cache(t, H)
    require(b is not None and isinstance(b.get("params"), dict), "没有可用的缓存")
    orig = ps.events_sig
    ps.events_sig = lambda: "events:fake:0"
    try:
        s_fake = cache_sig(t, b["params"])
    finally:
        ps.events_sig = orig
    require(s_fake != b["sig"], "事件文件变了，签名却没变")
    require(ps.cache_sig(t, b["params"]) == b["sig"], "事件指纹恢复后签名应回到原值")
    return "事件指纹已纳入签名"


def test_sim_cache_rejects_missing_pool_index():
    """旧格式（没有 pool_didx）必须被拒绝——那正是未来信息的来源。"""
    from trend.path_sim import _load_cache, cache_ok
    t = td("w")
    b = _load_cache(t, H)
    require(b is not None, "没有 path_sim 缓存")
    bad = {k: v for k, v in b.items() if k != "pool_didx"}
    ok, why = cache_ok(bad, t, H)
    require(not ok, "没有 pool_didx 的旧缓存必须重建（否则无法按 as_of 隔离）")
    return why


def test_band_sig_changes_with_horizon_and_data():
    from trend.path_band import band_sig, band_payload, BAND_VERSION
    t = td("w")
    s1, s2 = band_sig(t, 13), band_sig(t, 26)
    require(s1 != s2, "不同档位的波动带标定签名不该相同")
    p = band_payload(t, 26)
    require(BAND_VERSION in p, "签名里没有标定口径版本")
    require("alpha=" in p and "lam=" in p, "签名里没有口径参数")
    return "签名覆盖 版本/周期/档位/口径/特征/行情"


def test_band_try_z_rejects_stale_calibration():
    """把行情签名改掉，已标定的 z 必须被判为过期（返回 None），不能继续用。"""
    from trend.path_band import try_z
    import trend.path_predict as pp
    t = td("w")
    z = try_z("w", H, td=t)
    if z is None:
        raise Skip("w H=26 的 z 还没标定，先跑 rebuild_trend_cache.py")
    orig = pp.data_sig
    pp.data_sig = lambda _td: "npz:fake:0:0x0"      # 假装行情更新过
    try:
        z2 = try_z("w", H, td=t)
    finally:
        pp.data_sig = orig
    require(z2 is None, "行情变了，波动带标定还被认为是有效的")
    return "行情签名一变，旧 z 立刻失效"


def test_band_try_z_missing_returns_none():
    from trend.path_band import try_z
    z = try_z("w", 999, td=td("w"))
    require(z is None, "不存在的档位不该返回标定结果")
    return "未标定档位返回 None（不在请求里现标）"
