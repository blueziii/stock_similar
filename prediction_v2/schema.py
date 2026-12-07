# -*- coding: utf-8 -*-
"""预测记录（快照）的数据结构 + 读写。

每条预测都把**预测当时的输入**完整存下来（候选片段、市场/行业状态、相对强度、
各分量的取值、模型版本），这样：
  - 事后复盘时不需要用今天的数据重算过去的特征；
  - 同一份快照可以被多个验证脚本反复使用（可续跑）；
  - 换模型版本时能和旧版本逐条对照（`model_version` 不同即不同批次）。
"""
import os
import json
import time
from dataclasses import dataclass, field, asdict


@dataclass
class PredictionRecord:
    symbol: str                      # 股票代码（engine 口径，如 sh600000）
    name: str = ""
    period: str = "w"                 # d / w / m
    as_of: str = ""                   # 预测时点的日期字符串（该周期的日期口径）
    as_of_index: int = -1             # 预测时点在该周期数据里的下标
    horizon: int = 26                 # 预测档位（期数）
    unit: str = "周"
    industry: str = ""                # 申万一级行业
    industry_fine: str = ""           # 申万二级行业

    # ---- 输入快照 ----
    analog_returns: list = field(default_factory=list)   # 候选片段的个股未来收益(%)
    analog_market: list = field(default_factory=list)    # 同一片段之后的全市场中位收益(%)
    analog_industry: list = field(default_factory=list)  # 同一片段的行业超额(%)
    analog_codes: list = field(default_factory=list)
    analog_ends: list = field(default_factory=list)      # 候选片段结束日期
    market_state: dict = field(default_factory=dict)     # 当期市场状态（5 维）
    industry_state: dict = field(default_factory=dict)   # 当期行业状态
    vol_state: dict = field(default_factory=dict)        # 当期个股波动状态
    relative_strength: float = 0.0                       # 个股相对行业的强弱（z）
    beta: float = 1.0                                    # 对市场收益的暴露
    gamma: float = 1.0                                   # 对行业超额的暴露

    # ---- 各分量 ----
    pred_market: float = 0.0
    pred_industry: float = 0.0
    pred_stock: float = 0.0
    industry_source: str = ""         # same_industry / none
    n_used: int = 0
    eff_n: int = 0

    # ---- 输出 ----
    predicted_return: float = 0.0      # %
    up_probability: float = 0.5
    down_probability: float = 0.5
    quantiles: dict = field(default_factory=dict)   # p5..p95（%）
    downside_risk: float = 0.0         # 5% 条件期望（ES5，负值）
    mdd_quantiles: dict = field(default_factory=dict)   # 峰谷回撤 p10/p50/p90（负值）
    mdd1_quantiles: dict = field(default_factory=dict)  # 起点→最低点回撤 p10/p50/p90
    vol_quantiles: dict = field(default_factory=dict)   # 同期已实现波动 p50/p90
    base_risk: dict = field(default_factory=dict)       # 基准：EWMA 波动、自身历史波动/回撤
    pred_mdd: float = 0.0              # 典型回撤（中位）
    confidence: float = 0.5
    model_version: str = ""

    # ---- 事后填（验证时写入，不影响推理） ----
    actual_return: float = None
    actual_market: float = None
    actual_industry: float = None
    actual_mdd: float = None           # 峰谷回撤
    actual_mdd1: float = None          # 起点→最低点
    actual_vol: float = None
    evaluated: bool = False

    def to_json(self):
        return json.dumps(asdict(self), ensure_ascii=False)

    @staticmethod
    def from_json(s):
        d = json.loads(s)
        keep = {k: v for k, v in d.items() if k in PredictionRecord.__dataclass_fields__}
        return PredictionRecord(**keep)


def append_jsonl(path, rec):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "a", encoding="utf-8") as f:
        f.write(rec.to_json() + "\n")


def read_jsonl(path):
    if not os.path.exists(path):
        return []
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                out.append(PredictionRecord.from_json(line))
    return out


def snapshot_path(out_dir, period, horizon, model_version):
    tag = "%s_%s_%s" % (period, horizon, model_version)
    return os.path.join(out_dir, "pred_%s.jsonl" % tag)


def new_meta(extra=None):
    m = {"created": time.strftime("%Y-%m-%d %H:%M:%S")}
    if extra:
        m.update(extra)
    return m
