# 覆盖率校准流程（一条流水线，一个实现）

> 实现：`scripts/coverage_tool.py`（原语）+ `scripts/calibrate_coverage.py`（CLI）。
> 相关脚本：`measure_band_coverage.py`（体检，已收敛到本实现）、`measure_cond_coverage.py`（分折诊断）、
> `solve_monthly_scale.py` / `solve_vol_scale.py`（两个已落地的求解案例）。

## 为什么要有这份流程

V5.0 这一轮在带宽上连续踩了 **三次"测量口径与生产不一致"** 的坑，每次都会得出错误结论：

1. 用**代理带**（单一 γ + 未平滑的 |超额| 分位）测，得出"周线偏宽 8~10pt"——
   换成生产路径后实测是 ±2.1pt，**结论完全反了**；
2. 标定窗口只取 `didx+H ≤ cal_start`，周线折 1 只剩 **11 个唯一时点**，γ 估得极不稳；
3. 测量脚本没有乘上 σ 的波动状态系数，测的**不是**页面画的那条带。

所以固定成一条流水线：**先测生产带 → 预注册判据 → 训练折拟合 → 留出折验证 → 通过才写入**。

## 生产口径（必须一致）

```
σ_eff = ewma_vol(λ 按周期：周 0.988 / 月 0.99 / 日 0.94)
         × cov_scale      （档位级系数，z 文件顶层）
         × vol_scale(rv5) （波动状态三档系数，z 文件顶层 cov_scale_vol）
u_k   = (Lg[i+k] − Lg[i]) / (σ_eff · √k)
覆盖   = z_lo(k) ≤ u_k ≤ z_hi(k)         z 取**当时那一版**（`z_for`，因果；缺版本就跳过，不拿全量兜底）
```

## 三个原语

| 原语 | 作用 |
|---|---|
| `Gear(period, H)` | 备好一个档位的面板、σ、z 访问、三个维度的分组（dur / size / vol，全部因果） |
| `scan(gear, folds, dims, extra)` | 在指定折上测覆盖率（全局 + 分组），`extra` 可叠加候选系数 |
| `solve(gear, dim, fit_folds)` | 逐分组二分，求"该组覆盖 = 80%"的 σ 系数 |
| `validate(gear, dim, hold_folds, sc)` | 留出折验证：每组落在 80%±5pt 且组间跨度 ≤5pt |
| `write_scale(period, H, kind, payload)` | 通过才写进 z 文件（`cov_scale` / `cov_scale_vol`） |

## 用法

```bash
# 体检：13 个档位的全局覆盖率
python scripts/calibrate_coverage.py report
# 体检：带分组（vol / size / dur）
python scripts/calibrate_coverage.py report --period w --H 26 --dims vol,size
# 校准：整档一个系数（月线期限效应就是这么做的）
python scripts/calibrate_coverage.py fit --period m --H 12 --dim gear
# 校准：按波动状态分三档（d60 就是这么做的）
python scripts/calibrate_coverage.py fit --period d --H 60 --dim vol
# 只算不写
python scripts/calibrate_coverage.py fit --period d --H 60 --dim vol --dry-run
```

**预注册判据**（写在 `validate()` 里，跑完不改）：
训练折 = 折 1+2，留出折 = 折 3；留出折每组 80%±5pt 且跨度 ≤5pt；不通过只打印、不写文件。

## 已落地的两个系数

| 现象 | 修正 | 留出验证 |
|---|---|---|
| 月线随期限单调不足（m_1 76.9 → m_24 65.3%） | `cov_scale = 1.099 + 0.0198·H`（m_1/3/6/12 拟合） | **m_24 65.3% → 80.9%** |
| d 60 低波动状态带太窄（三折 79.0/68.9/76.7%，高波 87.6/83.5/84.3%） | `cov_scale_vol` 三档 1.175 / 1.025 / 0.856（vol 维度） | 折 3 跨度 **7.3pt → 4.0pt**；落地后复测 **1.0pt** |

## 以后要加一个新维度时（三步）

1. 在 `coverage_tool.DIM_NG` 里登记该维度的组数，并在 `Gear.groups()` 里实现**因果**分组；
2. 跑 `calibrate_coverage.py report --dims <新维度>` 看是否真有偏离（>5pt 才值得做）；
3. 跑 `fit --dim <新维度>`；**留出验证通过**才允许写进 z 文件，并在 `docs/experiments.md` 记一条。

生产侧目前只支持 `cov_scale`（整档）与 `cov_scale_vol`（波动状态）；其它维度即使验证通过也只报告，
不写入——要上线得先改 `path_band.vol_scale_for` 的对应实现（这是有意的闸门）。
