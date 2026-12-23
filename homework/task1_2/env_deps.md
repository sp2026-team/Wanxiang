# 运行环境、依赖清单与复现说明（第一题 & 第二题）

本说明对应《随机过程》期末作业 **第一题（Agentic Workflow 复现）** 与 **第二题（多方法与多场景对比及误差分析）**，严格遵循“不修改仓库原有核心源码、所有实验代码与产物统一存放于 `homework/task1_2/`”的协作规范。

---

## 1. 仓库与版本信息

- **小组 GitHub 仓库**：`https://github.com/sp2026-team/Wanxiang`（Fork 自 `https://github.com/SLAI-wanxiang-automl/Wanxiang`）
- **指定路线**：路线 B · Agentic Workflow（`packages/energy-expert`）
- **基线 Commit（`main`）**：`065315cc5542dcdc6963332a47c5f21e691dbae8`（`Update bilingual README navigation and content`）
- **开发分支**：`feat/task1-2-pvod`

---

## 2. 硬件与软件运行环境

| 项目 | 配置详情 |
| --- | --- |
| 操作系统 | Windows 11 (`Windows-11-10.0.22631-SP0` / NT 10.0.22631) |
| 处理器 | Intel(R) Core(TM) Ultra 5 125H（纯 CPU 运行，无 GPU 依赖） |
| Python 版本 | Python `3.12.3`（独立虚拟环境 `packages/energy-expert/.venv`） |
| 外部 API / 联网权重 | **无需** LLM API Key，**无需**下载预训练大模型权重，全部实验离线可复现 |

---

## 3. 核心 Python 依赖与精确版本

为避免重型深度学习/基础模型后端在 CPU 机器上的编译与版本冲突，本实验在 `packages/energy-expert/.venv` 中安装了确定性滚动评测、统计模型、机器学习模型与绘图所需的精确核心依赖，并以可编辑模式安装仓库内置包 `eneygyexpert`：

| 依赖包 | 精确版本 | 用途说明 |
| --- | --- | --- |
| `eneygyexpert` | `0.1.0` (editable) | 仓库内置 Agentic Workflow 滚动评测框架（`packages/energy-expert`） |
| `numpy` | `2.2.6` | 数值计算 |
| `pandas` | `2.3.3` | 时间序列与表格数据处理 |
| `scipy` | `1.15.3` | 科学计算与统计工具 |
| `scikit-learn` | `1.10.0` | `AutoRidge` 等线性/正则化模型底层实现 |
| `statsforecast` | `2.1.1` | `SeasonalNaive` 等统计基线模型后端 |
| `mlforecast` | `1.1.0` | `AutoRidge`、`AutoLGBM` 等机器学习滚动预测与 `AutoMLForecast` 引擎 |
| `utilsforecast` | `0.2.17` | Nixtla 时序数据结构与评测工具 |
| `optuna` | `5.1.0` | 训练集内原生超参数搜索引擎 |
| `lightgbm` | `4.7.0` | `AutoLGBM` 梯度提升树模型后端 |
| `xgboost` | `3.5.0` | 树模型对照组后端 |
| `statsmodels` | `0.15.0` | 统计建模底层依赖 |
| `coreforecast` | `0.0.20` | `mlforecast` / `statsforecast` 底层加速核 |
| `fugue` | `0.9.9` | `statsforecast` 通用接口依赖 |
| `matplotlib` | `3.11.2` | 实验对比图与误差分析图绘制（自绘主图为 300 dpi，官方抽窗总览图 `task1_official_test_windows.png` 为 160 dpi） |
| `joblib` | `1.6.0` | 模型序列化与并行工具 |

### 一键重建虚拟环境命令

精确锁定版本清单已保存于同目录 [`requirements.txt`](requirements.txt)（对应本组实测实验环境，区别于上游仓库 `packages/energy-expert/uv.lock` 中的完整开发环境）。

**Windows PowerShell（在仓库根目录执行）：**

```powershell
Set-Location packages/energy-expert
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r ..\..\homework\task1_2\requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
Set-Location ..\..
```

**macOS / Linux（在仓库根目录执行）：**

```bash
cd packages/energy-expert
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r ../../homework/task1_2/requirements.txt
./.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
cd ../..
```

> 若环境已安装 `uv` 且希望安装上游全量开发环境（含与本实验略有差异的 `mlforecast 1.0.2` / `optuna 4.5.0` 等版本），可执行官方命令：`uv sync --locked --group dev`。

---

## 4. 数据存放位置与清洗口径

- **原始数据路径**：`packages/energy-expert/dataset/PVOD/station00.csv`（仓库自带，约 2.8 MB，28,896 行 × 15 列，采样间隔 15 分钟，时间跨度 `2018-08-15 16:00` 至 `2019-06-13 15:45`，原始时间列为 UTC 时标，日间光伏出力集中在每日约 `21:00` 至次日 `11:00`，波峰约在 `04:00`）。
- **清洗规则**：完全复用仓库自带 `examples/pvod_split_pipeline.py` 中的 `load_station()`——将 `date_time` 映射为 `ds`、`power` 映射为 `y`，按时间排序并去除 1 个重复时间戳，然后截取最后一个时间缺口（2018-12 缺口）之后的完整连续时间网格，**不插值、不伪造数据**。
- **有效连续段**：共 **15,802 行**，覆盖 `2018-12-31 01:30:00` 至 `2019-06-13 15:45:00`。
- **严格时序 60%/20%/20% 划分**（由 `train_validation_test()` 自动计算）：
  - **训练集（60%，9,481 行）**：`2018-12-31 01:30:00` – `2019-04-08 19:30:00`
  - **验证集（20%，3,160 行）**：`2019-04-08 19:45:00` – `2019-05-11 17:30:00`
  - **测试集（20%，3,161 行）**：`2019-05-11 17:45:00` – `2019-06-13 15:45:00`

---

## 5. 完整运行命令与关键参数

### 5.1 第一题：官方快速入门与 Agentic Workflow 复现

**官方原始命令（在 `packages/energy-expert` 目录下运行）**：

```bash
# 1. 合成数据快速入门验证
.venv/Scripts/python.exe examples/quickstart.py

# 2. PVOD station00 滚动评测复现（SeasonalNaive vs AutoRidge）
.venv/Scripts/python.exe examples/pvod_models_pipeline.py dataset/PVOD/station00.csv \
  --models SeasonalNaive AutoRidge --h 96 --step 96 \
  --season-length 96 --num-samples 3 --top-k 2 --plot --plot-seed 42
```

**一键封装脚本（在仓库根目录运行，自动执行上述两条官方命令并归档全部 CSV 与测试窗口对比图至 `homework/task1_2/`；自绘代表性窗口图为 300 dpi，官方 5 窗总览图为 160 dpi）**：

```powershell
# Windows PowerShell（仓库根目录）
.\packages\energy-expert\.venv\Scripts\python.exe homework/task1_2/run_task1.py
```

```bash
# macOS / Linux（仓库根目录）
./packages/energy-expert/.venv/bin/python homework/task1_2/run_task1.py
```

- **第一题关键参数**：`--h 96`（预测未来 24 小时）、`--step 96`（逐日推进 24 小时）、`--context 672`（预测输入上下文上限 7 天）、`--season-length 96`（日周期 96 点，同时作为 MASE 缩放滞后）、`--num-samples 3`（训练集内 Optuna 超参搜索试验次数）、`--top-k 2`（验证集前 2 名均进入测试集评估与集成）、`--plot-seed 42`（官方随机抽窗绘图种子）。

### 5.2 第二题：多方法多场景滚动对比与深度误差分析

```bash
# 在仓库根目录运行（同时执行 h=96 24h 天气分层场景与 h=48 12h 预测时长对照场景）
packages/energy-expert/.venv/Scripts/python.exe homework/task1_2/run_task2.py
```

- **第二题关键参数**：
  - 4 个候选模型：`SeasonalNaive`、`AutoRidge`、`AutoLGBM`、`DirectRidgeNWP`（网格搜索空间：`lags=(4, 8)`，`context_lengths=(672,)`，`alphas=(1.0, 10.0, 100.0)`，`lower_bound=0.0`，使用全部 6 个 `lmd_*` 历史气象变量与 7 个 `nwp_*` 未来预报变量），`top_k=4`，`metric="mae"`，`seasonality=96`。
  - 场景维度 A（天气条件分层，基于 `h=96, step=96` 的 32 个测试窗口）：完全基于客观实测总辐照度 `lmd_totalirrad` 划分——`Clear_Stable`（日均总辐照度 $\ge 280\text{ W/m}^2$ 且相邻两日同刻辐照度平均绝对变化 $\le 70\text{ W/m}^2$）与 `Cloudy_Volatile`（其余阴雨低辐照或跨日突变窗口）。
  - 场景维度 B（预测时长对比）：同一 60%/20%/20% 划分下对比 `h=48, step=48`（12h 半日滚动预测）与 `h=96, step=96`（24h 日前滚动预测）。

---

## 6. 随机种子与确定性说明

1. **官方绘图随机种子**：`--plot-seed 42`，用于 `plot_test_windows()` 在测试集公共窗口中无放回抽样 5 个展示窗口，结果完全固定。
2. **原生 AutoML 调参确定性**：`eneygyexpert.native_automl.AutoMLForecastWindowAdapter` 底层调用 `mlforecast.auto.AutoMLForecast`，其内部默认使用 `optuna.samplers.TPESampler(seed=0)`，因此 `AutoRidge` 与 `AutoLGBM` 在相同依赖版本与平台环境下复跑，所得 Optuna 试验参数与得分在给定数值精度内保持一致。
3. **固定/框架搜索模型确定性**：`SeasonalNaive` 为确定性规则模型；`DirectRidgeNWP` 使用 `GridTunedWindowModel` 穷举有限网格并以解析闭式解 `np.linalg.solve` 求解岭回归，全程无任何随机性。
