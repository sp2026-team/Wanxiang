# 《随机过程》期末考核作业 · 运行环境、依赖与复现说明

- **小组 GitHub 组织账号**：`sp2026-team`
- **Fork 仓库地址**：`https://github.com/sp2026-team/Wanxiang`（基线 Commit：`065315cc5542dcdc6963332a47c5f21e691dbae8`）
- **成员与分工**：
  - `@Arcuipher`（黄星宇，2452505）：第一题 Agentic Workflow 复现、第二题多方法多场景对比与误差分析、`homework/task1_2/` 代码与环境说明
  - `@rehyper`（冯涵彬，2452500）：第三题隐状态未知条件下的次日光伏功率预测自主研究、`homework/task3/solution.py` 实现、多季节验证与消融/失败分析
  - `@Clarence214`（晁健翔，2454343）：代码与实验审核合并、实验报告撰写、7 分钟课堂汇报 PPT 制作、总运行依赖说明与最终提交

---

## 一、提交目录结构

```text
homework/
├── README.md                          # 本文件：总目录索引、运行环境与复现说明
├── report/
│   ├── 随机过程期末实验报告.docx       # 实验报告（Word 源文件）
│   ├── 随机过程期末实验报告.pdf        # 实验报告（同源导出 PDF）
│   ├── 随机过程期末汇报.pptx           # 7 分钟课堂汇报 PPT
│   └── 随机过程期末汇报.pdf            # 汇报 PPT（同源导出 PDF）
├── task1_2/                           # 第一、二题（路线 B · packages/energy-expert）
│   ├── run_task1.py / run_task1.sh    # 第一题一键复现脚本
│   ├── run_task2.py                   # 第二题多方法多场景对比与误差分析脚本
│   ├── requirements.txt               # 第一、二题锁定版本依赖清单
│   ├── env_deps.md                    # 第一、二题精确环境与依赖说明
│   ├── summary.md                     # 第一、二题实验记录与分析素材
│   ├── results/                       # 原始验证/测试指标 CSV 与元数据 JSON
│   └── figures/                       # 实验对比图与误差分析图
└── task3/                             # 第三题（独立盲测接口，与 energy-expert 解耦）
    ├── run.py                         # 学生包原版评测脚本（字节级未修改）
    ├── solution.py                    # 自主预测算法（fit / predict 接口）
    ├── run_experiments.py             # 多季节滚动验证、消融、失败分析与作图脚本
    ├── requirements.txt               # 第三题锁定版本依赖清单
    ├── env_deps.md                    # 第三题环境、数据放置与随机种子说明
    ├── summary.md                     # 第三题研究方案与实验分析素材
    ├── results/                       # 7 份原始实验结果 CSV
    └── figures/                       # 4 张 300 dpi 实验图表
```

---

## 二、数据存放位置

| 对应题目 | 数据文件 | 存放位置 | 说明 |
| --- | --- | --- | --- |
| 第一、二题 | `station00.csv` | `packages/energy-expert/dataset/PVOD/station00.csv` | 仓库自带（28,896 行，清洗连续段 15,802 行，15 分钟间隔） |
| 第三题 | `train.csv` | `homework/task3/train.csv` | 从课程学生包 `Wanxiang_PV_Student.zip` 解压后放入（未提交至公开仓库，已在 `.gitignore` 排除） |

---

## 三、运行环境、核心依赖与复现命令

全部代码均支持离线纯 CPU 运行，不依赖 LLM API Key 或在线模型权重。

### 1. 第一、二题（PVOD 滚动评测与多场景对比）

- **实测环境**：Windows 11，Python `3.12.3`（独立虚拟环境 `packages/energy-expert/.venv`）。
- **锁定依赖清单**：见 `homework/task1_2/requirements.txt`（区别于上游完整开发环境 `packages/energy-expert/uv.lock`，仅安装本实验实测版本并可编辑安装内置包 `eneygyexpert==0.1.0`）。

**Windows PowerShell（从仓库根目录执行）：**

```powershell
# 1. 创建环境并安装锁定依赖
Set-Location packages/energy-expert
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r ..\..\homework\task1_2\requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-build-isolation --no-deps -e .
Set-Location ..\..

# 2. 回到仓库根目录运行第一、二题
.\packages\energy-expert\.venv\Scripts\python.exe homework/task1_2/run_task1.py
.\packages\energy-expert\.venv\Scripts\python.exe homework/task1_2/run_task2.py
```

**macOS / Linux（从仓库根目录执行）：**

```bash
# 1. 创建环境并安装锁定依赖
cd packages/energy-expert
python3 -m venv .venv
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r ../../homework/task1_2/requirements.txt
./.venv/bin/python -m pip install --no-build-isolation --no-deps -e .
cd ../..

# 2. 回到仓库根目录运行第一、二题
./packages/energy-expert/.venv/bin/python homework/task1_2/run_task1.py
./packages/energy-expert/.venv/bin/python homework/task1_2/run_task2.py
```

### 2. 第三题（隐状态未知条件下的次日功率预测）

- **推荐环境与锁定依赖**：Python `3.11` 或 `3.12`（亦已在 macOS arm64 Python `3.9.6` 上验证），使用 `homework/task3/requirements.txt` 安装锁定版本：`numpy==2.0.2`、`pandas==2.3.3`、`scipy==1.13.1`、`scikit-learn==1.6.1`；扩展绘图脚本 `run_experiments.py` 另需 `matplotlib==3.9.4`。
- **Python 3.13 实测说明**：`numpy==2.0.2` 与 `scipy==1.13.1` 无 Python 3.13 预编译 wheel；若使用 Python `3.13`，可安装较新版本依赖（已在 Python `3.13.18` + `numpy 2.5.5` + `pandas 3.1.2` + `scipy 1.18.1` + `scikit-learn 1.10.0` 上离线复测通过，结果一致）。
- **前置步骤**：将学生包中的 `train.csv` 复制到 `homework/task3/train.csv`。`run.py` 使用相对路径读取 `train.csv`，运行前须切换到 `homework/task3` 目录。

**Windows PowerShell（从仓库根目录执行）：**

```powershell
# 1. 创建独立虚拟环境并安装依赖
python -m venv .venv_task3
.\.venv_task3\Scripts\python.exe -m pip install -r homework/task3/requirements.txt

# 2. 进入 homework/task3 运行本地验证与全套扩展实验
Set-Location homework/task3
& ..\..\.venv_task3\Scripts\python.exe run.py
& ..\..\.venv_task3\Scripts\python.exe run_experiments.py
Set-Location ..\..
```

**macOS / Linux（从仓库根目录执行）：**

```bash
# 1. 创建独立虚拟环境并安装依赖
python3 -m venv .venv_task3
./.venv_task3/bin/python -m pip install -r homework/task3/requirements.txt

# 2. 进入 homework/task3 运行本地验证与全套扩展实验
cd homework/task3
../../.venv_task3/bin/python run.py
../../.venv_task3/bin/python run_experiments.py
cd ../..
```

**教师端正式盲测接口说明**（普通复现无需执行；`run.py` 未做任何修改）：

```bash
# 在 homework/task3 目录下，将 ./blind_example 替换为包含 history.csv 与 forecast.csv 的目录
python run.py ./blind_example ./output_predictions.csv
```

---

## 四、随机种子汇总

| 模块 | 随机种子设置 | 作用范围 |
| --- | --- | --- |
| 第一题绘图抽窗 | `--plot-seed 42`（`PLOT_SEED = 42`） | `plot_test_windows()` 随机抽样 5 个测试窗口 |
| 第一、二题原生 AutoML | `optuna.samplers.TPESampler(seed=0)`（`mlforecast` 默认） | `AutoRidge`、`AutoLGBM` 训练集内超参搜索（`num_samples=3`） |
| 第二题 `DirectRidgeNWP` | 无随机性 | 有限网格枚举 + 岭回归闭式解 |
| 第三题 `solution.py` | `RANDOM_SEED = 42` | HMM `KMeans(n_clusters=3, n_init=20, random_state=42)` 与 NWP `LogisticRegression(max_iter=500, random_state=42)`；其余优化与二分求解均为确定性算法 |
