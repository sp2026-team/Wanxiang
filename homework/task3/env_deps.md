# 第三题运行环境、依赖与复现说明

本文档说明 `homework/task3/` 下第三题预测程序（`solution.py`）及多季节验证/消融/画图脚本（`run_experiments.py`）的离线运行环境、依赖版本、数据存放路径、运行命令与随机种子。第三题与 `packages/energy-expert` 完全解耦，仅需轻量级标准科学计算库即可完全离线运行。

---

## 1. 运行环境与依赖版本

- **实测操作系统**：macOS (arm64 / Apple Silicon)
- **推荐 Python 版本**：Python `3.11` 或 `3.12` 配合同目录固定版本清单 [`requirements.txt`](requirements.txt)（同时已在 Python `3.9.6` 上离线复现通过）
- **Python 3.13 说明**：`numpy==2.0.2` 与 `scipy==1.13.1` 未提供 `cp313` 预编译 wheel；在 Python `3.13` 环境下应安装对应新版依赖（已在 Python `3.13.18` + `numpy 2.5.5` + `pandas 3.1.2` + `scipy 1.18.1` + `scikit-learn 1.10.0` 上离线复测通过，结果一致）
- **核心运行依赖（`run.py` + `solution.py` 盲测与本地验证必需）**：
  - `numpy == 2.0.2`
  - `pandas == 2.3.3`
  - `scipy == 1.13.1`
  - `scikit-learn == 1.6.1`
- **扩展实验绘图依赖（仅 `run_experiments.py` 生成 300 dpi 图表需要）**：
  - `matplotlib == 3.9.4`

完整清单见同目录 [`requirements.txt`](requirements.txt)。建议使用独立虚拟环境安装：

```powershell
# Windows PowerShell（仓库根目录）
python -m venv .venv_task3
.\.venv_task3\Scripts\python.exe -m pip install -r homework/task3/requirements.txt
```

```bash
# macOS / Linux（仓库根目录）
python3 -m venv .venv_task3
./.venv_task3/bin/python -m pip install -r homework/task3/requirements.txt
```

---

## 2. 数据存放说明

- **数据来源**：课程下发学生包 `Wanxiang_PV_Student.zip` 中的 `train.csv`（105,120 行，包含 A、B、C 三站 2025 年全年 15 分钟粒度数据）。
- **存放路径**：将 `train.csv` 放置于 **`homework/task3/train.csv`**（与未修改的原版 `run.py` 及 `solution.py` 位于同一目录下）。
- 为保持公开仓库轻量化，`train.csv` 已在 `homework/task3/.gitignore` 中忽略，未提交至 Git 仓库；复现前请从学生包解压并放置至上述路径。

---

## 3. 随机种子与确定性说明

`solution.py` 中所有涉及随机初始化的步骤均已显式固定随机种子：

- **全局随机种子**：`RANDOM_SEED = 42`（常量定义于 `solution.py` 顶部）
  - 用于无监督高斯 HMM 参数初始化的 `KMeans(n_clusters=3, n_init=20, random_state=42)`；
  - 用于 NWP 判别式似然比分类器的 `LogisticRegression(max_iter=500, random_state=42)`（默认 L2 正则强度 1.0，已在 `scikit-learn` 1.6.1 与 1.10.0 实测通过；含固定训练集 HMM 后的 4 折时间块交叉校准以选定似然缩放系数 $\tau$）。
- 其余步骤（晴空几何优化、三参数物理曲线 L1 拟合、Baum-Welch EM、前向滤波、Huber 日内回归、混合高斯后验中位数二分求解）均为确定性算法。相同环境下重复运行 `run.py` 结果在浮点精度内一致。

---

## 4. 运行与复现命令

### 4.1 学生包官方本地验证（使用未修改的原版 `run.py`）

```bash
cd homework/task3
python run.py
```

**预期输出（完全离线，单次耗时约 2.7 秒）**：

```text
SeasonalNaive validation nMAE = 2.4727%
solution validation nMAE = 1.3970%
```

### 4.2 教师端正式盲测接口自测（CLI 模式，普通复现无需执行）

原版 `run.py` 未做任何修改，支持正式盲测命令行调用：

```bash
cd homework/task3
python run.py ./blind_example ./output_predictions.csv
```

其中 `./blind_example` 替换为包含 `history.csv` 与 `forecast.csv`（按 `case_id` 分组）的盲测目录。

### 4.3 多季节滚动验证、消融实验、失败分析与高清图复现

```bash
cd homework/task3
python run_experiments.py
```

运行后（耗时约 22 秒）将在 `homework/task3/results/` 生成 7 份实验结果 CSV，在 `homework/task3/figures/` 生成 4 张 300 dpi PNG 图表。

---

## 5. 盲测合规与防泄漏自查清单

- [x] `homework/task3/run.py` 与学生包原版字节级完全一致，未做任何修改。
- [x] `solution.py` 内部**从不读取** `train.csv` 或任何外部文件，仅使用 `fit(train)` 与 `predict(models, history, forecast)` 传入的 DataFrame。
- [x] `predict()` 不访问 `forecast` 中的任何实测列（仅使用 `site`、`time`、`capacity_mw`、`nwp_ghi`、`nwp_temp`），且不修改 `models` 状态、不在样本间共享任何测试信息。
- [x] 输出严格为形状 `(96,)`、全为有限浮点数、非负且不超过 `capacity_mw` 的功率预测（MW），并严格保持 `forecast` 原始行顺序。
- [x] 全流程完全离线执行，无任何网络请求或外部 API 调用。
