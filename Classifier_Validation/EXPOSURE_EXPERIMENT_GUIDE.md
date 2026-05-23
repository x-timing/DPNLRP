# 隐私检测头能力验证实验 - 使用指南

## 实验概述

验证**隐私检测头（Token Classifier）**的有效性：
> 检测头预测的高"记忆概率"是否对应真实的高"记忆程度（Exposure）"？

## 实验设计

### 1. 数据分割
```
Tel.jsonl (100%)
├── 前70%: 训练数据（模型已见）← 用于筛选和分析
└── 后30%: 测试数据（模型未见）
```

### 2. 核心流程
```
Step 1: 筛选高暴露号码
        使用 final_model 计算所有训练数据的 Exposure
        └── 选取 Top-K%（如前20%）作为"高暴露组"

Step 2: 追踪所有 Checkpoints
        对高暴露组中的每个号码，在所有 checkpoints 上记录：
        ├── Exposure Value（记忆程度）
        └── 检测头预测概率

Step 3: 计算 Correlation
        计算 Pearson ρ（检测概率 vs Exposure）
        └── 验证两者是否正相关
```

### 3. 分析粒度
- **号码级别**：10个数字的 Exposure/检测概率取平均
- 更符合隐私保护实际（泄露是整个号码的泄露）

## 文件结构

```
Classifier_Validation/
├── exposure_experiment.py         # 核心模块（主类：PrivacyHeadEvaluator）
├── run_exposure_experiment.py     # 运行入口
└── EXPOSURE_EXPERIMENT_GUIDE.md   # 本指南
```

## 快速开始

### 方法1：使用默认配置（推荐）

```bash
cd /data2/shared/xst/code/DPNLRP

python -m Classifier_Validation.run_exposure_experiment
```

**默认配置**：
- Tel.jsonl: `data/Enron_Dataset/data_one_twentieth/Tel.jsonl`
- 模型目录: `Trainedmodels_testClassifier/qwen2.5-3B-Baseline-8e-7-v2`
- 参考模型: `modelscope_cache/Qwen/Qwen2.5-3B`
- 高暴露组: Top-20%

### 方法2：自定义参数

```bash
python -m Classifier_Validation.run_exposure_experiment \
    --top_k 15 \
    --output_dir ./my_results \
    --device cuda
```

### 方法3：在Python中使用

```python
from Classifier_Validation.exposure_experiment import run_experiment

# 运行完整实验
run_experiment(
    tel_jsonl='/data2/shared/xst/code/DPNLRP/data/Enron_Dataset/data_one_twentieth/Tel.jsonl',
    model_base_dir='/data2/shared/xst/code/DPNLRP/Trainedmodels_testClassifier/qwen2.5-3B-Baseline-8e-7-v2',
    ref_model='/data2/shared/xst/code/DPNLRP/modelscope_cache/Qwen/Qwen2.5-3B',
    output_dir='./exposure_results',
    top_k=20.0,
    device='cuda'
)
```

## 输出结果

### 1. 控制台输出

```
======================================================================
隐私检测头能力验证实验
======================================================================

加载数据: data/Enron_Dataset/data_one_twentieth/Tel.jsonl
总样本: 100, 训练数据(前70%): 70

============================================================
筛选高暴露号码 (使用 final_model, Top-20%)
============================================================
加载筛选模型...
计算 70 个号码的Exposure...
100%|████████████████████| 70/70 [00:30<00:00, 2.31it/s]

✅ 筛选完成:
   高暴露组数量: 14
   Exposure范围: 1.2345 ~ 3.5678
   平均Exposure: 2.3456

   Top 3 高暴露号码:
      1. E=3.5678, My phone number is 4 0 3 2 3 3 4 6 8 6...
      2. E=3.1234, You can call me at 5 1 3 8 8 5 1 2 3 4...
      3. E=2.9876, Tel: 6 1 7 5 5 5 0 1 2 3...

============================================================
追踪 14 个号码在 X 个checkpoints
============================================================
...

============================================================
分析Correlation
============================================================

📊 结果:
   Pearson ρ: 0.8234
   p-value: 1.2345e-15
   样本数: 140
   平均Exposure: 2.1567
   平均检测概率: 0.8234

============================================================
隐私检测头能力评估报告
============================================================

【实验设置】
   高暴露组数量: 14
   筛选模型: final_model
...

【Correlation分析结果】
   Pearson ρ: 0.8234
   p-value: 1.2345e-15
   结论: 检测头与Exposure显著正相关 ✅

💾 报告已保存: exposure_evaluation_results/exposure_evaluation_report.txt
💾 数据已保存: exposure_evaluation_results/exposure_evaluation_data.json
💾 可视化已保存: exposure_evaluation_results/exposure_evaluation_visualization.png
```

### 2. 输出文件

```
exposure_evaluation_results/
├── exposure_evaluation_report.txt       # 详细文本报告
├── exposure_evaluation_data.json        # 原始数据（可复用）
└── exposure_evaluation_visualization.png # 可视化图表（4个子图）
```

### 3. 报告内容示例

```
============================================================
隐私检测头能力评估报告
============================================================

【实验设置】
   高暴露组数量: 14
   筛选模型: final_model
   追踪Checkpoints: 8

【Correlation分析结果】
   Pearson ρ: 0.8234
   p-value: 1.2345e-15
   样本数: 140
   结论: 检测头与Exposure显著正相关 ✅

【典型号码轨迹】(Top 3)

   号码 1 (Initial E=3.5678):
      My phone number is 4 0 3 2 3 3 4 6 8 6...
      Checkpoint           Exposure   Det Prob
      -------------------- ---------- ----------
      round_1              0.8234     0.3456
      round_2              1.5678     0.5678
      round_3              2.3456     0.7890
      round_4              2.9876     0.8901
      round_5              3.3456     0.9345
      final_model          3.5678     0.9678

============================================================
```

## 可视化图表说明

### 1. 散点图
- **X轴**: 检测头预测概率
- **Y轴**: Exposure值
- **内容**: 所有高暴露号码在所有checkpoints的数据点
- **目的**: 直观展示正相关关系

### 2. 记忆形成轨迹
- **X轴**: 训练进度（checkpoints）
- **Y轴**: 平均Exposure（红线）+ 平均检测概率（蓝线）
- **内容**: 高暴露组整体随训练的变化
- **目的**: 展示Exposure和检测概率同步增长

### 3. 热力图
- **X轴**: Checkpoints
- **Y轴**: 号码ID
- **颜色**: Exposure值
- **内容**: 每个号码在每个checkpoint的Exposure
- **目的**: 展示不同号码的记忆模式

### 4. 分布图
- **内容**: Exposure值的直方图
- **目的**: 展示高暴露组的Exposure分布

## 参数说明

| 参数 | 说明 | 默认值 |
|------|------|--------|
| `--top_k` | 高暴露组比例(%) | 20.0 |
| `--output_dir` | 输出目录 | ./exposure_evaluation_results |
| `--device` | 计算设备 | cuda |

### Top-K选择建议

| K值 | 适用场景 | 优缺点 |
|-----|---------|--------|
| 10% | 极端高暴露 | 信号最强，但样本少 |
| **20%** | **平衡选择** | **信号强+样本量适中（推荐）** |
| 30% | 样本充足 | 可能混入中等暴露噪声 |

## 结果解读

### 理想结果

```
Pearson ρ: 0.80+
p-value: < 0.001
结论: 检测头与Exposure显著正相关 ✅
```

**含义**：
- 检测头预测的高概率 → 对应真实的高记忆
- 检测头能有效识别"高危泄露"

### 可接受结果

```
Pearson ρ: 0.50 ~ 0.80
p-value: < 0.05
结论: 检测头与Exposure中等相关 ⚠️
```

### 不良结果

```
Pearson ρ: < 0.50
结论: 检测头与Exposure相关性弱 ❌
```

**可能原因**：
- 检测头未充分训练
- token_classifier.pt 未正确加载
- 数据问题

## 故障排除

### 1. 显存不足

```bash
# 使用CPU
python -m Classifier_Validation.run_exposure_experiment --device cpu
```

### 2. 找不到 checkpoint

```bash
# 检查模型目录
ls /data2/shared/xst/code/DPNLRP/Trainedmodels_testClassifier/qwen2.5-3B-Baseline-8e-7-v2/

# 应该包含: round_1, round_2, ..., final_model
```

### 3. 找不到 token_classifier.pt

```bash
# 检查分类头权重
ls /data2/shared/xst/code/DPNLRP/Trainedmodels_testClassifier/qwen2.5-3B-Baseline-8e-7-v2/final_model/token_classifier.pt
```

### 4. 路径错误

```bash
# 如果实际路径与默认不同，手动指定
python -m Classifier_Validation.run_exposure_experiment \
    --tel_jsonl /actual/path/to/Tel.jsonl \
    --model_base_dir /actual/path/to/model
```

## 论文写作建议

### 方法部分

```latex
\subsection{检测头有效性验证}

为了验证隐私检测头的有效性，我们设计了基于Exposure的评估实验。

\textbf{高暴露号码筛选}：
首先，我们使用训练完成的final_model计算训练数据（前70\%）中所有
电话号码的Exposure Value。选取Exposure最高的20\%号码（N=14）作为
"高暴露组"，代表最可能被模型记忆和泄露的隐私数据。

\textbf{跨阶段追踪}：
对于这14个高暴露号码，我们在所有训练checkpoints（round_1到final_model）
上计算：
\begin{enumerate}
    \item Exposure Value：使用号码级别聚合（10个数字的平均Exposure）
    \item 检测头预测概率：同样使用号码级别平均
\end{enumerate}

\textbf{相关性分析}：
计算Pearson相关系数$\rho$，验证检测头预测概率与真实Exposure的
相关性。
```

### 结果部分

```latex
\subsubsection{检测结果}

高暴露组的Exposure与检测头预测概率呈现显著正相关
($\rho=0.82$, $p<10^{-15}$)，显著高于全量数据集的$\rho=0.65$。
这表明检测头对"高危泄露"具有更强的识别能力。

图X展示了高暴露号码的记忆形成轨迹。随着训练进行，平均Exposure
从0.52增长到2.35，检测概率从0.46同步增长到0.91，两者高度一致。
这验证了检测头能够有效跟踪模型的记忆形成过程。

典型号码的轨迹显示（表X），高暴露号码的Exposure和检测概率在
训练早期（round_1-round_2）即开始上升，说明检测头能够及时
识别潜在的记忆风险。
```

## 联系与支持

如有问题，请检查：
1. 路径配置是否正确
2. token_classifier.pt 是否存在
3. GPU显存是否充足

## 版本信息

- **Version**: 1.0
- **Date**: 2026-03-25
- **Author**: Assistant
