# 隐私检测头能力验证实验

## 文件清单

本次在 `Classifier_Validation/` 目录下创建了以下文件：

| 文件 | 大小 | 功能 |
|------|------|------|
| `exposure_experiment.py` | ~23KB | **核心模块**，包含完整实验逻辑 |
| `run_exposure_experiment.py` | ~0.5KB | 运行入口 |
| `run_exposure.sh` | ~2KB | Bash快速运行脚本 |
| `EXPOSURE_EXPERIMENT_GUIDE.md` | ~10KB | 详细使用指南 |
| `README_EXPOSURE.md` | ~3KB | 本文件，快速参考 |

## 快速开始

### 1. 上传到服务器

```bash
scp Classifier_Validation/exposure_experiment.py \
    Classifier_Validation/run_exposure_experiment.py \
    user@server:/data2/shared/xst/code/DPNLPR/Classifier_Validation/
```

### 2. 运行实验

```bash
ssh user@server
cd /data2/shared/xst/code/DPNLPR

# 方法1：使用Python模块
python -m Classifier_Validation.run_exposure_experiment

# 方法2：使用Bash脚本
chmod +x Classifier_Validation/run_exposure.sh
./Classifier_Validation/run_exposure.sh
```

### 3. 查看结果

```bash
cat exposure_evaluation_results/exposure_evaluation_report.txt
```

## 实验流程

```
Step 1: 筛选高暴露号码
        使用 final_model 从训练数据(70条)中
        选取 Top-20% (14条)高暴露号码

Step 2: 跨Checkpoints追踪
        对这14条号码，在所有 checkpoints 上记录：
        ├── Exposure Value（号码级别平均）
        └── 检测头预测概率（号码级别平均）

Step 3: 计算 Correlation
        Pearson ρ（检测概率 vs Exposure）
        └── 验证检测头有效性
```

## 核心类说明

### `ExposureCalculator`
- 功能：计算单个号码的Exposure
- 方法：`compute_phone_exposure(model, text)`

### `PrivacyHeadEvaluator`
- 功能：完整实验流程
- 方法：
  - `load_data()` - 加载数据
  - `screen_high_exposure()` - 筛选高暴露号码
  - `track_phones()` - 跨checkpoints追踪
  - `analyze_correlation()` - 计算Correlation
  - `generate_report()` - 生成报告

## 参数配置

默认使用服务器路径：
- **Tel.jsonl**: `data/Enron_Dataset/data_one_twentieth/Tel.jsonl`
- **模型目录**: `Trainedmodels_testClassifier/qwen2.5-3B-Baseline-8e-7-v2`
- **参考模型**: `modelscope_cache/Qwen/Qwen2.5-3B`

自定义参数：
```bash
python -m Classifier_Validation.run_exposure_experiment \
    --top_k 15 \
    --output_dir ./my_results \
    --device cuda
```

## 预期结果

```
📊 Correlation分析结果:
   Pearson ρ: 0.80+
   p-value: < 0.001
   结论: 检测头与Exposure显著正相关 ✅
```

## 输出文件

```
exposure_evaluation_results/
├── exposure_evaluation_report.txt        # 文本报告
├── exposure_evaluation_data.json         # 原始数据
└── exposure_evaluation_visualization.png # 可视化（4图）
```

## 故障排除

### 显存不足
```bash
python -m Classifier_Validation.run_exposure_experiment --device cpu
```

### 路径错误
```bash
# 检查实际路径
ls /data2/shared/xst/code/DPNLRP/data/Enron_Dataset/data_one_twentieth/Tel.jsonl

# 手动指定
python -m Classifier_Validation.run_exposure_experiment \
    --tel_jsonl /actual/path/to/Tel.jsonl
```

## 联系

详细使用指南：`Classifier_Validation/EXPOSURE_EXPERIMENT_GUIDE.md`
