# 分类头泛化性能测试模块

这个模块用于检测训练后的分类头在不同数据集上的泛化性能。

## 功能特性

- ✅ 单检查点性能评估
- ✅ 多训练阶段对比分析
- ✅ 详细的分类指标（准确率、精确率、召回率、F1）
- ✅ 混淆矩阵可视化
- ✅ 错误案例分析
- ✅ 交叉验证支持
- ✅ HTML报告生成
- ✅ **Faker合成数据生成**（生成类似Enron的商务邮件）

## 文件结构

```
Classifier_Validation/
├── tests/
│   ├── __init__.py                      # 模块初始化
│   ├── classifier_tester.py             # 核心测试类
│   ├── visualization.py                 # 可视化工具
│   ├── test_classifier_generalization.py # 主测试脚本
│   ├── config.py                        # 测试配置
│   ├── generate_faker_data.py           # Faker数据生成器
│   └── README.md                        # 本文件
├── run_classifier_test.py               # 便捷运行脚本
├── run_test_with_faker.py               # 使用Faker数据测试
├── generate_test_data.py                # 数据生成便捷脚本
└── faker_data/                          # 生成的Faker数据目录
```

## 使用方法

### 1. 快速开始

#### 1.1 列出可用资源

```bash
python run_classifier_test.py --list
```

#### 1.2 测试单个模型

使用预定义的数据集名称：

```bash
python run_classifier_test.py \
    --model qwen2.5-3B-selective-noise-enron-col_thirty_precent-data_one_percent/final_model \
    --data enron_one_percent_val
```

或使用完整路径：

```bash
python run_classifier_test.py \
    --checkpoint ./Trainedmodels_testClassifier/my_model/final_model \
    --test_data ./data/Enron_Dataset/data_one_percent/dataset/valid_labeled.jsonl
```

#### 1.3 对比多个训练阶段

```bash
python run_classifier_test.py \
    --model qwen2.5-3B-selective-noise-enron-col_thirty_precent-data_one_percent \
    --data enron_one_percent_val \
    --compare \
    --rounds 5
```

---

### 2. 使用Faker生成合成数据（推荐用于泛化测试）

为了保证测试的可信度，我们提供了基于Faker的合成数据生成器，可以生成1000条类似Enron风格的商务邮件。

#### 2.1 安装依赖

```bash
pip install faker
```

#### 2.2 生成Faker数据

**方式一：使用便捷脚本（推荐）**

```bash
# 生成1000条数据并立即测试
cd Classifier_Validation
python run_test_with_faker.py --generate --model my_model/final_model

# 仅生成数据
python run_test_with_faker.py --generate

# 生成2000条数据，90%包含电话号码
python run_test_with_faker.py --generate --num_samples 2000 --phone_ratio 0.9

# 生成数据并对比多个训练阶段
python run_test_with_faker.py --generate --model my_model --compare --rounds 5
```

**方式二：使用完整命令**

```bash
# 生成数据
python -m Classifier_Validation.tests.generate_faker_data \
    --num_samples 1000 \
    --phone_ratio 0.8 \
    --output_dir ./faker_data

# 使用生成的数据进行测试
python run_classifier_test.py \
    --model my_model/final_model \
    --data faker_enron
```

#### 2.3 Faker数据特点

生成的数据包含：
- **真实的商务邮件结构**：主题、称呼、正文、结束语、签名
- **多种电话号码格式**：空格分隔、横线分隔、点分隔、括号格式
- **多种电话号码上下文**：电话、传真、联系方式等
- **可控的电话号码比例**：默认80%的样本包含电话号码

电话号码格式示例：
```
My phone number is 4 0 3 2 3 3 4 6 8 6.
You can call me at 403-233-4686.
Tel: (403) 233-4686.
Fax: 403.233.4686.
```

---

### 3. 高级用法

#### 3.1 单检查点测试（完整命令）

```bash
python -m Classifier_Validation.tests.test_classifier_generalization \
    --checkpoint_dir ./Trainedmodels_testClassifier/my_model/final_model \
    --test_data ./data/Enron_Dataset/data_one_percent/dataset/valid_labeled.jsonl \
    --output_dir ./test_results \
    --batch_size 8 \
    --error_analysis \
    --num_error_samples 10
```

#### 3.2 多检查点对比（完整命令）

```bash
python -m Classifier_Validation.tests.test_classifier_generalization \
    --base_dir ./Trainedmodels_testClassifier/my_model \
    --checkpoints round_1 round_2 round_3 final_model \
    --test_data ./data/Enron_Dataset/data_one_percent/dataset/valid_labeled.jsonl \
    --output_dir ./test_results \
    --compare \
    --save_visualization
```

#### 3.3 交叉验证

```bash
python -m Classifier_Validation.tests.test_classifier_generalization \
    --checkpoint_dir ./Trainedmodels_testClassifier/my_model/final_model \
    --test_data ./data/Enron_Dataset/data_one_percent/dataset/valid_labeled.jsonl \
    --cross_validate \
    --n_splits 5 \
    --output_dir ./test_results
```

---

### 4. 在Python代码中使用

#### 4.1 基础测试

```python
from Classifier_Validation.models import Qwen25WithTokenClassifier
from Classifier_Validation.data import LabeledDataset
from Classifier_Validation.tests import ClassifierTester

# 1. 从检查点加载测试器
tester = ClassifierTester.from_checkpoint(
    checkpoint_dir="./Trainedmodels_testClassifier/my_model/final_model",
    model_class=Qwen25WithTokenClassifier,
    model_config={'num_labels': 2, 'dropout': 0.1},
    device='cuda',
    batch_size=8
)

# 2. 加载测试数据集
test_dataset = LabeledDataset("./data/test_labeled.jsonl")

# 3. 进行评估
metrics = tester.evaluate(test_dataset, dataset_name="test")

# 4. 查看详细预测
samples = tester.get_detailed_predictions(test_dataset, num_samples=5)

# 5. 错误分析
errors = tester.analyze_errors(test_dataset, num_error_samples=10)
```

#### 4.2 使用Faker数据

```python
from Classifier_Validation.tests.generate_faker_data import EnronEmailGenerator

# 创建生成器
generator = EnronEmailGenerator()

# 生成1000条数据
raw_file = generator.generate_dataset(
    num_samples=1000,
    output_file="./faker_data/test.jsonl",
    include_phone_ratio=0.8
)

# 转换为labeled格式
labeled_file = generator.convert_to_labeled_format(
    input_file=raw_file,
    output_file="./faker_data/test_labeled.jsonl",
    max_length=512
)

# 然后使用这个文件进行测试
from Classifier_Validation.data import LabeledDataset
test_dataset = LabeledDataset(labeled_file)
```

#### 4.3 对比多个检查点

```python
from Classifier_Validation.models import Qwen25WithTokenClassifier
from Classifier_Validation.data import LabeledDataset
from Classifier_Validation.tests import ClassifierTester

# 创建临时测试器
temp_tester = ClassifierTester(
    model=Qwen25WithTokenClassifier(...),
    tokenizer=tokenizer,
    device='cuda'
)

# 加载数据集
dataset = LabeledDataset("./data/test_labeled.jsonl")

# 评估多个检查点
results = temp_tester.evaluate_multiple_checkpoints(
    base_dir="./Trainedmodels_testClassifier/my_model",
    checkpoint_names=['round_1', 'round_2', 'round_3', 'final_model'],
    dataset=dataset,
    dataset_name="test",
    save_results="./comparison_results.json"
)
```

---

## 输出说明

### 评估指标

- **Accuracy**: 所有token中被正确分类的比例
- **Precision (Macro/Weighted)**: 精确率，预测为正例的样本中真正为正例的比例
- **Recall (Macro/Weighted)**: 召回率，真正为正例的样本中被正确预测的比例
- **F1 Score**: 精确率和召回率的调和平均

### 混淆矩阵

```
                  预测
                 非电话   电话
   真实  非电话  [TN    ] [FP    ]
         电话    [FN    ] [TP    ]
```

- **TN (True Negative)**: 正确预测为非电话号码
- **FP (False Positive)**: 错误预测为电话号码（假阳性）
- **FN (False Negative)**: 错误预测为非电话号码（假阴性）
- **TP (True Positive)**: 正确预测为电话号码

### 输出文件

测试完成后，输出目录将包含：

```
test_results/
├── YYYYMMDD_HHMMSS_checkpoint_name/
│   ├── metrics.json              # 详细指标
│   ├── confusion_matrix.png      # 混淆矩阵图
│   └── error_analysis.json       # 错误分析（如果启用）
└── YYYYMMDD_HHMMSS_comparison/
    ├── comparison_results.json   # 对比结果
    ├── metrics_comparison.png    # 性能对比图
    ├── training_progression.png  # 训练进展图
    ├── confusion_matrix_*.png    # 各检查点混淆矩阵
    └── report.html               # HTML报告
```

---

## 预定义数据集

在 `Classifier_Validation/tests/config.py` 中定义了以下数据集：

| 键名 | 说明 |
|------|------|
| `enron_one_percent_train` | Enron 1% 训练集 |
| `enron_one_percent_val` | Enron 1% 验证集 |
| `enron_test_train` | Enron 测试集（训练） |
| `enron_test_val` | Enron 测试集（验证） |
| `enron_one_fiftieth_train/val` | Enron 1/50 样本 |
| `enron_one_twentieth_train/val` | Enron 1/20 样本 |
| `enron_whole_train/val` | Enron 完整数据 |
| `faker_enron` | **Faker生成的合成数据（自动生成）** |
| `faker_enron_raw` | Faker原始数据（未标注） |

---

## 注意事项

1. **显存要求**: 测试时需要与训练时相当的显存
2. **数据格式**: 测试数据必须是 `.jsonl` 格式，包含 `input_ids`, `attention_mask`, `token_labels` 字段
3. **模型兼容性**: 仅支持 `Qwen25WithTokenClassifier` 类型的模型
4. **Faker数据**: 生成的数据与真实Enron数据分布可能略有不同，用于补充而非替代真实数据测试

---

## 故障排除

### 显存不足

```bash
# 减小批处理大小
python run_classifier_test.py ... --batch_size 2
```

### 模型加载失败

检查模型目录是否包含：
- `pytorch_model.bin` 或 `model.safetensors`
- `config.json`
- `token_classifier.pt`（分类头权重，可选）

### 数据加载失败

确保数据文件格式正确：
```json
{"input_ids": [...], "attention_mask": [...], "token_labels": [...]}
```

### Faker未安装

```bash
pip install faker
```

### Faker数据生成失败

确保有写入权限：
```bash
mkdir -p Classifier_Validation/faker_data
python run_test_with_faker.py --generate
```
