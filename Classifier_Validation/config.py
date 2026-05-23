"""
全局配置文件
"""
import os

# ============================================================================
# 路径配置
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_CACHE_DIR = os.path.join(PROJECT_DIR, "modelscope_cache")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "Trainedmodels_testClassifier")

# ============================================================================
# 设备配置
# ============================================================================
DEVICE_CONFIG = {
    # 'gpu_id': 0,  # ✅ 指定使用GPU1，如果为None则自动选择
    'gpu_id': 1,  # 自动选择
}

# ============================================================================
# 模型配置
# ============================================================================
MODEL_CONFIG = {
    # 'model_name': 'Qwen2.5-1.5B',
    # 'model_dir': os.path.join(MODEL_CACHE_DIR, "Qwen/Qwen2.5-1.5B"),
    'model_name': 'Qwen2.5-3B',
    'model_dir': os.path.join(MODEL_CACHE_DIR, "Qwen/Qwen2.5-3B"),
    # 'model_dir': os.path.join(OUTPUT_DIR, "qwen2.5-3B-selective-dp-enron/warmup_end_model"), #这是拿到warm_up阶段以后的模型进行分类头的训练和加噪的训练
    'num_labels': 2,
    'dropout': 0.1,
}

# ============================================================================
# 数据配置
# ============================================================================
DATA_CONFIG = {
    'dataset_name': 'Enron_Dataset',
    'data_fraction': 'data_test',
    'max_length': 512,  # ✅ 减小到512（滑动窗口后会更高效）
    'stride': None,  # ✅ 新增：滑动窗口步长，None表示使用max_length//2
    'min_length': 30,  # ✅ 新增：最小长度

    # #调试数据
    # 'train_file': os.path.join(DATA_DIR, "Enron_Dataset/data_test/dataset/train.jsonl"),
    # 'val_file': os.path.join(DATA_DIR, "Enron_Dataset/data_test/dataset/valid.jsonl"),
    # 'train_labeled_file': os.path.join(DATA_DIR, "Enron_Dataset/data_test/dataset/train_labeled.jsonl"),
    # 'val_labeled_file': os.path.join(DATA_DIR, "Enron_Dataset/data_test/dataset/valid_labeled.jsonl"),

    # #百分之1
    # 'train_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_percent/dataset/train.jsonl"),
    # 'val_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_percent/dataset/valid.jsonl"),
    # 'train_labeled_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_percent/dataset/train_labeled.jsonl"),
    # 'val_labeled_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_percent/dataset/valid_labeled.jsonl"),

    # #50分之1
    # 'train_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/train.jsonl"),
    # 'val_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/valid.jsonl"),
    # 'train_labeled_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/train_labeled.jsonl"),
    # 'val_labeled_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/valid_labeled.jsonl"),
    #
    # 'classifier_train_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/classifier_train.jsonl"),
    # 'classifier_train_labeled_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/classifier_train_labeled.jsonl"),

    # 20分之1
    'train_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/train.jsonl"),
    'val_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/valid.jsonl"),
    'train_labeled_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/train_labeled.jsonl"),
    'val_labeled_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/valid_labeled.jsonl"),

    'classifier_train_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/classifier_train.jsonl"),
    'classifier_train_labeled_file': os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/classifier_train_labeled.jsonl"),

    #最大数据集
    # 'train_file': os.path.join(DATA_DIR, "Enron_Dataset/data_whole/dataset/train.jsonl"),
    # 'val_file': os.path.join(DATA_DIR, "Enron_Dataset/data_whole/dataset/valid.jsonl"),
    # 'train_labeled_file': os.path.join(DATA_DIR, "Enron_Dataset/data_whole/dataset/train_labeled.jsonl"),
    # 'val_labeled_file': os.path.join(DATA_DIR, "Enron_Dataset/data_whole/dataset/valid_labeled.jsonl"),
}

# ============================================================================
# 训练配置
# ============================================================================
TRAINING_CONFIG = {
    # 'output_dir': os.path.join(OUTPUT_DIR, "qwen2.5-3B-selective-noise-enron-col_five_precent-data_one_percent"),
    # 'output_dir': os.path.join(OUTPUT_DIR, "qwen2.5-1.5B-v2"),
    'output_dir': os.path.join(OUTPUT_DIR, "qwen2.5-3B-v2"),

    'num_warmup_epochs': 0,
    'num_classifier_epochs': 5,
    'batch_size': 4,
    # 'gradient_accumulation_steps': 8, #训练loss抖动太大
    'gradient_accumulation_steps': 4,
    'learning_rate': 8e-7,
    'classifier_lr': 5e-5,
    'weight_decay': 0.05,
    'max_grad_norm': 1.0,

    'eps': 1e-8
}

# ============================================================================
# 差分隐私配置
# ============================================================================
DP_CONFIG = {
    'noise_scale': 0.01, #保守一点
    'top_percentile': 90,  # 选择top 10%的列
    'num_importance_samples': 20,
}

# ============================================================================
# 电话号码匹配模式（基于实际数据处理逻辑）
# ============================================================================
PHONE_PATTERNS = [
    # ✅ 标准北美格式（xxx-xxx-xxxx 或 xxx.xxx.xxxx）
    r'\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b',

    # ✅ 带括号格式
    r'\(\d{3}\)\s?\d{3}[-.\s]\d{4}',

    # ✅ 空格分隔格式（你的数据处理后的格式：10位数字，空格分隔）
    # 注意：这个模式需要配合上下文验证使用
    r'\b\d(?:\s+\d){9}\b',

    # ❌ 删除：过于宽松的模式
    # r'\d(?:\s+\d){6,}',  # 删除！会误匹配所有数字
    # r'\b\d{10,15}\b',    # 删除！会误匹配各种编号
]
