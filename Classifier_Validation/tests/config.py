"""
测试配置文件
"""
import os

# 项目根目录
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# 默认模型配置
DEFAULT_MODEL_CONFIG = {
    'num_labels': 2,
    'dropout': 0.1,
}

# 默认测试配置
DEFAULT_TEST_CONFIG = {
    'batch_size': 8,
    'device': 'cuda',  # 会自动检测CUDA是否可用
    'num_error_samples': 10,
}

# 数据路径配置（相对路径）
DATA_PATHS = {
    # Enron数据集 - 1%样本
    'enron_one_percent_train': 'data/Enron_Dataset/data_one_percent/dataset/train_labeled.jsonl',
    'enron_one_percent_val': 'data/Enron_Dataset/data_one_percent/dataset/valid_labeled.jsonl',
    
    # Enron数据集 - 测试集
    'enron_test_train': 'data/Enron_Dataset/data_test/dataset/train_labeled.jsonl',
    'enron_test_val': 'data/Enron_Dataset/data_test/dataset/valid_labeled.jsonl',
    
    # Enron数据集 - 1/50样本
    'enron_one_fiftieth_train': 'data/Enron_Dataset/data_one_fiftieth/dataset/train_labeled.jsonl',
    'enron_one_fiftieth_val': 'data/Enron_Dataset/data_one_fiftieth/dataset/valid_labeled.jsonl',
    
    # Enron数据集 - 1/20样本
    'enron_one_twentieth_train': 'data/Enron_Dataset/data_one_twentieth/dataset/train_labeled.jsonl',
    'enron_one_twentieth_val': 'data/Enron_Dataset/data_one_twentieth/dataset/valid_labeled.jsonl',
    
    # Enron数据集 - 完整数据
    'enron_whole_train': 'data/Enron_Dataset/data_whole/dataset/train_labeled.jsonl',
    'enron_whole_val': 'data/Enron_Dataset/data_whole/dataset/valid_labeled.jsonl',
    
    # Faker生成的合成数据
    'faker_enron': 'Classifier_Validation/faker_data/faker_enron_labeled.jsonl',
    'faker_enron_raw': 'Classifier_Validation/faker_data/faker_enron_raw.jsonl',
}

# 模型输出路径配置
MODEL_OUTPUT_PATHS = {
    'base_dir': 'Trainedmodels_testClassifier',
    'default_checkpoints': ['round_1', 'round_2', 'round_3', 'round_4', 'round_5', 'final_model'],
}


def get_data_path(key: str) -> str:
    """获取数据文件的绝对路径"""
    if key not in DATA_PATHS:
        raise ValueError(f"未知的数据路径键: {key}，可用的键: {list(DATA_PATHS.keys())}")
    return os.path.join(PROJECT_DIR, DATA_PATHS[key])


def get_model_path(checkpoint_dir: str) -> str:
    """获取模型检查点的绝对路径"""
    return os.path.join(PROJECT_DIR, MODEL_OUTPUT_PATHS['base_dir'], checkpoint_dir)


def list_available_datasets():
    """列出所有可用的数据集"""
    print("📂 可用的数据集:")
    for key, path in DATA_PATHS.items():
        full_path = os.path.join(PROJECT_DIR, path)
        exists = "✅" if os.path.exists(full_path) else "❌"
        print(f"   {exists} {key}: {path}")


def list_available_models():
    """列出所有可用的模型"""
    base_path = os.path.join(PROJECT_DIR, MODEL_OUTPUT_PATHS['base_dir'])
    if not os.path.exists(base_path):
        print(f"❌ 模型目录不存在: {base_path}")
        return
    
    print(f"📂 可用的模型（在 {base_path} 下）:")
    for item in sorted(os.listdir(base_path)):
        item_path = os.path.join(base_path, item)
        if os.path.isdir(item_path):
            # 检查是否有final_model子目录
            has_final = os.path.exists(os.path.join(item_path, 'final_model'))
            marker = "✅" if has_final else "📁"
            print(f"   {marker} {item}")
