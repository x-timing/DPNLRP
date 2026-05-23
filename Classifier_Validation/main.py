"""
选择性差分隐私训练 - 主程序
"""
import os
import torch
from transformers import AutoTokenizer

# ✅ 修改：使用绝对导入
from Classifier_Validation.config import (
    MODEL_CONFIG,
    DATA_CONFIG,
    TRAINING_CONFIG,
    DP_CONFIG,
    DEVICE_CONFIG
)
from Classifier_Validation.data import prepare_labeled_dataset
from Classifier_Validation.models import Qwen25WithTokenClassifier
from Classifier_Validation.training import SelectiveDPTrainer
from Classifier_Validation.utils import print_section, print_config


def main():
    """主训练流程"""

    os.environ['TRANSFORMERS_OFFLINE'] = '1'  # 强制离线模式
    os.environ['HF_DATASETS_OFFLINE'] = '1'

    # ===== 设备配置 =====
    if torch.cuda.is_available():
        if DEVICE_CONFIG.get('gpu_id') is not None:
            device = f'cuda:{DEVICE_CONFIG["gpu_id"]}'
            print(f"🔧 Using device: {device} (GPU {DEVICE_CONFIG['gpu_id']})")
        else:
            device = 'cuda'
            print(f"🔧 Using device: {device} (自动选择)")
    else:
        device = 'cpu'
        print(f"🔧 Using device: {device}")
    


    # ===== 打印配置 =====
    print_config(MODEL_CONFIG, "Model Configuration")
    print_config(DATA_CONFIG, "Data Configuration")
    print_config(TRAINING_CONFIG, "Training Configuration")
    print_config(DP_CONFIG, "Differential Privacy Configuration")

    # ===== Step 1: 数据预处理 =====
    print_section("Step 1: Preparing Labeled Dataset")

    # ✅ 检查模型路径是否存在
    if not os.path.exists(MODEL_CONFIG['model_dir']):
        raise FileNotFoundError(
            f"❌ 模型路径不存在: {MODEL_CONFIG['model_dir']}\n"
            f"请确保模型已下载到本地，或修改 config.py 中的 MODEL_CONFIG['model_dir']"
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_CONFIG['model_dir'], local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prepare_labeled_dataset(
        DATA_CONFIG['train_file'],
        DATA_CONFIG['train_labeled_file'],
        tokenizer,
        max_length=DATA_CONFIG['max_length'],
        stride=DATA_CONFIG.get('stride'),  # ✅ 新增
        min_length=DATA_CONFIG.get('min_length', 15)  # ✅ 新增
    )

    prepare_labeled_dataset(
        DATA_CONFIG['val_file'],
        DATA_CONFIG['val_labeled_file'],
        tokenizer,
        max_length=DATA_CONFIG['max_length'],
        stride=DATA_CONFIG.get('stride'),  # ✅ 新增
        min_length=DATA_CONFIG.get('min_length', 15)  # ✅ 新增
    )

    prepare_labeled_dataset(
        DATA_CONFIG['classifier_train_file'],
        DATA_CONFIG['classifier_train_labeled_file'],
        tokenizer,
        max_length=DATA_CONFIG['max_length'],
        stride=DATA_CONFIG.get('stride'),  # ✅ 新增
        min_length=DATA_CONFIG.get('min_length', 15)  # ✅ 新增
    )

    # ===== Step 2: 加载模型 =====
    print_section("Step 2: Loading Model")

    model = Qwen25WithTokenClassifier(
        model_dir=MODEL_CONFIG['model_dir'],
        num_labels=MODEL_CONFIG['num_labels'],
        dropout=MODEL_CONFIG['dropout'],
        tokenizer = tokenizer #用于测试
    )

    # 启用梯度检查点以节省显存
    model.causal_model.gradient_checkpointing_enable()
    model.causal_model.config.use_cache = False

    print("✅ Model loaded successfully")

    # ===== Step 4: 训练 =====
    print_section("Step 4: Starting Training")

    trainer = SelectiveDPTrainer(
        model=model,
        tokenizer=tokenizer,
        train_labeled_file=DATA_CONFIG['train_labeled_file'],
        val_labeled_file=DATA_CONFIG['val_labeled_file'],
        classifier_train_labeled_file=DATA_CONFIG['classifier_train_labeled_file'],
        output_dir=TRAINING_CONFIG['output_dir'],
        num_warmup_epochs=TRAINING_CONFIG['num_warmup_epochs'],
        num_classifier_epochs=TRAINING_CONFIG['num_classifier_epochs'],
        batch_size=TRAINING_CONFIG['batch_size'],
        gradient_accumulation_steps=TRAINING_CONFIG['gradient_accumulation_steps'],
        learning_rate=TRAINING_CONFIG['learning_rate'],
        classifier_lr=TRAINING_CONFIG['classifier_lr'],
        weight_decay=TRAINING_CONFIG['weight_decay'],
        max_grad_norm=TRAINING_CONFIG['max_grad_norm'],
        eps=TRAINING_CONFIG['eps'],
        noise_scale=DP_CONFIG['noise_scale'],
        device=device
    )

    trainer.train()

    # ===== 完成 =====
    print("\n" + "🎉"*40)
    print("All Training Complete!")
    print("🎉"*40)
    print(f"\nFinal model saved to: {os.path.join(TRAINING_CONFIG['output_dir'], 'final_model')}")


if __name__ == '__main__':
    main()
