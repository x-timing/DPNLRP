"""
数据预处理工具
"""
import os
import json
from tqdm import tqdm

# ✅ 修改：使用绝对导入
from PrivacyOverlap_Experiment.data.labeler import PhoneNumberLabeler


def prepare_labeled_dataset(input_file: str, output_file: str, tokenizer,
                           max_length: int = 1024, stride: int = None, min_length: int = 15):
    """
    预处理数据集，添加token标签（支持滑动窗口）

    Args:
        input_file: 输入文件路径
        output_file: 输出文件路径
        tokenizer: tokenizer
        max_length: 最大长度
        stride: 滑动窗口步长，如果为None则使用max_length//2
        min_length: 最小长度，小于此长度的chunk会被跳过
    """
    if os.path.exists(output_file):
        print(f"✅ {output_file} already exists, skipping...")
        return

    labeler = PhoneNumberLabeler(tokenizer)
    processed_data = []
    total_chunks = 0
    skipped_texts = 0

    print(f"Processing {input_file}...")
    print(f"   max_length={max_length}, stride={stride if stride else max_length//2}, min_length={min_length}")

    with open(input_file, 'r', encoding='utf-8') as f:
        for line in tqdm(f, desc="Labeling"):
            item = json.loads(line)
            text = item['text']

            # 使用滑动窗口创建标签
            labeled_chunks = labeler.create_token_labels(
                text,
                max_length=max_length,
                stride=stride,
                min_length=min_length,
                strict_mode=True  # ✅ 使用严格模式，只匹配你的数据处理格式
            )

            if len(labeled_chunks) == 0:
                skipped_texts += 1
                continue

            # 每个chunk作为一个独立的样本
            for chunk in labeled_chunks:
                processed_data.append({
                    'input_ids': chunk['input_ids'].tolist(),
                    'attention_mask': chunk['attention_mask'].tolist(),
                    'token_labels': chunk['token_labels'].tolist(),
                })
                total_chunks += 1

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, 'w', encoding='utf-8') as f:
        for item in processed_data:
            f.write(json.dumps(item) + '\n')

    print(f"✅ Saved {len(processed_data)} chunks from {total_chunks} texts")
    if skipped_texts > 0:
        print(f"   ⚠️  Skipped {skipped_texts} texts (too short)")

