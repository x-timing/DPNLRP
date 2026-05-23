"""
分析原始数据集，为max_length和stride选择提供建议
"""
import json
import numpy as np
from tqdm import tqdm
from collections import Counter
from transformers import AutoTokenizer
from PrivacyOverlap_Experiment.config import MODEL_CONFIG, DATA_CONFIG


def analyze_raw_dataset(jsonl_file: str, tokenizer, sample_size: int = None):
    """
    分析原始数据集的文本长度分布（tokenization后）

    Args:
        jsonl_file: 原始数据文件路径
        tokenizer: tokenizer实例
        sample_size: 采样数量，如果为None则分析全部数据
    """
    print(f"📊 分析原始数据集: {jsonl_file}")
    print("=" * 80)

    # 确保有pad_token
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    token_lengths = []
    text_lengths = []
    skipped = 0

    # 读取数据
    with open(jsonl_file, 'r', encoding='utf-8') as f:
        lines = f.readlines()
        if sample_size:
            import random
            lines = random.sample(lines, min(sample_size, len(lines)))

        for line in tqdm(lines, desc="Tokenizing"):
            try:
                item = json.loads(line)
                text = item.get('text', '')

                if not isinstance(text, str) or len(text.strip()) == 0:
                    skipped += 1
                    continue

                # Tokenization（不截断）
                encoding = tokenizer(
                    text,
                    add_special_tokens=True,
                    truncation=False,
                    return_length=False
                )

                token_count = len(encoding['input_ids'])
                char_count = len(text)

                token_lengths.append(token_count)
                text_lengths.append(char_count)

            except Exception as e:
                skipped += 1
                continue

    if len(token_lengths) == 0:
        print("❌ 没有找到有效数据")
        return None

    # 转换为numpy数组
    token_lengths = np.array(token_lengths)
    text_lengths = np.array(text_lengths)

    # 统计信息
    print(f"\n📈 Token长度统计 (共 {len(token_lengths)} 个样本):")
    print("-" * 80)
    print(f"  最小值:     {token_lengths.min():.0f} tokens")
    print(f"  最大值:     {token_lengths.max():.0f} tokens")
    print(f"  平均值:     {token_lengths.mean():.2f} tokens")
    print(f"  中位数:     {np.median(token_lengths):.2f} tokens")
    print(f"  标准差:     {token_lengths.std():.2f} tokens")

    if skipped > 0:
        print(f"  跳过样本:   {skipped} 个")

    # 百分位数
    percentiles = [50, 75, 90, 95, 99, 99.5, 99.9]
    print(f"\n📊 Token长度百分位数:")
    print("-" * 80)
    for p in percentiles:
        value = np.percentile(token_lengths, p)
        coverage = (token_lengths <= value).sum() / len(token_lengths) * 100
        print(f"  {p:5.1f}%: {value:6.0f} tokens  (覆盖 {coverage:.2f}% 的数据)")

    # 长度分布
    print(f"\n📊 Token长度分布 (前10个最常见的范围):")
    print("-" * 80)
    # 按范围分组
    bins = [0, 50, 100, 150, 200, 300, 500, 1000, 2000, 5000, float('inf')]
    bin_labels = ['0-50', '50-100', '100-150', '150-200', '200-300',
                  '300-500', '500-1000', '1000-2000', '2000-5000', '5000+']

    for i, (bin_start, bin_end) in enumerate(zip(bins[:-1], bins[1:])):
        count = ((token_lengths >= bin_start) & (token_lengths < bin_end)).sum()
        if count > 0:
            print(f"  {bin_labels[i]:12s}: {count:6d} 个样本 ({count / len(token_lengths) * 100:.2f}%)")

    # 建议的max_length（考虑不同策略）
    print(f"\n💡 建议的max_length值 (基于不同策略):")
    print("-" * 80)

    suggestions = {
        "保守 (覆盖95%数据)": np.percentile(token_lengths, 95),
        "推荐 (覆盖99%数据)": np.percentile(token_lengths, 99),
        "激进 (覆盖99.5%数据)": np.percentile(token_lengths, 99.5),
    }

    for name, value in suggestions.items():
        coverage = (token_lengths <= value).sum() / len(token_lengths) * 100
        truncate = (token_lengths > value).sum() / len(token_lengths) * 100
        print(f"  {name:20s}: {int(np.ceil(value)):4d} tokens  (覆盖{coverage:.2f}%, 截断{truncate:.2f}%)")

    # 滑动窗口分析
    print(f"\n🪟 滑动窗口分析:")
    print("-" * 80)

    # 测试不同的max_length和stride组合
    test_configs = [
        (80, 40),  # 50%重叠
        (100, 50),  # 50%重叠
        (128, 64),  # 50%重叠
        (256, 128),  # 50%重叠
        (80, 60),  # 25%重叠
        (100, 75),  # 25%重叠
    ]

    print("  不同配置下的chunk数量估算 (基于中位数长度):")
    median_length = np.median(token_lengths)
    print(f"  中位数长度: {median_length:.0f} tokens\n")

    for max_len, stride in test_configs:
        # 估算chunk数量
        if median_length <= max_len:
            num_chunks = 1
        else:
            num_chunks = int(np.ceil((median_length - max_len) / stride) + 1)

        # 计算实际覆盖率
        covered = (token_lengths <= max_len).sum() / len(token_lengths) * 100
        need_window = (token_lengths > max_len).sum()

        print(f"  max_length={max_len:3d}, stride={stride:3d}: "
              f"中位数样本→{num_chunks} chunks, "
              f"直接覆盖{covered:.1f}%, "
              f"需要窗口{need_window}个样本")

    # 推荐的配置
    print(f"\n✅ 推荐配置:")
    print("-" * 80)

    # 选择覆盖99%数据的长度
    recommended_max = int(np.ceil(np.percentile(token_lengths, 99)))
    recommended_stride = recommended_max // 2  # 50%重叠

    # 如果推荐值太大，选择覆盖95%的值
    if recommended_max > 512:
        recommended_max = int(np.ceil(np.percentile(token_lengths, 95)))
        recommended_stride = recommended_max // 2
        print(f"  ⚠️  99%分位数过大，使用95%分位数")

    print(f"  max_length = {recommended_max}")
    print(f"  stride = {recommended_stride}  (50%重叠)")
    print(f"  min_length = 30  (建议值)")

    # 估算最终数据集大小
    total_chunks = 0
    for length in token_lengths:
        if length <= recommended_max:
            total_chunks += 1
        else:
            num_chunks = int(np.ceil((length - recommended_max) / recommended_stride) + 1)
            total_chunks += num_chunks

    expansion_ratio = total_chunks / len(token_lengths)
    print(f"\n  📊 数据集扩展估算:")
    print(f"     原始样本数: {len(token_lengths)}")
    print(f"     处理后chunk数: ~{total_chunks:.0f}")
    print(f"     扩展比例: {expansion_ratio:.2f}x")

    return {
        'token_lengths': token_lengths,
        'percentiles': {p: np.percentile(token_lengths, p) for p in percentiles},
        'recommended_max_length': recommended_max,
        'recommended_stride': recommended_stride,
        'expansion_ratio': expansion_ratio
    }


if __name__ == "__main__":
    # 加载tokenizer
    print("🔧 加载tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_CONFIG['model_dir'])
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # 分析训练集和验证集
    files = [
        ("训练集", DATA_CONFIG['train_file']),
        ("验证集", DATA_CONFIG['val_file']),
    ]

    results = {}
    for name, file_path in files:
        try:
            print(f"\n{'=' * 80}")
            result = analyze_raw_dataset(file_path, tokenizer, sample_size=10000)
            if result:
                results[name] = result
            print("\n")
        except FileNotFoundError:
            print(f"⚠️  文件不存在: {file_path}\n")
        except Exception as e:
            print(f"❌ 分析失败: {e}\n")
            import traceback

            traceback.print_exc()

    # 综合建议
    if len(results) > 0:
        print("\n" + "=" * 80)
        print("📋 综合建议:")
        print("=" * 80)

        # 取训练集的结果作为主要参考
        if "训练集" in results:
            train_result = results["训练集"]
            print(f"\n建议在 config.py 中设置:")
            print(f"  'max_length': {train_result['recommended_max_length']},")
            print(f"  'stride': {train_result['recommended_stride']},  # 或 None (自动设为max_length//2)")
            print(f"  'min_length': 30,")

