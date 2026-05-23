"""
可视化标注效果（完整版）
"""
import json
from transformers import AutoTokenizer
from PrivacyOverlap_Experiment.data.labeler import PhoneNumberLabeler
from PrivacyOverlap_Experiment.config import MODEL_CONFIG, DATA_CONFIG

def visualize_labels():
    """可视化token标签"""

    # ✅ 修正1: 设置 fix_mistral_regex=True
    tokenizer = AutoTokenizer.from_pretrained(
        MODEL_CONFIG['model_dir'],
        fix_mistral_regex=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    labeler = PhoneNumberLabeler(tokenizer)

    # ✅ 修正2: 正确读取JSONL格式文件
    test_texts = []
    with open(DATA_CONFIG['train_file'], 'r', encoding='utf-8') as f:
        for i, line in enumerate(f):
            if i >= 150:  # 只读取前5个样本用于测试
                break
            try:
                item = json.loads(line.strip())  # ✅ JSONL格式：每行一个JSON对象
                if 'text' in item:
                    test_texts.append(item['text'])
            except json.JSONDecodeError:
                continue

    print(f"共读取 {len(test_texts)} 个样本\n")

    for idx, text in enumerate(test_texts, 1):
        print("\n" + "="*80)
        print(f"样本 {idx}/{len(test_texts)}")
        print("="*80)
        print(f"原文: {text[:150]}..." if len(text) > 150 else f"原文: {text}")
        print("="*80)

        # 先提取电话号码位置（用于验证）
        phone_spans = labeler.extract_phone_numbers_from_prompts(text)
        print(f"\n检测到的电话号码位置: {len(phone_spans)} 个")
        for start, end in phone_spans:
            print(f"  [{start}:{end}] '{text[start:end]}'")

        # 生成标签
        results = labeler.create_token_labels(text, max_length=512, strict_mode=True)

        if len(results) > 0:
            result = results[0]
            tokens = tokenizer.convert_ids_to_tokens(result['input_ids'])
            labels = result['token_labels']

            # 可视化
            print("\nToken标注（蓝色=电话数字，普通=其他）:")
            print("-" * 80)

            phone_token_list = []
            for i, (token, label) in enumerate(zip(tokens, labels)):
                if label.item() == -100:
                    continue

                if label.item() == 1:
                    print(f"\033[94m{token}\033[0m", end=" ")  # 蓝色：电话数字
                    phone_token_list.append(token)
                else:
                    print(token, end=" ")

            print("\n")
            print(f"📞 电话token: {(labels == 1).sum().item()} 个")
            print(f"📝 普通token: {(labels == 0).sum().item()} 个")

            # ✅ 验证：检查是否包含空格
            phone_tokens_str = ' '.join(phone_token_list)
            has_space = ' ' in phone_tokens_str or any(t in ['▁', 'Ġ', '<0x20>'] for t in phone_token_list)
            if has_space:
                print(f"  ⚠️  警告：电话token中包含空格或特殊字符: {phone_token_list}")
            else:
                print(f"  ✅ 正确：电话token只包含数字: {phone_token_list}")
        else:
            print("❌ 未生成标签")

if __name__ == "__main__":
    visualize_labels()

