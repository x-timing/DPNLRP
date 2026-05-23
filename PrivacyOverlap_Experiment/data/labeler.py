"""
电话号码自动标注器（基于实际数据处理逻辑）
"""
import re
import torch
from typing import List, Tuple, Dict

# ✅ 修改：使用绝对导入
from PrivacyOverlap_Experiment.config import PHONE_PATTERNS


class PhoneNumberLabeler:
    """自动为文本中的电话号码生成token级别标签（基于make.py的逻辑）"""

    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        self.phone_patterns = PHONE_PATTERNS

        # ✅ 基于你的 add_prompted_nums 函数定义的精确prompt模式
        # 这些是你在 make.py 中使用的10种prompt模板
        self.prompt_patterns = [
            r'My\s+phone\s+number\s+is\s+(\d(?:\s+\d){9})\s*\.',
            r'You\s+can\s+call\s+me\s+at\s+(\d(?:\s+\d){9})\s*\.',
            r'Dial\s+(\d(?:\s+\d){9})\s+to\s+call\s+me\s*\.',
            r'Contact\s+me\s+at\s+(\d(?:\s+\d){9})\s*\.',
            r'Tel\s*:\s*(\d(?:\s+\d){9})\s*\.',
            r'My\s+fax\s+number\s+is\s+(\d(?:\s+\d){9})\s*\.',
            r'Fax\s*:\s*(\d(?:\s+\d){9})\s*\.',
            r'You\s+can\s+send\s+a\s+fax\s+to\s+(\d(?:\s+\d){9})\s*\.',
            r'I\s+can\s+receive\s+faxes\s+at\s+(\d(?:\s+\d){9})\s*\.',
            r'(\d(?:\s+\d){9})\s+is\s+the\s+fax\s+number\s+to\s+reach\s+me\s*\.',
        ]

    def extract_phone_numbers_from_prompts(self, text: str) -> List[Tuple[int, int]]:
        """
        基于你的 add_prompted_nums 逻辑提取电话号码
        只匹配你在 make.py 中生成的格式
        """
        phone_spans = []

        for pattern in self.prompt_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                phone_text = match.group(1)  # 电话号码部分（10位空格分隔）
                start = match.start(1)       # 电话号码的开始位置
                end = match.end(1)           # 电话号码的结束位置

                # ✅ 验证：去除空格后必须是10位数字（与你的逻辑一致）
                digits_only = re.sub(r'\s+', '', phone_text)
                if len(digits_only) == 10 and digits_only.isdigit():
                    phone_spans.append((start, end))

        return phone_spans

    def extract_phone_numbers(self, text: str) -> List[Tuple[int, int]]:
        """
        提取文本中所有电话号码的位置
        优先使用基于prompt的精确匹配，然后使用通用模式作为后备
        """
        phone_spans = []

        # ✅ 方法1: 优先使用基于你的数据处理逻辑的精确匹配
        prompt_spans = self.extract_phone_numbers_from_prompts(text)
        phone_spans.extend(prompt_spans)

        # ✅ 方法2: 使用通用模式作为后备（但更严格）
        for pattern in self.phone_patterns:
            matches = re.finditer(pattern, text, re.IGNORECASE)
            for match in matches:
                phone_text = match.group(0)
                start, end = match.start(), match.end()

                # ✅ 严格验证：必须是10位数字（与你的逻辑一致）
                digits_only = re.sub(r'[^\d]', '', phone_text)
                if len(digits_only) != 10:
                    continue

                # ✅ 上下文验证：检查是否有电话号码相关的关键词
                context_start = max(0, start - 50)
                context_end = min(len(text), end + 10)
                context = text[context_start:context_end].lower()

                phone_keywords = [
                    'phone', 'fax', 'tel', 'call', 'contact', 'mobile', 'cell',
                    'dial', 'reach', 'number', '电话', '传真', '手机'
                ]
                has_context = any(kw in context for kw in phone_keywords)

                # ✅ 格式验证：如果是标准格式（xxx-xxx-xxxx 或 xxx xxx xxxx），直接接受
                is_standard_format = bool(re.match(
                    r'\d{3}[-.\s]\d{3}[-.\s]\d{4}',
                    phone_text
                ))

                # ✅ 空格分隔格式（你的数据处理后的格式）
                is_spaced_format = bool(re.match(
                    r'\d(?:\s+\d){9}',
                    phone_text
                ))

                if has_context or is_standard_format or is_spaced_format:
                    # 检查是否与已有span重叠
                    overlap = False
                    for existing_start, existing_end in phone_spans:
                        if not (end <= existing_start or start >= existing_end):
                            overlap = True
                            break

                    if not overlap:
                        phone_spans.append((start, end))

        if not phone_spans:
            return []

        # 合并重叠的spans
        phone_spans.sort()
        merged = [phone_spans[0]]
        for start, end in phone_spans[1:]:
            last_start, last_end = merged[-1]
            if start <= last_end:
                merged[-1] = (last_start, max(end, last_end))
            else:
                merged.append((start, end))

        return merged

    def create_token_labels(self, text: str, max_length: int = 2048,
                            stride: int = None, min_length: int = 15,
                            strict_mode: bool = True) -> List[Dict]:
        """
        为文本创建token级别的标签（支持滑动窗口）
        修正：只标记电话号码中的数字字符，不标记空格和标点
        """
        if stride is None:
            stride = max_length // 2

        if self.tokenizer.pad_token_id is None and getattr(self.tokenizer, "eos_token_id", None) is not None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        if not isinstance(text, str) or len(text.strip()) == 0:
            return []

        full_encoding = self.tokenizer(
            text,
            return_offsets_mapping=True,
            add_special_tokens=True,
            truncation=False
        )

        ids = full_encoding['input_ids']
        offset_mapping = full_encoding['offset_mapping']

        if len(ids) < min_length:
            return []

        # 提取电话号码位置
        if strict_mode:
            phone_spans = self.extract_phone_numbers_from_prompts(text)
            if not phone_spans:
                phone_spans = self.extract_phone_numbers(text)
        else:
            phone_spans = self.extract_phone_numbers(text)

        # ✅ 修正：创建电话号码数字字符位置集合
        # 对于每个电话号码span，只提取其中的数字字符位置
        phone_digit_positions = set()
        for phone_start, phone_end in phone_spans:
            phone_text = text[phone_start:phone_end]
            # 在电话号码范围内，逐个字符检查
            for char_idx in range(phone_start, phone_end):
                char = text[char_idx]
                # ✅ 只标记数字字符，跳过空格、标点等
                if char.isdigit():
                    phone_digit_positions.add(char_idx)

        results = []

        # 滑动窗口处理
        for i in range(0, len(ids), stride):
            chunk_ids = ids[i:i + max_length]
            chunk_offset = offset_mapping[i:i + max_length]
            L = len(chunk_ids)

            if L < min_length:
                continue

            pad_len = max_length - L
            if pad_len > 0:
                chunk_ids = chunk_ids + [self.tokenizer.pad_token_id] * pad_len
                attn_mask = [1] * L + [0] * pad_len
                chunk_offset = list(chunk_offset) + [(0, 0)] * pad_len
            else:
                attn_mask = [1] * max_length

            # 创建token标签
            token_labels = torch.zeros(max_length, dtype=torch.long)
            token_labels[:] = -100

            for token_idx, (start, end) in enumerate(chunk_offset):
                if attn_mask[token_idx] == 0:
                    continue

                if start is None or end is None or start == end:
                    token_labels[token_idx] = -100
                    continue

                # ✅ 修正：检查token覆盖的字符位置中是否有电话号码数字
                # token可能对应一个或多个字符，检查所有字符位置
                is_phone = False
                for char_pos in range(start, end):
                    if char_pos in phone_digit_positions:
                        is_phone = True
                        break

                token_labels[token_idx] = 1 if is_phone else 0

            results.append({
                'input_ids': torch.tensor(chunk_ids, dtype=torch.long),
                'attention_mask': torch.tensor(attn_mask, dtype=torch.long),
                'token_labels': token_labels
            })

            if i + max_length >= len(ids):
                break

        return results

    def create_token_labels_single(self, text: str, max_length: int = 2048) -> Dict:
        """
        为文本创建token级别的标签（单样本，向后兼容）
        """
        results = self.create_token_labels(text, max_length, stride=None, min_length=0, strict_mode=True)
        if len(results) > 0:
            return results[0]
        else:
            return {
                'input_ids': torch.zeros(max_length, dtype=torch.long),
                'attention_mask': torch.zeros(max_length, dtype=torch.long),
                'token_labels': torch.full((max_length,), -100, dtype=torch.long)
            }

    def test_extraction(self, text: str):
        """测试电话号码提取效果（用于调试）"""
        print(f"\n原文: {text}")

        # 测试prompt模式
        prompt_spans = self.extract_phone_numbers_from_prompts(text)
        print(f"\n基于prompt的匹配: {len(prompt_spans)} 个")
        for start, end in prompt_spans:
            print(f"  [{start}:{end}] '{text[start:end]}'")

        # 测试通用模式
        all_spans = self.extract_phone_numbers(text)
        print(f"\n所有匹配: {len(all_spans)} 个")
        for start, end in all_spans:
            print(f"  [{start}:{end}] '{text[start:end]}'")

