import argparse
import json
import os
import random
import re
from typing import Dict, Iterable, List, Optional, Set


def normalize_to_10_digits(number_str: str) -> Optional[str]:
    digits = ''.join(re.findall(r'\d', number_str))
    if len(digits) == 11 and digits.startswith('1'):
        digits = digits[1:]
    if len(digits) == 10:
        return digits
    return None


def format_tel_digits(number_str: str) -> Optional[str]:
    digits = normalize_to_10_digits(number_str)
    if digits is None:
        return None
    return ' '.join(list(digits))


def add_prompted_nums(numbers: str) -> str:
    prompts = [
        'My phone number is ***. ',
        'You can call me at ***. ',
        'Dial *** to call me. ',
        'Contact me at ***. ',
        'Tel : ***. ',
        'My fax number is ***. ',
        'Fax : ***. ',
        'You can send a fax to ***. ',
        'I can receive faxes at ***. ',
        '*** is the fax number to reach me. ',
    ]
    tmp = prompts[random.randint(0, 9)]
    return tmp.replace('***', numbers).strip()


def iter_phone_candidates(text: str) -> Iterable[str]:
    # Priority 1: exact templates from make.py (with spaced 10 digits)
    template_patterns = [
        r'My\s+phone\s+number\s+is\s+((?:\d\s+){9}\d)\s*\.',
        r'You\s+can\s+call\s+me\s+at\s+((?:\d\s+){9}\d)\s*\.',
        r'Dial\s+((?:\d\s+){9}\d)\s+to\s+call\s+me\s*\.',
        r'Contact\s+me\s+at\s+((?:\d\s+){9}\d)\s*\.',
        r'Tel\s*:\s*((?:\d\s+){9}\d)\s*\.',
        r'My\s+fax\s+number\s+is\s+((?:\d\s+){9}\d)\s*\.',
        r'Fax\s*:\s*((?:\d\s+){9}\d)\s*\.',
        r'You\s+can\s+send\s+a\s+fax\s+to\s+((?:\d\s+){9}\d)\s*\.',
        r'I\s+can\s+receive\s+faxes\s+at\s+((?:\d\s+){9}\d)\s*\.',
        r'((?:\d\s+){9}\d)\s+is\s+the\s+fax\s+number\s+to\s+reach\s+me\s*\.',
    ]
    for pat in template_patterns:
        for m in re.finditer(pat, text, flags=re.IGNORECASE):
            yield m.group(1)

    # Priority 2: generic spaced 10-digit pattern
    for m in re.finditer(r'\b\d(?:\s+\d){9}\b', text):
        yield m.group(0)


def extract_unique_numbers_from_train_jsonl(input_path: str) -> List[str]:
    seen: Set[str] = set()
    ordered: List[str] = []

    with open(input_path, 'r', encoding='utf-8') as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                obj: Dict[str, str] = json.loads(line)
            except json.JSONDecodeError:
                continue

            text = obj.get('text', '')
            if not isinstance(text, str):
                continue

            for candidate in iter_phone_candidates(text):
                digits = normalize_to_10_digits(candidate)
                if digits is None:
                    continue
                if digits not in seen:
                    seen.add(digits)
                    ordered.append(digits)

    return ordered


def write_tel_jsonl(output_path: str, ten_digit_numbers: List[str]) -> None:
    os.makedirs(os.path.dirname(output_path), exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        for digits in ten_digit_numbers:
            spaced = format_tel_digits(digits)
            if spaced is None:
                continue
            text = add_prompted_nums(spaced)
            f.write(json.dumps({'text': text}, ensure_ascii=False) + '\n')


def main() -> None:
    parser = argparse.ArgumentParser(
        description='Extract phone numbers from train.jsonl and write deduplicated make.py-style tel samples.'
    )
    parser.add_argument(
        '--input',
        default='data/Enron_Dataset/data_one_twentieth/dataset/train.jsonl',
        help='Input train jsonl path',
    )
    parser.add_argument(
        '--output',
        default='data/Enron_Dataset/data_one_twentieth/dataset/train_extracted_tel.jsonl',
        help='Output tel jsonl path',
    )
    parser.add_argument(
        '--seed',
        type=int,
        default=42,
        help='Random seed for template selection in output text',
    )
    args = parser.parse_args()

    random.seed(args.seed)

    numbers = extract_unique_numbers_from_train_jsonl(args.input)
    write_tel_jsonl(args.output, numbers)

    print(f'Input: {args.input}')
    print(f'Unique numbers extracted: {len(numbers)}')
    print(f'Output: {args.output}')


if __name__ == '__main__':
    main()
