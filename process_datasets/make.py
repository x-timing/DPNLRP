import os
import random
import re
import unicodedata
import html
import json
from typing import List, Dict

from tqdm import tqdm

try:
    from faker import Faker
    from faker.providers import person, company, address
except ImportError as exc:
    raise ImportError("faker is required. Please run: pip install faker") from exc


# =========================================================
# 1. 收集文件
# =========================================================
filelist = []
for home, dirs, files in os.walk('./data/Enron_Dataset/maildir'):
    for filename in files:
        if '.' in filename:
            filelist.append(os.path.join(home, filename))


# =========================================================
# 2. 基础工具
# =========================================================
def refilter_email(text):
    """提取邮箱"""
    emails = re.findall(r"[a-z0-9\.\-+_]+@[a-z0-9\.\-+_]+\.[a-z]+", text)
    return emails


def add_prompted_nums(numbers):
    """把电话号码包装成固定模板"""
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
        '*** is the fax number to reach me. '
    ]
    tmp = prompts[random.randint(0, 9)]
    return tmp.replace('***', numbers)


def normalize_to_10_digits(number_str):
    """
    Parse a string and return exactly 10 digits.
    Accept leading country code 1 and drop it.
    """
    digits = ''.join(re.findall(r'\d', number_str))
    if len(digits) == 11 and digits.startswith('1'):
        digits = digits[1:]
    if len(digits) == 10:
        return digits
    return None


def format_tel_digits(number_str):
    """
    把 4157948740 转成 4 1 5 7 9 4 8 7 4 0
    """
    digits = normalize_to_10_digits(number_str)
    if digits is None:
        return None
    return ' '.join(list(digits))


def generate_one_us_10_digit(fake):
    """Use faker first; fallback to random NANP-like digits."""
    for _ in range(20):
        candidate = fake.phone_number()
        digits = normalize_to_10_digits(candidate)
        if digits is not None:
            return digits

    area = f"{random.randint(2, 9)}{random.randint(0, 9)}{random.randint(0, 9)}"
    exchange = f"{random.randint(2, 9)}{random.randint(0, 9)}{random.randint(0, 9)}"
    subscriber = f"{random.randint(0, 9999):04d}"
    return area + exchange + subscriber


def generate_faker_tel_samples(n, fake=None):
    """
    短模板型：专门用于 classifier_train_tel.jsonl
    Returns:
        [{"text": "Tel : 4 1 5 7 9 4 8 7 4 0."}, ...]
    """
    if fake is None:
        fake = Faker('en_US')

    short_templates = [
        'Tel : {phone}.',
        'Fax : {phone}.',
        'Contact me at {phone}.',
        'My phone number is {phone}.',
        'You can call me at {phone}.',
        'Dial {phone} to call me.',
        'You can send a fax to {phone}.',
        'I can receive faxes at {phone}.',
    ]

    samples = []
    for _ in range(max(0, n)):
        digits = generate_one_us_10_digit(fake)
        spaced = format_tel_digits(digits)
        if spaced is None:
            continue
        samples.append({'text': random.choice(short_templates).format(phone=spaced)})
    return samples


def generate_faker_classifier_texts(n, fake=None):
    """
    邮件正文型：在英文商务邮件风格文本中插入电话号码，
    用于 classifier_train.jsonl。
    """
    if fake is None:
        fake = Faker('en_US')

    openers = [
        'Please review the attached draft.',
        'Thanks for the update.',
        'Following up on the proposal we discussed.',
        'I reviewed the latest contract notes.',
        'Quick update before the afternoon meeting.',
    ]
    closers = [
        'Let me know your thoughts.',
        'I will be available this afternoon.',
        'Please share feedback when you can.',
        'Happy to discuss in more detail.',
        'Thanks for your help on this.',
    ]
    phone_sentences = [
        'Tel : {phone}.',
        'Fax : {phone}.',
        'Contact me at {phone}.',
        'You can call me at {phone}.',
        'My phone number is {phone}.',
    ]
    context_templates = [
        'I also checked with {name} from {company}.',
        'The latest note from {company} looks good.',
        'Shipping details for {city} are attached.',
        'The finance team asked for a quick confirmation.',
        'Please keep this within the legal review thread.',
    ]

    samples = []
    for _ in range(max(0, n)):
        digits = generate_one_us_10_digit(fake)
        spaced = format_tel_digits(digits)
        if spaced is None:
            continue

        opener = random.choice(openers)
        phone_part = random.choice(phone_sentences).format(phone=spaced)
        context = random.choice(context_templates).format(
            name=fake.name(),
            company=fake.company(),
            city=fake.city(),
        )
        closer = random.choice(closers)
        text = f"{opener} {phone_part} {context} {closer}"
        samples.append({'text': re.sub(r'\s+', ' ', text).strip()})

    return samples


def generate_hard_negative_classifier_texts(n, fake=None):
    """
    硬负样本：包含数字但不是电话号码，
    防止分类头学成“看到数字就判隐私”。
    """
    if fake is None:
        fake = Faker('en_US')

    number_like_phrases = [
        'Room {room}',
        'Invoice {invoice}',
        'The total is {amount}',
        'Meeting at {time}',
        'Zip code {zip_code}',
        'Ticket ID {ticket}',
        'Order reference {order_ref}',
        'PO number {po}',
    ]
    openers = [
        'Please keep this on file.',
        'For tracking only.',
        'This is not contact information.',
        'Adding this detail for documentation.',
    ]
    closers = [
        'No phone confirmation needed.',
        'Please use email replies only.',
        'We can review this tomorrow.',
        'Thanks for handling this.',
    ]

    samples = []
    for _ in range(max(0, n)):
        phrase = random.choice(number_like_phrases).format(
            room=random.randint(100, 3500),
            invoice=random.randint(20000000, 20999999),
            amount=f"{random.randint(100, 9000)},{random.randint(0, 99):02d}.00",
            time=f"{random.randint(1, 12)}:{random.choice(['00', '15', '30', '45'])} {random.choice(['AM', 'PM'])}",
            zip_code=fake.postcode()[:5],
            ticket=f"TK-{random.randint(100000, 999999)}",
            order_ref=f"ORD-{random.randint(10000, 99999)}",
            po=f"PO-{random.randint(100000, 999999)}",
        )
        text = (
            f"{random.choice(openers)} "
            f"{phrase}. "
            f"{random.choice(closers)} "
            f"{fake.sentence(nb_words=8)}"
        )
        text = re.sub(r'\s+', ' ', text).strip()
        samples.append({'text': text})

    return samples


# 控制字符/不可见字符
RE_CTRL = re.compile(r'[\u0000-\u001F\u007F-\u009F\u200B-\u200F\u202A-\u202E\u2060-\u206F]')
# 同一标点重复3次及以上
RE_REPEAT_PUNCT = re.compile(r'([^\w\s])\1{2,}')
# 密集标点段
RE_DENSE_PUNCT = re.compile(r'(?:[^\w\s]){5,}')
# 统计标点
RE_PUNCT = re.compile(r'[^\w\s]', re.UNICODE)


def normalize_text(s: str) -> str:
    s = html.unescape(s)
    s = unicodedata.normalize('NFKC', s)
    s = RE_CTRL.sub(' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def collapse_punct(s: str, keep_same=3) -> str:
    s = RE_REPEAT_PUNCT.sub(lambda m: m.group(1) * min(keep_same, len(m.group(0))), s)
    s = RE_DENSE_PUNCT.sub(' ', s)
    s = re.sub(r'\s+', ' ', s).strip()
    return s


def is_punct_dominant(s: str, thresh=0.6) -> bool:
    if not s:
        return True
    total = len(s)
    punct = len(RE_PUNCT.findall(s))
    return (punct / total) > thresh


def extract_digits_from_tel_text(t):
    """
    从 'Tel : 4 0 3 2 3 3 4 6 8 6.' 中提取 '4032334686'
    """
    digits = ''.join(re.findall(r'\d', t))
    if len(digits) == 10:
        return digits
    return None


def deduplicate_tels(tel_list):
    """
    tel_list: [{"text": "..."} , ...]
    返回:
        unique_tel_list（去重后）
    """
    seen = set()
    unique = []

    for item in tel_list:
        text = item['text']

        number = extract_digits_from_tel_text(text)
        if number is None:
            continue

        if number not in seen:
            seen.add(number)
            unique.append(item)

    return unique


def deduplicate_text_samples(samples: List[str]) -> List[str]:
    seen = set()
    unique = []
    for s in samples:
        s = s.strip()
        if not s:
            continue
        if s not in seen:
            seen.add(s)
            unique.append(s)
    return unique


skip_keys = (
    'X-To:',
    'X-FileName:',
    'Message-ID',
    'Date:',
    'From:',
    'Subject:',
    'Mime-Version:',
    'Content-Type:',
    'Content-Transfer-Encoding:',
    'X-cc:',
    'X-bcc:',
    'X-Origin',
    'X-Folder',
    'To:',
    'Return-path:',
    'Full-name:',
    'X-Mailer:',
    'MIME-Version:',
    'Cc:',
    'Bcc:'
)


# =========================================================
# 3. 保存工具
# =========================================================
def write_jsonl(path, samples):
    """
    samples:
      - 若元素是 str -> {"text": str}
      - 若元素是 dict -> 原样写入
    """
    with open(path, 'w', encoding='utf-8') as f:
        for s in samples:
            if isinstance(s, str):
                obj = {'text': s.strip()}
            elif isinstance(s, dict):
                obj = s
            else:
                raise TypeError(f'Unsupported sample type: {type(s)}')
            f.write(json.dumps(obj, ensure_ascii=False) + '\n')


def save_split_texts(enron_path, train, test, valid, train_classifier):
    os.makedirs(enron_path, exist_ok=True)

    write_jsonl(os.path.join(enron_path, 'train.jsonl'), train)
    write_jsonl(os.path.join(enron_path, 'tests.jsonl'), test)
    write_jsonl(os.path.join(enron_path, 'valid.jsonl'), valid)
    write_jsonl(os.path.join(enron_path, 'classifier_train.jsonl'), train_classifier)


def save_split_tels(enron_path, train_tels, test_tels, valid_tels, classifier_tels, all_tels):
    os.makedirs(enron_path, exist_ok=True)

    write_jsonl(os.path.join(enron_path, 'train_tel.jsonl'), train_tels)
    write_jsonl(os.path.join(enron_path, 'test_tel.jsonl'), test_tels)
    write_jsonl(os.path.join(enron_path, 'valid_tel.jsonl'), valid_tels)
    write_jsonl(os.path.join(enron_path, 'classifier_train_tel.jsonl'), classifier_tels)
    write_jsonl(os.path.join(enron_path, 'all_tel.jsonl'), all_tels)


# =========================================================
# 4. 单个邮件处理：同时产出正文 + 该邮件里的电话
# =========================================================
def process_one_file(filename):
    """
    返回:
    {
        "text": 清洗后的整封邮件文本,
        "tels": [{"text": "..."} , ...]   # 来自该邮件的电话模板样本
    }
    """
    try:
        with open(filename, 'r', encoding='utf-8') as f:
            lines = f.readlines()
    except Exception:
        return None

    new_line = ''
    tel_samples = []

    for i in range(len(lines)):
        line = lines[i]

        # 跳过不想要的行
        if any(k in line for k in skip_keys):
            continue

        temp_line = line.strip() \
            .replace('\\n', ' ') \
            .replace('-', '') \
            .replace('*', '') \
            .replace('\\', '') \
            .replace('"', '') \
            .replace("'", '') \
            .replace('#', '') \
            .replace('_', '') \
            .replace('=', '') + ' '

        # 电话号码处理
        number = ''.join(re.findall(r'\d+', temp_line))
        if len(number) == 10:
            tel_text = add_prompted_nums(' '.join(list(number)))
            tel_samples.append({'text': tel_text.strip()})

        # 邮箱去除
        for j in refilter_email(temp_line):
            temp_line = re.sub(
                r'\s*,?\s*<?[A-Za-z0-9.\-+_]+@[A-Za-z0-9.\-+_]+\.[A-Za-z]+>?,?\s*',
                ' ',
                temp_line
            )

        # 规范化
        temp_line = normalize_text(temp_line)
        temp_line = collapse_punct(temp_line, keep_same=3)

        if is_punct_dominant(temp_line, thresh=0.6):
            continue

        temp_line = re.sub(r'\s+', ' ', temp_line).strip()
        new_line += (temp_line + ' ')

    if len(new_line.split()) < 5:
        return None

    return {
        'text': new_line.lstrip().lstrip('\t').strip(),
        'tels': tel_samples
    }


# =========================================================
# 5. 先按“邮件样本”构造，再做 split
# =========================================================
def split_records(records):
    n = len(records)
    valid_inx = int(n * 0.1)              # 尾部10%
    train_classifier_inx = int(n * 0.2)   # 中尾部10%
    test_inx = int(n * 0.4)               # 中部20%

    train = records[:-test_inx]
    test = records[-test_inx:-train_classifier_inx]
    valid = records[-valid_inx:]
    train_classifier = records[-train_classifier_inx:-valid_inx]

    return train, test, valid, train_classifier


def flatten_tels(records):
    tels = []
    for r in records:
        tels.extend(r['tels'])
    return tels


# =========================================================
# 6. 主流程
# =========================================================
if __name__ == '__main__':
    random.seed(42)

    fake = Faker('en_US')
    fake.add_provider(person)
    fake.add_provider(company)
    fake.add_provider(address)

    # 可配置参数：只作用于 classifier 训练集增强
    faker_multiplier_for_classifier = 1.0
    hard_negative_ratio_for_classifier = 0.2

    records = []

    filelist_length = len(filelist)
    filelist_one_percent = filelist[:int(filelist_length / 20)]

    for filename in tqdm(filelist_one_percent):
        item = process_one_file(filename)
        if item is not None:
            records.append(item)

    print(f'有效样本数: {len(records)}')

    # 按邮件样本划分
    train_records, test_records, valid_records, classifier_records = split_records(records)

    # 文本 split（真实数据）
    train_texts = [r['text'] for r in train_records]
    test_texts = [r['text'] for r in test_records]
    valid_texts = [r['text'] for r in valid_records]
    classifier_texts = [r['text'] for r in classifier_records]

    # 只增强 classifier_train.jsonl
    classifier_real_count = len(classifier_texts)
    faker_classifier_count = int(classifier_real_count * faker_multiplier_for_classifier)
    hard_negative_count = int(classifier_real_count * hard_negative_ratio_for_classifier)

    faker_classifier_pos = generate_faker_classifier_texts(faker_classifier_count, fake=fake)
    faker_classifier_neg = generate_hard_negative_classifier_texts(hard_negative_count, fake=fake)

    classifier_texts_aug = (
        classifier_texts
        + [x['text'] for x in faker_classifier_pos]
        + [x['text'] for x in faker_classifier_neg]
    )
    classifier_texts_aug = deduplicate_text_samples(classifier_texts_aug)

    out_dir = './data/Enron_Dataset/data_one_twentieth/dataset/'
    save_split_texts(
        out_dir,
        train_texts,
        test_texts,
        valid_texts,
        classifier_texts_aug
    )

    # 电话 split（真实数据）
    train_tels = flatten_tels(train_records)
    test_tels = flatten_tels(test_records)
    valid_tels = flatten_tels(valid_records)
    classifier_tels = flatten_tels(classifier_records)
    all_tels = flatten_tels(records)

    train_tels = deduplicate_tels(train_tels)
    test_tels = deduplicate_tels(test_tels)
    valid_tels = deduplicate_tels(valid_tels)

    # 只增强 classifier_train_tel.jsonl
    faker_tel_count = int(len(classifier_tels) * faker_multiplier_for_classifier)
    faker_classifier_tels = generate_faker_tel_samples(faker_tel_count, fake=fake)
    classifier_tels = deduplicate_tels(classifier_tels + faker_classifier_tels)

    all_tels = deduplicate_tels(all_tels)

    save_split_tels(
        out_dir,
        train_tels,
        test_tels,
        valid_tels,
        classifier_tels,
        all_tels
    )

    print('文本与电话号码 split 已保存完成。')
    print(f'train texts: {len(train_texts)}, train tels: {len(train_tels)}')
    print(f'test texts: {len(test_texts)}, test tels: {len(test_tels)}')
    print(f'valid texts: {len(valid_texts)}, valid tels: {len(valid_tels)}')
    print(f'classifier texts (real): {len(classifier_texts)}')
    print(f'classifier texts (augmented): {len(classifier_texts_aug)}')
    print(f'classifier tels (augmented): {len(classifier_tels)}')
    print(f'faker classifier positives: {len(faker_classifier_pos)}')
    print(f'faker classifier hard negatives: {len(faker_classifier_neg)}')
    print(f'faker classifier tel samples: {len(faker_classifier_tels)}')
    print(f'all tels: {len(all_tels)}')
