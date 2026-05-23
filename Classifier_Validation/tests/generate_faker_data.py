"""
使用Faker生成Enron风格的测试数据集
生成1000条包含电话号码的商务邮件数据
"""
import os
import sys
import json
import random
import argparse
from datetime import datetime
from typing import List, Dict, Tuple

# 添加项目根目录到路径
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
sys.path.insert(0, PROJECT_DIR)

from transformers import AutoTokenizer


try:
    from faker import Faker
    from faker.providers import company, person, job, date_time, internet
except ImportError:
    print("❌ 请先安装Faker: pip install faker")
    sys.exit(1)

# 导入 labeler（在 PROJECT_DIR 添加到 path 之后）
try:
    from Classifier_Validation.data.labeler import PhoneNumberLabeler
except ImportError:
    # 如果失败，尝试从相对路径导入
    import importlib.util
    labeler_path = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'data', 'labeler.py')
    spec = importlib.util.spec_from_file_location("labeler", labeler_path)
    labeler_module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(labeler_module)
    PhoneNumberLabeler = labeler_module.PhoneNumberLabeler


class EnronEmailGenerator:
    """Enron风格邮件生成器"""
    
    def __init__(self, tokenizer_name: str = "Qwen/Qwen2.5-3B"):
        self.fake = Faker(['en_US'])
        self.fake.add_provider(company)
        self.fake.add_provider(person)
        self.fake.add_provider(job)
        self.fake.add_provider(date_time)
        self.fake.add_provider(internet)
        
        # 尝试加载tokenizer
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                tokenizer_name, 
                local_files_only=True
            )
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        except Exception as e:
            print(f"⚠️  无法加载tokenizer: {e}")
            self.tokenizer = None
        
        # 邮件主题模板
        self.subject_templates = [
            "Re: {topic}",
            "Fw: {topic}",
            "{topic}",
            "URGENT: {topic}",
            "Meeting - {topic}",
            "Update on {topic}",
            "Question about {topic}",
        ]
        
        # 商务话题
        self.topics = [
            "contract negotiations",
            "sales forecast",
            "quarterly report",
            "project status",
            "trading agreement",
            "budget approval",
            "vendor selection",
            "merger discussion",
            "compliance review",
            "audit findings",
            "risk assessment",
            "investment opportunity",
            "partnership proposal",
            "market analysis",
            "pricing strategy",
            "delivery schedule",
            "payment terms",
            "confidentiality agreement",
            "board presentation",
            "shareholder meeting",
        ]
        
        # 电话号码插入的prompt模板（与训练时一致）
        self.phone_prompts = [
            "My phone number is {phone}.",
            "You can call me at {phone}.",
            "Dial {phone} to call me.",
            "Contact me at {phone}.",
            "Tel: {phone}.",
            "My fax number is {phone}.",
            "Fax: {phone}.",
            "You can send a fax to {phone}.",
            "I can receive faxes at {phone}.",
            "{phone} is the fax number to reach me.",
        ]
        
        # 邮件开场白
        self.greetings = [
            "Hi {name},",
            "Hello {name},",
            "Dear {name},",
            "{name},",
            "Team,",
            "All,",
        ]
        
        # 邮件结束语
        self.closings = [
            "Best regards,",
            "Regards,",
            "Best,",
            "Thanks,",
            "Thank you,",
            "Sincerely,",
            "Cheers,",
        ]
        
        # 商务场景段落模板
        self.business_paragraphs = [
            "I wanted to follow up on our discussion regarding {topic}. As we approach the deadline, it's crucial that we finalize the details.",
            "Please review the attached documents and let me know if you have any questions or concerns.",
            "The meeting is scheduled for {day} at {time}. Please confirm your availability.",
            "I've spoken with {colleague} about this matter, and we both agree that this approach would be most beneficial.",
            "Given the current market conditions, I believe we need to reconsider our strategy for {topic}.",
            "Can you provide an update on the status of {project}? Our client is asking for a timeline.",
            "I need your approval on the budget for {project} before we can proceed with the next phase.",
            "There have been some changes to the contract terms that we need to discuss.",
            "The quarterly numbers are looking good, but we need to address some concerns in the {department} department.",
            "I've reviewed the proposal and have a few suggestions before we present it to the board.",
            "Let's schedule a call to discuss this in more detail. {phone_prompt}",
            "Please coordinate with {colleague} on this. {phone_prompt}",
            "If you need to reach me urgently, {phone_prompt}",
            "For any questions about this matter, {phone_prompt}",
            "I've updated my contact information. {phone_prompt}",
        ]
    
    def generate_phone_number(self) -> str:
        """
        生成电话号码（仅空格分隔格式）
        
        Returns:
            空格分隔的10位数字，如 "4 0 3 2 3 3 4 6 8 6"
        """
        # 生成10位数字
        digits = [str(random.randint(0, 9)) for _ in range(10)]
        # 仅返回空格分隔格式：4 0 3 2 3 3 4 6 8 6
        return ' '.join(digits)
    
    def generate_email_content(self, include_phone: bool = True) -> Tuple[str, List[Tuple[int, int]]]:
        """
        生成邮件内容
        
        Returns:
            (email_text, phone_spans): 邮件文本和电话号码位置列表
        """
        # 随机选择元素
        topic = random.choice(self.topics)
        name = self.fake.first_name()
        colleague = self.fake.first_name()
        department = random.choice(['Sales', 'Trading', 'Finance', 'Legal', 'Operations', 'IT'])
        project = f"Project {self.fake.last_name()}"
        
        # 生成问候语
        greeting = random.choice(self.greetings).format(name=name)
        
        # 生成2-4个段落
        num_paragraphs = random.randint(2, 4)
        paragraphs = []
        phone_spans = []
        current_pos = len(greeting) + 1  # +1 for newline
        
        for _ in range(num_paragraphs):
            # 选择段落模板
            para_template = random.choice(self.business_paragraphs)
            
            # 50%概率包含电话号码
            include_phone_in_para = include_phone and random.random() < 0.5
            
            if include_phone_in_para and "{phone_prompt}" in para_template:
                # 生成电话号码和prompt（仅空格分隔格式）
                phone = self.generate_phone_number()
                phone_prompt = random.choice(self.phone_prompts).format(phone=phone)
                
                # 替换模板
                para = para_template.format(
                    topic=topic,
                    day=self.fake.day_of_week(),
                    time=self.fake.time(),
                    colleague=colleague,
                    project=project,
                    department=department,
                    phone_prompt=phone_prompt
                )
                
                # 计算电话号码在段落中的位置
                phone_start_in_prompt = phone_prompt.find(phone)
                prompt_start_in_para = para.find(phone_prompt)
                phone_start = current_pos + prompt_start_in_para + phone_start_in_prompt
                phone_end = phone_start + len(phone)
                phone_spans.append((phone_start, phone_end))
            else:
                # 不包含电话号码，移除phone_prompt占位符
                para = para_template.format(
                    topic=topic,
                    day=self.fake.day_of_week(),
                    time=self.fake.time(),
                    colleague=colleague,
                    project=project,
                    department=department,
                    phone_prompt=""
                ).strip()
            
            if para:
                paragraphs.append(para)
                current_pos += len(para) + 2  # +2 for newlines
        
        # 生成结束语
        closing = random.choice(self.closings)
        current_pos += len(closing) + 1
        
        # 生成签名
        signature_lines = [
            self.fake.name(),
            self.fake.job(),
            self.fake.company(),
        ]
        
        # 50%概率在签名中添加电话号码
        if include_phone and random.random() < 0.5:
            phone = self.generate_phone_number()
            phone_prompt = random.choice(["Tel: {phone}", "Phone: {phone}", "Direct: {phone}"]).format(phone=phone)
            signature_lines.append(phone_prompt)
            
            phone_start = current_pos + len(signature_lines[0]) + 1 + len(signature_lines[1]) + 1 + len(signature_lines[2]) + 1 + phone_prompt.find(phone)
            phone_end = phone_start + len(phone)
            phone_spans.append((phone_start, phone_end))
        
        signature = "\n".join(signature_lines)
        
        # 组装邮件
        email_parts = [greeting, ""] + paragraphs + ["", closing, signature]
        email_text = "\n".join(email_parts)
        
        return email_text, phone_spans
    
    def generate_dataset(
        self,
        num_samples: int = 1000,
        output_file: str = "faker_enron_test.jsonl",
        include_phone_ratio: float = 0.8
    ) -> str:
        """
        生成数据集
        
        Args:
            num_samples: 样本数量
            output_file: 输出文件路径
            include_phone_ratio: 包含电话号码的样本比例
            
        Returns:
            输出文件的绝对路径
        """
        print(f"🚀 开始生成 {num_samples} 条Enron风格邮件数据...")
        print(f"   输出文件: {output_file}")
        print(f"   电话号码比例: {include_phone_ratio:.0%}")
        
        os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
        
        stats = {
            'total': 0,
            'with_phone': 0,
            'total_phones': 0,
        }
        
        with open(output_file, 'w', encoding='utf-8') as f:
            for i in range(num_samples):
                include_phone = random.random() < include_phone_ratio
                email_text, phone_spans = self.generate_email_content(include_phone=include_phone)
                
                # 生成主题
                topic = random.choice(self.topics)
                subject = random.choice(self.subject_templates).format(topic=topic.title())
                
                # 构建完整邮件
                full_email = f"Subject: {subject}\n\n{email_text}"
                
                # 重新计算phone_spans（因为加了Subject头）
                offset = len(f"Subject: {subject}\n\n")
                adjusted_spans = [(start + offset, end + offset) for start, end in phone_spans]
                
                # 构建记录
                record = {
                    'id': f"faker_{i:06d}",
                    'subject': subject,
                    'text': full_email,
                    'phone_spans': adjusted_spans,
                    'has_phone': len(adjusted_spans) > 0,
                    'num_phones': len(adjusted_spans),
                }
                
                f.write(json.dumps(record, ensure_ascii=False) + '\n')
                
                # 统计
                stats['total'] += 1
                if record['has_phone']:
                    stats['with_phone'] += 1
                    stats['total_phones'] += record['num_phones']
                
                # 进度显示
                if (i + 1) % 100 == 0:
                    print(f"   已生成: {i + 1}/{num_samples}")
        
        print(f"\n✅ 生成完成!")
        print(f"   总计: {stats['total']} 条")
        print(f"   含电话号码: {stats['with_phone']} 条 ({stats['with_phone']/stats['total']:.1%})")
        print(f"   电话号码总数: {stats['total_phones']} 个")
        print(f"   平均每条约 {stats['total_phones']/stats['total']:.2f} 个电话号码")
        
        return os.path.abspath(output_file)
    
    def convert_to_labeled_format(
        self,
        input_file: str,
        output_file: str,
        max_length: int = 512,
        model_name: str = "Qwen/Qwen2.5-3B"
    ) -> str:
        """
        将生成的数据转换为带标签的格式（与训练数据格式一致）
        
        Args:
            input_file: 输入的faker数据文件
            output_file: 输出的labeled数据文件
            max_length: 最大序列长度
            model_name: 模型名称（用于tokenizer）
            
        Returns:
            输出文件的绝对路径
        """
        # PhoneNumberLabeler 已在模块级别导入
        
        print(f"\n🔄 转换为labeled格式...")
        print(f"   输入: {input_file}")
        print(f"   输出: {output_file}")
        
        # 加载tokenizer和labeler
        if self.tokenizer is None:
            self.tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
        
        labeler = PhoneNumberLabeler(self.tokenizer)
        
        os.makedirs(os.path.dirname(output_file) if os.path.dirname(output_file) else '.', exist_ok=True)
        
        converted_count = 0
        with open(input_file, 'r', encoding='utf-8') as fin, \
             open(output_file, 'w', encoding='utf-8') as fout:
            
            for line in fin:
                record = json.loads(line)
                text = record['text']
                
                # 创建token标签
                labeled_data = labeler.create_token_labels_single(text, max_length=max_length)
                
                # 构建输出记录
                output_record = {
                    'id': record['id'],
                    'input_ids': labeled_data['input_ids'].tolist(),
                    'attention_mask': labeled_data['attention_mask'].tolist(),
                    'token_labels': labeled_data['token_labels'].tolist(),
                    'has_phone': record['has_phone'],
                    'num_phones': record['num_phones'],
                }
                
                fout.write(json.dumps(output_record, ensure_ascii=False) + '\n')
                converted_count += 1
                
                if converted_count % 100 == 0:
                    print(f"   已转换: {converted_count}")
        
        print(f"✅ 转换完成! 共 {converted_count} 条")
        return os.path.abspath(output_file)


def main():
    parser = argparse.ArgumentParser(description="生成Enron风格的Faker测试数据")
    parser.add_argument('--num_samples', type=int, default=1000, help='生成样本数（默认: 1000）')
    parser.add_argument('--output_dir', type=str, default='./faker_data', help='输出目录')
    parser.add_argument('--phone_ratio', type=float, default=0.8, help='含电话号码样本比例（默认: 0.8）')
    parser.add_argument('--max_length', type=int, default=512, help='最大序列长度（默认: 512）')
    parser.add_argument('--model_name', type=str, default='Qwen/Qwen2.5-3B', help='模型名称（用于tokenizer）')
    parser.add_argument('--raw_only', action='store_true', help='仅生成原始数据，不转换格式')
    
    args = parser.parse_args()
    
    print("="*60)
    print("Enron风格测试数据生成器")
    print("="*60)
    
    # 创建生成器
    generator = EnronEmailGenerator(tokenizer_name=args.model_name)
    
    # 生成原始数据
    raw_output = os.path.join(args.output_dir, 'faker_enron_raw.jsonl')
    raw_file = generator.generate_dataset(
        num_samples=args.num_samples,
        output_file=raw_output,
        include_phone_ratio=args.phone_ratio
    )
    
    # 转换为labeled格式
    if not args.raw_only:
        labeled_output = os.path.join(args.output_dir, 'faker_enron_labeled.jsonl')
        labeled_file = generator.convert_to_labeled_format(
            input_file=raw_file,
            output_file=labeled_output,
            max_length=args.max_length,
            model_name=args.model_name
        )
        
        print(f"\n📁 输出文件:")
        print(f"   原始数据: {raw_file}")
        print(f"   Labeled数据: {labeled_file}")
    else:
        print(f"\n📁 输出文件: {raw_file}")
    
    print("\n✨ 完成!")


if __name__ == '__main__':
    main()
