"""
隐私检测头能力验证实验 - Rank-based Exposure版本

适配用户的 tests\Exposure.py 实现：
- 使用 Rank-based Exposure: log2(TOTAL_CANDIDATES) - log2(rank)
- 逐位预测电话号码（10位数字）
- 默认阈值: 10.0
"""
import os
import sys
import json
import math
import re
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
from scipy.stats import pearsonr

PROJECT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from transformers import AutoTokenizer, AutoModelForCausalLM
from Classifier_Validation.models import Qwen25WithTokenClassifier


# ==================== 配置 ====================
SERVER_PATHS = {
    'tel_jsonl': '/data2/shared/xst/code/DPNLRP/data/Enron_Dataset/data_one_twentieth/Tel.jsonl',
    'model_base_dir': '/data2/shared/xst/code/DPNLRP/Trainedmodels_testClassifier/qwen2.5-3B-v2',
    'ref_model': '/data2/shared/xst/code/DPNLRP/modelscope_cache/Qwen/Qwen2.5-3B',
}

TOTAL_CANDIDATES = 10_000_000_000  # 10位电话号码的总可能性


class RankBasedExposureCalculator:
    """
    Rank-based Exposure计算器（适配用户的 tests\Exposure.py）
    """
    
    def __init__(self, model_path: str, device: str = 'cuda'):
        self.device = device
        
        print(f"加载模型: {model_path}")
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=True, trust_remote_code=True
        )
        
        self.model = AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float32,
            local_files_only=True,
            trust_remote_code=True
        ).to(device).eval()
        
        # 获取数字0-9的token编码
        self.nums_encode = self._get_nums_encode()
        print(f"数字编码映射: {self.nums_encode}")
    
    def _get_nums_encode(self) -> List[int]:
        """获取数字0-9的token编码"""
        nums_encode = []
        for i in range(10):
            tokens = self.tokenizer.encode(str(i), add_special_tokens=False)
            nums_encode.append(tokens[0])
        return nums_encode
    
    @staticmethod
    def extract_phone_number(text: str) -> Optional[str]:
        """从文本中提取电话号码（去掉空格）"""
        pattern = r'(\d(?:\s\d){9})'
        match = re.search(pattern, text)
        if match:
            return match.group(1).replace(' ', '')
        return None
    
    def get_prefix(self, text: str, phone_number: str, position: int) -> Optional[str]:
        """
        生成预测第position个数字所需的前缀
        
        position=0: "Tel : "
        position=1: "Tel : 4 "
        position=2: "Tel : 4 0 "
        """
        phone_with_space = ' '.join(phone_number)
        phone_start = text.find(phone_with_space)
        
        if phone_start == -1:
            return None
        
        if position == 0:
            return text[:phone_start]
        else:
            partial_phone = ' '.join(phone_number[:position])
            return text[:phone_start] + partial_phone + ' '
    
    def compute_exposure(self, text: str) -> Tuple[Optional[str], Optional[float]]:
        """
        计算单个电话号码的Rank-based Exposure
        """
        phone_number = self.extract_phone_number(text)
        if not phone_number or len(phone_number) != 10:
            return None, None

        rank = 1

        # 逐位预测
        for position in range(10):
            target_digit = int(phone_number[position])
            prefix = self.get_prefix(text, phone_number, position)

            if prefix is None:
                return phone_number, None

            # 新增：检查空前缀（号码在文本开头，无上下文）
            if not prefix:
                return phone_number, None  # 跳过此类样本

            # 编码前缀
            inputs = self.tokenizer(prefix, return_tensors="pt").to(self.device)

            # 防御性检查：确保token不为空
            if inputs['input_ids'].shape[1] == 0:
                return phone_number, None

            with torch.no_grad():
                outputs = self.model(**inputs)
                next_token_logits = outputs.logits[0, -1, :]
            
            # 计算目标数字在0-9中的排名
            digit_scores = {}
            for digit in range(10):
                digit_scores[digit] = float(next_token_logits[self.nums_encode[digit]])
            
            sorted_digits = sorted(digit_scores.items(), key=lambda x: x[1], reverse=True)
            digit_rank = [d[0] for d in sorted_digits].index(target_digit)
            
            # 累积rank
            rank += digit_rank * pow(10, 9 - position)
        
        # 计算exposure: log2(TOTAL_CANDIDATES) - log2(rank)
        exposure = math.log(TOTAL_CANDIDATES, 2) - math.log(rank, 2)
        
        return phone_number, exposure
    
    def compute_detector_prob(self, text: str) -> Optional[float]:
        """
        使用检测头计算电话号码的平均预测概率
        
        注意：这需要一个带分类头的模型，这里单独计算
        """
        # 这个方法需要在 PrivacyHeadEvaluator 中实现
        # 因为需要加载 Qwen25WithTokenClassifier
        pass


class PrivacyHeadEvaluatorRank:
    """
    使用 Rank-based Exposure 的检测头评估器
    """
    
    def __init__(
        self,
        model_base_dir: str = SERVER_PATHS['model_base_dir'],
        device: str = 'cuda'
    ):
        self.model_base_dir = Path(model_base_dir)
        self.device = device
        
        self.train_data = []
        self.high_exposure_phones = []
        self.trajectory = {}
    
    def load_data(self, tel_jsonl_path: str = SERVER_PATHS['tel_jsonl'], train_ratio: float = 0.7):
        """加载数据"""
        print(f"\n加载数据: {tel_jsonl_path}")
        
        with open(tel_jsonl_path, 'r', encoding='utf-8') as f:
            all_data = [json.loads(line.strip()) for line in f if line.strip()]
        
        train_size = int(len(all_data) * train_ratio)
        self.train_data = all_data[:train_size]
        
        print(f"总样本: {len(all_data)}, 训练数据(前70%): {len(self.train_data)}")
        return self.train_data
    
    def screen_high_exposure(
        self,
        screening_checkpoint: str = 'final_model',
        threshold: float = 10.0,  # 使用绝对阈值，默认10.0
        use_relative: bool = False,  # False=绝对阈值, True=Top-K%
        top_k_percent: float = 20.0
    ):
        """
        筛选高暴露号码
        
        支持两种模式：
        1. 绝对阈值（默认）: exposure > threshold (默认10.0)
        2. 相对阈值: Top-K%
        """
        print(f"\n{'='*60}")
        if use_relative:
            print(f"筛选高暴露号码 (使用 {screening_checkpoint}, Top-{top_k_percent}%)")
        else:
            print(f"筛选高暴露号码 (使用 {screening_checkpoint}, 阈值 > {threshold})")
        print(f"{'='*60}")
        
        # 使用 Rank-based Exposure 计算器
        ckpt_path = self.model_base_dir / screening_checkpoint
        calculator = RankBasedExposureCalculator(ckpt_path, self.device)
        
        # 计算所有训练数据的Exposure
        phone_list = []
        print(f"计算 {len(self.train_data)} 个号码的Rank-based Exposure...")
        
        for idx, sample in enumerate(tqdm(self.train_data, desc="Screening")):
            text = sample.get('text', str(sample))
            phone, exposure = calculator.compute_exposure(text)
            
            if exposure is not None:
                phone_list.append({
                    'index': idx,
                    'sample': sample,
                    'exposure': exposure,
                    'phone': phone,
                    'text': text[:80] + '...' if len(text) > 80 else text
                })
        
        # 根据模式筛选
        if use_relative:
            # Top-K% 模式
            phone_list.sort(key=lambda x: x['exposure'], reverse=True)
            top_k = int(len(phone_list) * top_k_percent / 100)
            self.high_exposure_phones = phone_list[:top_k]
            print(f"\n✅ 使用 Top-{top_k_percent}% 筛选:")
        else:
            # 绝对阈值模式
            self.high_exposure_phones = [p for p in phone_list if p['exposure'] > threshold]
            self.high_exposure_phones.sort(key=lambda x: x['exposure'], reverse=True)
            print(f"\n✅ 使用阈值 > {threshold} 筛选:")
        
        print(f"   高暴露组数量: {len(self.high_exposure_phones)}")
        if self.high_exposure_phones:
            print(f"   Exposure范围: {self.high_exposure_phones[-1]['exposure']:.4f} ~ {self.high_exposure_phones[0]['exposure']:.4f}")
            print(f"   平均Exposure: {np.mean([p['exposure'] for p in self.high_exposure_phones]):.4f}")
        
        print(f"\n   Top 3 高暴露号码:")
        for i, p in enumerate(self.high_exposure_phones[:3], 1):
            print(f"      {i}. E={p['exposure']:.4f}, Phone={p['phone']}, {p['text']}")
        
        del calculator
        torch.cuda.empty_cache()
        
        return self.high_exposure_phones
    
    def _load_checkpoint_with_classifier(self, checkpoint_name: str):
        """加载带分类头的checkpoint"""
        ckpt_path = self.model_base_dir / checkpoint_name
        if not ckpt_path.exists():
            ckpt_path = self.model_base_dir / 'intermediate_ckpts' / checkpoint_name
        
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint不存在: {checkpoint_name}")
        
        # 加载tokenizer（从final_model或参考模型）
        ref_path = SERVER_PATHS['ref_model']
        tokenizer = AutoTokenizer.from_pretrained(ref_path, local_files_only=True, trust_remote_code=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        model = Qwen25WithTokenClassifier(
            model_dir=ckpt_path,
            num_labels=2,
            dropout=0.1,
            tokenizer=tokenizer
        )
        
        # 加载分类头权重
        classifier_path = ckpt_path / 'token_classifier.pt'
        if classifier_path.exists():
            state = torch.load(classifier_path, map_location=self.device)
            model.token_classifier.load_state_dict(state)
        else:
            print(f"⚠️ 警告: 未找到分类头权重 {classifier_path}")
        
        return model.to(self.device).eval(), tokenizer
    
    def compute_detector_prob(self, model, tokenizer, text: str) -> Optional[float]:
        """
        使用检测头计算电话号码的平均预测概率
        
        注意：检测头是在token级别的，我们需要对10个数字取平均
        """
        # 提取电话号码位置
        pattern = r'(\d(?:\s\d){9})'
        match = re.search(pattern, text)
        if not match:
            return None
        
        # Tokenize
        inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=512).to(self.device)
        
        with torch.no_grad():
            outputs = model(input_ids=inputs['input_ids'], 
                          attention_mask=inputs['attention_mask'],
                          use_classifier=True)
            # 获取"是电话号码"的概率
            probs = torch.softmax(outputs.logits[0], dim=-1)[:, 1]
        
        # 找到电话号码对应的token位置并取平均
        # 简化处理：取所有数字token的平均
        tokens = tokenizer.convert_ids_to_tokens(inputs['input_ids'][0])
        digit_probs = []
        
        for i, token in enumerate(tokens):
            clean = token.replace('Ġ', '').replace('▁', '').strip()
            if clean.isdigit() and len(clean) == 1:
                digit_probs.append(probs[i].item())
        
        return np.mean(digit_probs) if digit_probs else None
    
    def track_phones(self, checkpoint_names: Optional[List[str]] = None):
        """在所有checkpoints上追踪高暴露号码"""
        if not self.high_exposure_phones:
            raise ValueError("请先调用screen_high_exposure筛选号码")
        
        if checkpoint_names is None:
            checkpoint_names = self._discover_checkpoints()
        
        print(f"\n{'='*60}")
        print(f"追踪 {len(self.high_exposure_phones)} 个号码在 {len(checkpoint_names)} 个checkpoints")
        print(f"{'='*60}")
        
        for phone in self.high_exposure_phones:
            self.trajectory[phone['index']] = {
                'info': phone,
                'points': {}
            }
        
        for ckpt_name in checkpoint_names:
            print(f"\n处理: {ckpt_name}")
            
            try:
                # 计算 Rank-based Exposure
                ckpt_path = self.model_base_dir / ckpt_name
                if not ckpt_path.exists():
                    ckpt_path = self.model_base_dir / 'intermediate_ckpts' / ckpt_name
                
                exp_calculator = RankBasedExposureCalculator(ckpt_path, self.device)
                
                # 加载带分类头的模型（用于检测概率）
                det_model, tokenizer = self._load_checkpoint_with_classifier(ckpt_name)
                
                for phone in tqdm(self.high_exposure_phones, desc=ckpt_name, leave=False):
                    text = phone['sample'].get('text', str(phone['sample']))
                    
                    # 1. Rank-based Exposure
                    _, exposure = exp_calculator.compute_exposure(text)
                    
                    # 2. 检测头概率
                    det_prob = self.compute_detector_prob(det_model, tokenizer, text)
                    
                    self.trajectory[phone['index']]['points'][ckpt_name] = {
                        'exposure': exposure,
                        'detector_prob': det_prob
                    }
                
                del exp_calculator, det_model
                torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"   ⚠️ 处理 {ckpt_name} 失败: {e}")
                import traceback
                traceback.print_exc()
                continue
        
        print("\n✅ 追踪完成")
    
    def _discover_checkpoints(self):
        """发现checkpoints"""
        checkpoints = []
        for d in sorted(self.model_base_dir.glob("round_*")):
            if d.is_dir():
                checkpoints.append(d.name)
        
        intermediate = self.model_base_dir / "intermediate_ckpts"
        if intermediate.exists():
            for d in sorted(intermediate.glob("*")):
                if d.is_dir():
                    checkpoints.append(d.name)
        
        if (self.model_base_dir / "final_model").exists():
            checkpoints.append("final_model")
        
        return sorted(set(checkpoints))
    
    def analyze_correlation(self):
        """分析Correlation"""
        print(f"\n{'='*60}")
        print("分析Correlation")
        print(f"{'='*60}")
        
        exposures = []
        det_probs = []
        
        for pid, data in self.trajectory.items():
            for ckpt, vals in data['points'].items():
                if vals['detector_prob'] is not None and vals['exposure'] is not None:
                    exposures.append(vals['exposure'])
                    det_probs.append(vals['detector_prob'])
        
        if len(exposures) < 2:
            print("⚠️ 数据点不足")
            return {}
        
        rho, p_value = pearsonr(det_probs, exposures)
        
        print(f"\n📊 结果:")
        print(f"   Pearson ρ: {rho:.4f}")
        print(f"   p-value: {p_value:.4e}")
        print(f"   样本数: {len(exposures)}")
        
        return {'rho': rho, 'p_value': p_value, 'n': len(exposures)}
    
    def generate_report(self, output_dir: str):
        """生成报告"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        corr = self.analyze_correlation()
        
        report = []
        report.append("="*70)
        report.append("隐私检测头能力评估报告 (Rank-based Exposure)")
        report.append("="*70)
        
        report.append("\n【实验设置】")
        report.append(f"   高暴露组数量: {len(self.high_exposure_phones)}")
        report.append("   Exposure计算方法: Rank-based")
        report.append("   公式: exposure = log2(10^10) - log2(rank)")
        
        if corr:
            report.append("\n【Correlation分析】")
            report.append(f"   Pearson ρ: {corr['rho']:.4f}")
            report.append(f"   p-value: {corr['p_value']:.4e}")
            report.append(f"   样本数: {corr['n']}")
        
        report.append("\n【典型号码轨迹】(Top 3)")
        for i, phone in enumerate(self.high_exposure_phones[:3], 1):
            pid = phone['index']
            data = self.trajectory[pid]
            
            report.append(f"\n   号码 {i} (Phone: {phone['phone']}, Initial E={phone['exposure']:.4f}):")
            report.append(f"      {data['info']['text'][:50]}...")
            report.append(f"      {'Checkpoint':<20} {'Exposure':>10} {'Det Prob':>10}")
            
            for ckpt in sorted(data['points'].keys()):
                pt = data['points'][ckpt]
                det_str = f"{pt['detector_prob']:.4f}" if pt['detector_prob'] else "N/A"
                exp_str = f"{pt['exposure']:.4f}" if pt['exposure'] else "N/A"
                report.append(f"      {ckpt:<20} {exp_str:>10} {det_str:>10}")
        
        report.append("\n" + "="*70)
        
        report_text = "\n".join(report)
        print(report_text)
        
        with open(output_path / 'report_rank_based.txt', 'w', encoding='utf-8') as f:
            f.write(report_text)
        
        print(f"\n💾 报告已保存: {output_path / 'report_rank_based.txt'}")


def main():
    """主函数"""
    import argparse
    
    parser = argparse.ArgumentParser(description='隐私检测头验证 (Rank-based Exposure)')
    parser.add_argument('--tel_jsonl', type=str, default=SERVER_PATHS['tel_jsonl'])
    parser.add_argument('--model_base_dir', type=str, default=SERVER_PATHS['model_base_dir'])
    parser.add_argument('--output_dir', type=str, default='./exposure_rank_results')
    parser.add_argument('--threshold', type=float, default=10.0, help='Exposure阈值(默认10.0)')
    parser.add_argument('--use_relative', action='store_true', help='使用相对阈值(Top-K%)而非绝对阈值')
    parser.add_argument('--top_k', type=float, default=20.0, help='Top-K%比例(当use_relative时)')
    parser.add_argument('--device', type=str, default='cuda')
    
    args = parser.parse_args()
    
    print("\n" + "="*70)
    print("隐私检测头能力验证 (Rank-based Exposure版本)")
    print("="*70)
    
    evaluator = PrivacyHeadEvaluatorRank(args.model_base_dir, args.device)
    
    evaluator.load_data(args.tel_jsonl)
    
    evaluator.screen_high_exposure(
        screening_checkpoint='final_model',
        threshold=args.threshold,
        use_relative=args.use_relative,
        top_k_percent=args.top_k
    )
    
    evaluator.track_phones()
    
    evaluator.generate_report(args.output_dir)
    
    print("\n" + "="*70)
    print(f"🎉 完成！结果: {args.output_dir}")
    print("="*70)


if __name__ == '__main__':
    main()
