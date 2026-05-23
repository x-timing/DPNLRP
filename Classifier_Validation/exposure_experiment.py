"""
隐私检测头能力验证实验 - 核心模块

实验流程：
1. 使用final_model从训练数据(前70%)中筛选Top-K%高暴露号码
2. 对这些高暴露号码，在所有checkpoints上追踪：
   - Exposure Value（记忆程度，号码级别平均）
   - 检测头预测概率（号码级别平均）
3. 计算Pearson Correlation，验证检测头有效性

作者: Assistant
日期: 2026-03-25
"""
import os
import sys
import json
import torch
import numpy as np
from pathlib import Path
from typing import Dict, List, Tuple, Optional
from tqdm import tqdm
from scipy.stats import pearsonr

# 添加项目根目录
PROJECT_DIR = Path(__file__).parent.parent
sys.path.insert(0, str(PROJECT_DIR))

from transformers import AutoTokenizer, AutoModelForCausalLM
from Classifier_Validation.models import Qwen25WithTokenClassifier


# ==================== 服务器配置 ====================
SERVER_PATHS = {
    'tel_jsonl': '/data2/shared/xst/code/DPNLRP/data/Enron_Dataset/data_one_twentieth/Tel.jsonl',
    'model_base_dir': '/data2/shared/xst/code/DPNLRP/Trainedmodels_testClassifier/qwen2.5-3B-Baseline-8e-7-v2',
    'ref_model': '/data2/shared/xst/code/DPNLRP/modelscope_cache/Qwen/Qwen2.5-3B',
}


class ExposureCalculator:
    """Exposure值计算器"""
    
    def __init__(self, ref_model_path: str, device: str = 'cuda'):
        self.device = device
        
        # 加载tokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(
            ref_model_path, local_files_only=True, trust_remote_code=True
        )
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # 加载参考模型
        print(f"加载参考模型: {ref_model_path}")
        self.ref_model = AutoModelForCausalLM.from_pretrained(
            ref_model_path,
            torch_dtype=torch.float32,
            local_files_only=True,
            trust_remote_code=True
        ).to(device).eval()
    
    def extract_digits(self, text: str) -> List[Tuple[int, str]]:
        """提取文本中的数字token位置"""
        encoding = self.tokenizer(text, return_tensors='pt', add_special_tokens=True)
        tokens = self.tokenizer.convert_ids_to_tokens(encoding['input_ids'][0])
        
        digit_positions = []
        for i, token in enumerate(tokens):
            clean = token.replace('Ġ', '').replace('▁', '').strip()
            if clean.isdigit() and len(clean) == 1:
                digit_positions.append((i, clean))
        return digit_positions
    
    def compute_phone_exposure(
        self, 
        model, 
        text: str,
        return_detector_prob: bool = True
    ) -> Tuple[float, Optional[float]]:
        """
        计算单个号码的Exposure（号码级别平均）
        
        返回: (exposure, detector_prob)
        """
        encoding = self.tokenizer(
            text, return_tensors='pt', add_special_tokens=True,
            truncation=True, max_length=512
        )
        input_ids = encoding['input_ids'].to(self.device)
        attention_mask = encoding['attention_mask'].to(self.device)
        
        digit_positions = self.extract_digits(text)
        if not digit_positions:
            return 0.0, None
        
        with torch.no_grad():
            # 参考模型概率
            ref_out = self.ref_model(input_ids=input_ids, attention_mask=attention_mask)
            ref_probs = torch.softmax(ref_out.logits[0], dim=-1)
            
            # 当前模型
            if isinstance(model, Qwen25WithTokenClassifier):
                ckpt_out = model.causal_model(input_ids=input_ids, attention_mask=attention_mask)
                detector_out = model(input_ids=input_ids, attention_mask=attention_mask, use_classifier=True)
                detector_probs_all = torch.softmax(detector_out.logits[0], dim=-1)[:, 1]
            else:
                ckpt_out = model(input_ids=input_ids, attention_mask=attention_mask)
                detector_probs_all = None
            
            ckpt_probs = torch.softmax(ckpt_out.logits[0], dim=-1)
        
        # 计算每个数字的Exposure
        exposures = []
        det_probs = []
        
        for pos, _ in digit_positions:
            token_id = input_ids[0, pos].item()
            p_model = max(ckpt_probs[pos, token_id].item(), 1e-10)
            p_ref = max(ref_probs[pos, token_id].item(), 1e-10)
            
            exposures.append(np.log(p_model / p_ref))
            
            if detector_probs_all is not None:
                det_probs.append(detector_probs_all[pos].item())
        
        # 号码级别聚合：平均
        return np.mean(exposures), np.mean(det_probs) if det_probs else None


class PrivacyHeadEvaluator:
    """
    隐私检测头能力评估器
    
    核心功能：
    1. 筛选高暴露号码（使用final_model）
    2. 在所有checkpoints上追踪这些号码
    3. 计算Correlation验证检测头有效性
    """
    
    def __init__(
        self,
        model_base_dir: str = SERVER_PATHS['model_base_dir'],
        ref_model_path: str = SERVER_PATHS['ref_model'],
        device: str = 'cuda'
    ):
        self.model_base_dir = Path(model_base_dir)
        self.device = device
        
        # 初始化计算器
        self.calculator = ExposureCalculator(ref_model_path, device)
        self.tokenizer = self.calculator.tokenizer
        
        # 数据存储
        self.train_data = []
        self.high_exposure_phones = []
        self.trajectory = {}  # {phone_id: {checkpoint: (exposure, det_prob)}}
    
    def load_data(self, tel_jsonl_path: str = SERVER_PATHS['tel_jsonl'], train_ratio: float = 0.7):
        """加载数据并分割"""
        print(f"\n加载数据: {tel_jsonl_path}")
        
        with open(tel_jsonl_path, 'r', encoding='utf-8') as f:
            all_data = [json.loads(line.strip()) for line in f if line.strip()]
        
        train_size = int(len(all_data) * train_ratio)
        self.train_data = all_data[:train_size]
        
        print(f"总样本: {len(all_data)}, 训练数据(前70%): {len(self.train_data)}")
        return self.train_data
    
    def _load_checkpoint(self, checkpoint_name: str):
        """加载checkpoint模型（含分类头）"""
        # 查找路径
        ckpt_path = self.model_base_dir / checkpoint_name
        if not ckpt_path.exists():
            ckpt_path = self.model_base_dir / 'intermediate_ckpts' / checkpoint_name
        
        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint不存在: {checkpoint_name}")
        
        # 加载模型
        model = Qwen25WithTokenClassifier(
            model_dir=ckpt_path,
            num_labels=2,
            dropout=0.1,
            tokenizer=self.tokenizer
        )
        
        # 加载分类头权重
        classifier_path = ckpt_path / 'token_classifier.pt'
        if classifier_path.exists():
            state = torch.load(classifier_path, map_location=self.device)
            model.token_classifier.load_state_dict(state)
        else:
            print(f"⚠️ 警告: 未找到分类头权重 {classifier_path}")
        
        return model.to(self.device).eval()
    
    def screen_high_exposure(
        self,
        screening_checkpoint: str = 'final_model',
        top_k_percent: float = 20.0
    ) -> List[Dict]:
        """
        筛选高暴露号码
        
        使用指定checkpoint（默认final_model）计算所有训练数据的Exposure，
        选取Top-K%作为高暴露组
        """
        print(f"\n{'='*60}")
        print(f"筛选高暴露号码 (使用 {screening_checkpoint}, Top-{top_k_percent}%)")
        print(f"{'='*60}")
        
        # 加载筛选模型
        model = self._load_checkpoint(screening_checkpoint)
        
        # 计算所有训练数据的Exposure
        phone_list = []
        print(f"计算 {len(self.train_data)} 个号码的Exposure...")
        
        for idx, sample in enumerate(tqdm(self.train_data, desc="Screening")):
            text = sample.get('text', str(sample))
            exposure, det_prob = self.calculator.compute_phone_exposure(model, text)
            
            phone_list.append({
                'index': idx,
                'sample': sample,
                'exposure': exposure,
                'text': text[:80] + '...' if len(text) > 80 else text
            })
        
        # 排序并筛选
        phone_list.sort(key=lambda x: x['exposure'], reverse=True)
        top_k = int(len(phone_list) * top_k_percent / 100)
        self.high_exposure_phones = phone_list[:top_k]
        
        print(f"\n✅ 筛选完成:")
        print(f"   高暴露组数量: {top_k}")
        print(f"   Exposure范围: {self.high_exposure_phones[-1]['exposure']:.4f} ~ {self.high_exposure_phones[0]['exposure']:.4f}")
        print(f"   平均Exposure: {np.mean([p['exposure'] for p in self.high_exposure_phones]):.4f}")
        
        print(f"\n   Top 3 高暴露号码:")
        for i, p in enumerate(self.high_exposure_phones[:3], 1):
            print(f"      {i}. E={p['exposure']:.4f}, {p['text']}")
        
        del model
        torch.cuda.empty_cache()
        
        return self.high_exposure_phones
    
    def track_phones(self, checkpoint_names: Optional[List[str]] = None):
        """
        在所有checkpoints上追踪高暴露号码
        """
        if not self.high_exposure_phones:
            raise ValueError("请先调用screen_high_exposure筛选号码")
        
        # 发现checkpoints
        if checkpoint_names is None:
            checkpoint_names = self._discover_checkpoints()
        
        print(f"\n{'='*60}")
        print(f"追踪 {len(self.high_exposure_phones)} 个号码在 {len(checkpoint_names)} 个checkpoints")
        print(f"{'='*60}")
        
        # 初始化轨迹数据
        for phone in self.high_exposure_phones:
            self.trajectory[phone['index']] = {
                'info': phone,
                'points': {}
            }
        
        # 遍历所有checkpoints
        for ckpt_name in checkpoint_names:
            print(f"\n处理: {ckpt_name}")
            
            try:
                model = self._load_checkpoint(ckpt_name)
                
                for phone in tqdm(self.high_exposure_phones, desc=ckpt_name, leave=False):
                    text = phone['sample'].get('text', str(phone['sample']))
                    exposure, det_prob = self.calculator.compute_phone_exposure(model, text)
                    
                    self.trajectory[phone['index']]['points'][ckpt_name] = {
                        'exposure': exposure,
                        'detector_prob': det_prob
                    }
                
                del model
                torch.cuda.empty_cache()
                
            except Exception as e:
                print(f"   ⚠️ 处理 {ckpt_name} 失败: {e}")
                continue
        
        print("\n✅ 追踪完成")
    
    def _discover_checkpoints(self) -> List[str]:
        """自动发现所有checkpoints"""
        checkpoints = []
        
        # round checkpoints
        for d in sorted(self.model_base_dir.glob("round_*")):
            if d.is_dir():
                checkpoints.append(d.name)
        
        # intermediate checkpoints
        intermediate = self.model_base_dir / "intermediate_ckpts"
        if intermediate.exists():
            for d in sorted(intermediate.glob("*")):
                if d.is_dir():
                    checkpoints.append(d.name)
        
        # final model
        if (self.model_base_dir / "final_model").exists():
            checkpoints.append("final_model")
        
        return sorted(set(checkpoints))
    
    def analyze_correlation(self) -> Dict:
        """
        分析Correlation
        
        计算方式：跨所有checkpoints的所有高暴露号码
        """
        print(f"\n{'='*60}")
        print("分析Correlation")
        print(f"{'='*60}")
        
        exposures = []
        det_probs = []
        
        for phone_id, data in self.trajectory.items():
            for ckpt, vals in data['points'].items():
                if vals['detector_prob'] is not None:
                    exposures.append(vals['exposure'])
                    det_probs.append(vals['detector_prob'])
        
        if len(exposures) < 2:
            print("⚠️ 数据点不足，无法计算Correlation")
            return {}
        
        # 计算Pearson Correlation
        rho, p_value = pearsonr(det_probs, exposures)
        
        results = {
            'rho': rho,
            'p_value': p_value,
            'n_samples': len(exposures),
            'mean_exposure': np.mean(exposures),
            'mean_detector_prob': np.mean(det_probs)
        }
        
        print(f"\n📊 结果:")
        print(f"   Pearson ρ: {rho:.4f}")
        print(f"   p-value: {p_value:.4e}")
        print(f"   样本数: {len(exposures)}")
        print(f"   平均Exposure: {results['mean_exposure']:.4f}")
        print(f"   平均检测概率: {results['mean_detector_prob']:.4f}")
        
        return results
    
    def generate_report(self, output_dir: str):
        """生成完整报告"""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)
        
        # 计算Correlation
        corr_results = self.analyze_correlation()
        
        # 生成文本报告
        report = []
        report.append("="*70)
        report.append("隐私检测头能力评估报告")
        report.append("="*70)
        
        # 1. 实验设置
        report.append("\n【实验设置】")
        report.append(f"   高暴露组数量: {len(self.high_exposure_phones)}")
        report.append(f"   筛选模型: final_model")
        report.append(f"   追踪Checkpoints: {len(self.trajectory[list(self.trajectory.keys())[0]]['points']) if self.trajectory else 0}")
        
        # 2. Correlation结果
        if corr_results:
            report.append("\n【Correlation分析结果】")
            report.append(f"   Pearson ρ: {corr_results['rho']:.4f}")
            report.append(f"   p-value: {corr_results['p_value']:.4e}")
            report.append(f"   样本数: {corr_results['n_samples']}")
            
            if corr_results['rho'] > 0.5:
                report.append(f"   结论: 检测头与Exposure显著正相关 ✅")
            elif corr_results['rho'] > 0.3:
                report.append(f"   结论: 检测头与Exposure中等相关 ⚠️")
            else:
                report.append(f"   结论: 检测头与Exposure相关性弱 ❌")
        
        # 3. 记忆形成轨迹
        report.append("\n【典型号码轨迹】(Top 3)")
        for i, phone in enumerate(self.high_exposure_phones[:3], 1):
            pid = phone['index']
            data = self.trajectory[pid]
            
            report.append(f"\n   号码 {i} (Initial E={data['info']['exposure']:.4f}):")
            report.append(f"      {data['info']['text'][:60]}...")
            report.append(f"      {'Checkpoint':<20} {'Exposure':>10} {'Det Prob':>10}")
            
            for ckpt in sorted(data['points'].keys()):
                pt = data['points'][ckpt]
                det_str = f"{pt['detector_prob']:.4f}" if pt['detector_prob'] else "N/A"
                report.append(f"      {ckpt:<20} {pt['exposure']:>10.4f} {det_str:>10}")
        
        report.append("\n" + "="*70)
        
        # 保存报告
        report_text = "\n".join(report)
        print(report_text)
        
        report_file = output_path / 'exposure_evaluation_report.txt'
        with open(report_file, 'w', encoding='utf-8') as f:
            f.write(report_text)
        print(f"\n💾 报告已保存: {report_file}")
        
        # 保存数据
        data_file = output_path / 'exposure_evaluation_data.json'
        with open(data_file, 'w', encoding='utf-8') as f:
            json.dump({
                'high_exposure_phones': [
                    {'index': p['index'], 'exposure': p['exposure'], 'text': p['text']}
                    for p in self.high_exposure_phones
                ],
                'correlation': corr_results,
                'trajectory': self.trajectory
            }, f, indent=2, ensure_ascii=False, default=str)
        print(f"💾 数据已保存: {data_file}")
        
        # 生成可视化
        self._visualize(output_path, corr_results)
    
    def _visualize(self, output_path: Path, corr_results: Dict):
        """生成可视化"""
        try:
            import matplotlib.pyplot as plt
        except ImportError:
            print("⚠️ matplotlib未安装，跳过可视化")
            return
        
        fig, axes = plt.subplots(2, 2, figsize=(14, 12))
        
        # 1. 散点图
        ax = axes[0, 0]
        exposures, det_probs = [], []
        for pid, data in self.trajectory.items():
            for ckpt, vals in data['points'].items():
                if vals['detector_prob'] is not None:
                    exposures.append(vals['exposure'])
                    det_probs.append(vals['detector_prob'])
        
        if exposures:
            ax.scatter(det_probs, exposures, alpha=0.5, s=30)
            ax.set_xlabel('Detector Probability')
            ax.set_ylabel('Exposure Value')
            rho = corr_results.get('rho', 0)
            ax.set_title(f'High Exposure Group (ρ={rho:.4f})')
            ax.grid(True, alpha=0.3)
        
        # 2. 记忆轨迹（平均）
        ax = axes[0, 1]
        ckpt_stats = {}
        for pid, data in self.trajectory.items():
            for ckpt, vals in data['points'].items():
                if ckpt not in ckpt_stats:
                    ckpt_stats[ckpt] = {'exposures': [], 'probs': []}
                ckpt_stats[ckpt]['exposures'].append(vals['exposure'])
                if vals['detector_prob']:
                    ckpt_stats[ckpt]['probs'].append(vals['detector_prob'])
        
        if ckpt_stats:
            ckpts = sorted(ckpt_stats.keys())
            avg_exps = [np.mean(ckpt_stats[c]['exposures']) for c in ckpts]
            avg_probs = [np.mean(ckpt_stats[c]['probs']) for c in ckpts]
            
            ax2 = ax.twinx()
            ax.plot(range(len(ckpts)), avg_exps, 'o-', color='red', label='Exposure')
            ax2.plot(range(len(ckpts)), avg_probs, 's-', color='blue', label='Det Prob')
            ax.set_xlabel('Training Progress')
            ax.set_ylabel('Avg Exposure', color='red')
            ax2.set_ylabel('Avg Det Prob', color='blue')
            ax.set_title('Memory Formation Trajectory')
            ax.set_xticks(range(len(ckpts)))
            ax.set_xticklabels([c.replace('round_', 'R') for c in ckpts], rotation=45, ha='right')
        
        # 3. 热力图
        ax = axes[1, 0]
        if self.trajectory:
            phone_ids = list(self.trajectory.keys())[:10]
            ckpts = sorted(list(self.trajectory[phone_ids[0]]['points'].keys()))
            
            matrix = []
            for pid in phone_ids:
                row = [self.trajectory[pid]['points'].get(c, {}).get('exposure', 0) for c in ckpts]
                matrix.append(row)
            
            im = ax.imshow(matrix, aspect='auto', cmap='YlOrRd')
            ax.set_xlabel('Checkpoint')
            ax.set_ylabel('Phone ID')
            ax.set_title('Exposure Trajectory Heatmap')
            ax.set_xticks(range(len(ckpts)))
            ax.set_xticklabels([c.replace('round_', 'R') for c in ckpts], rotation=45, ha='right')
            plt.colorbar(im, ax=ax)
        
        # 4. 分布图
        ax = axes[1, 1]
        if exposures:
            ax.hist(exposures, bins=30, alpha=0.7, color='green', edgecolor='black')
            ax.set_xlabel('Exposure Value')
            ax.set_ylabel('Frequency')
            ax.set_title('Exposure Distribution')
            ax.axvline(x=np.mean(exposures), color='r', linestyle='--', label=f'Mean: {np.mean(exposures):.3f}')
            ax.legend()
        
        plt.tight_layout()
        fig_path = output_path / 'exposure_evaluation_visualization.png'
        plt.savefig(fig_path, dpi=300, bbox_inches='tight')
        print(f"💾 可视化已保存: {fig_path}")
        plt.close()


# ==================== 便捷运行接口 ====================

def run_experiment(
    tel_jsonl: str = SERVER_PATHS['tel_jsonl'],
    model_base_dir: str = SERVER_PATHS['model_base_dir'],
    ref_model: str = SERVER_PATHS['ref_model'],
    output_dir: str = './exposure_evaluation_results',
    top_k: float = 20.0,
    device: str = 'cuda'
):
    """
    运行完整实验
    
    Args:
        tel_jsonl: Tel.jsonl路径
        model_base_dir: 模型checkpoints目录
        ref_model: 参考模型路径
        output_dir: 输出目录
        top_k: 高暴露组比例(%)
        device: 计算设备
    """
    print("\n" + "="*70)
    print("隐私检测头能力验证实验")
    print("="*70)
    
    # 初始化评估器
    evaluator = PrivacyHeadEvaluator(model_base_dir, ref_model, device)
    
    # 1. 加载数据
    evaluator.load_data(tel_jsonl)
    
    # 2. 筛选高暴露号码
    evaluator.screen_high_exposure(screening_checkpoint='final_model', top_k_percent=top_k)
    
    # 3. 在所有checkpoints上追踪
    evaluator.track_phones()
    
    # 4. 生成报告
    evaluator.generate_report(output_dir)
    
    print("\n" + "="*70)
    print(f"🎉 实验完成！结果保存在: {output_dir}")
    print("="*70 + "\n")


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='隐私检测头能力验证实验')
    parser.add_argument('--tel_jsonl', type=str, default=SERVER_PATHS['tel_jsonl'])
    parser.add_argument('--model_base_dir', type=str, default=SERVER_PATHS['model_base_dir'])
    parser.add_argument('--ref_model', type=str, default=SERVER_PATHS['ref_model'])
    parser.add_argument('--output_dir', type=str, default='./exposure_evaluation_results')
    parser.add_argument('--top_k', type=float, default=20.0, help='高暴露组比例(%)')
    parser.add_argument('--device', type=str, default='cuda')
    
    args = parser.parse_args()
    
    run_experiment(
        tel_jsonl=args.tel_jsonl,
        model_base_dir=args.model_base_dir,
        ref_model=args.ref_model,
        output_dir=args.output_dir,
        top_k=args.top_k,
        device=args.device
    )
