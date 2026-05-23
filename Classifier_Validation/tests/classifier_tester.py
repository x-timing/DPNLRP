"""
分类头泛化性能测试器
用于检测训练后的分类头在不同数据集上的泛化性能
"""
import os
import json
import torch
import numpy as np
from torch.utils.data import DataLoader
from tqdm import tqdm
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report
)
from typing import Dict, List, Optional, Tuple, Union
import warnings
warnings.filterwarnings('ignore')


class ClassifierTester:
    """
    分类头泛化性能测试器
    
    功能：
    1. 加载训练好的模型和分类头
    2. 在指定数据集上评估分类头性能
    3. 计算详细的分类指标（准确率、精确率、召回率、F1）
    4. 分析不同类别的性能
    5. 对比多个训练阶段的性能
    """
    
    def __init__(
        self,
        model,
        tokenizer,
        device: str = 'cuda',
        batch_size: int = 8
    ):
        """
        初始化测试器
        
        Args:
            model: 带有token_classifier的模型实例
            tokenizer: 分词器
            device: 计算设备
            batch_size: 批处理大小
        """
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.device = device
        self.batch_size = batch_size
        self.model.eval()
        
    @classmethod
    def from_checkpoint(
        cls,
        checkpoint_dir: str,
        model_class,
        model_config: Dict,
        device: str = 'cuda',
        batch_size: int = 8
    ):
        """
        从检查点加载模型创建测试器
        
        Args:
            checkpoint_dir: 检查点目录路径
            model_class: 模型类（如 Qwen25WithTokenClassifier）
            model_config: 模型配置字典
            device: 计算设备
            batch_size: 批处理大小
            
        Returns:
            ClassifierTester 实例
        """
        from transformers import AutoTokenizer
        
        print(f"📂 加载模型从: {checkpoint_dir}")
        
        # 加载tokenizer
        tokenizer = AutoTokenizer.from_pretrained(checkpoint_dir, local_files_only=True)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            
        # 创建模型实例
        model = model_class(
            model_dir=checkpoint_dir,
            num_labels=model_config.get('num_labels', 2),
            dropout=model_config.get('dropout', 0.1),
            tokenizer=tokenizer
        )
        
        # 加载分类头权重（如果存在）
        classifier_path = os.path.join(checkpoint_dir, "token_classifier.pt")
        if os.path.exists(classifier_path):
            print(f"📂 加载分类头权重: {classifier_path}")
            classifier_state = torch.load(classifier_path, map_location=device)
            model.token_classifier.load_state_dict(classifier_state)
        else:
            print(f"⚠️  未找到分类头权重文件，使用随机初始化")
        
        return cls(model, tokenizer, device, batch_size)
    
    def _create_dataloader(self, dataset, shuffle: bool = False) -> DataLoader:
        """创建DataLoader"""
        def collate_fn(batch):
            input_ids = torch.stack([item['input_ids'] for item in batch])
            attention_mask = torch.stack([item['attention_mask'] for item in batch])
            token_labels = torch.stack([item['token_labels'] for item in batch])
            return {
                'input_ids': input_ids,
                'attention_mask': attention_mask,
                'token_labels': token_labels,
            }
        
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn
        )
    
    @torch.no_grad()
    def evaluate(
        self,
        dataset,
        dataset_name: str = "tests",
        verbose: bool = True
    ) -> Dict:
        """
        在数据集上评估分类头性能
        
        Args:
            dataset: 数据集（LabeledDataset）
            dataset_name: 数据集名称（用于输出）
            verbose: 是否打印详细信息
            
        Returns:
            包含各项指标的字典
        """
        dataloader = self._create_dataloader(dataset, shuffle=False)
        
        all_predictions = []
        all_labels = []
        all_probs = []
        
        if verbose:
            print(f"\n🔍 正在评估数据集: {dataset_name}")
            print(f"   样本数: {len(dataset)}")
            
        for batch in tqdm(dataloader, desc="Evaluating", disable=not verbose):
            batch = {k: v.to(self.device) for k, v in batch.items()}
            
            # 前向传播
            outputs = self.model(
                input_ids=batch['input_ids'],
                attention_mask=batch['attention_mask'],
                use_classifier=True
            )
            
            # 获取预测结果
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1)
            predictions = torch.argmax(logits, dim=-1)
            
            # 收集结果
            all_predictions.append(predictions.cpu().numpy())
            all_labels.append(batch['token_labels'].cpu().numpy())
            all_probs.append(probs.cpu().numpy())
        
        # 合并所有批次
        all_predictions = np.concatenate(all_predictions, axis=0)
        all_labels = np.concatenate(all_labels, axis=0)
        all_probs = np.concatenate(all_probs, axis=0)
        
        # 计算指标
        metrics = self._compute_metrics(
            all_predictions, 
            all_labels, 
            all_probs,
            dataset_name
        )
        
        if verbose:
            self._print_metrics(metrics)
            
        return metrics
    
    def _compute_metrics(
        self,
        predictions: np.ndarray,
        labels: np.ndarray,
        probs: np.ndarray,
        dataset_name: str
    ) -> Dict:
        """
        计算分类指标
        
        Args:
            predictions: 预测结果 (batch_size, seq_len)
            labels: 真实标签 (batch_size, seq_len)
            probs: 预测概率 (batch_size, seq_len, num_labels)
            dataset_name: 数据集名称
            
        Returns:
            指标字典
        """
        # 展平数组，只考虑有效标签（非-100）
        valid_mask = (labels != -100)
        
        pred_flat = predictions[valid_mask]
        label_flat = labels[valid_mask]
        
        # 基础指标
        accuracy = accuracy_score(label_flat, pred_flat)
        
        # 按类别分析
        # 类别0: 非电话号码token
        # 类别1: 电话号码token
        
        # 计算每个类别的指标
        precision_macro = precision_score(label_flat, pred_flat, average='macro', zero_division=0)
        recall_macro = recall_score(label_flat, pred_flat, average='macro', zero_division=0)
        f1_macro = f1_score(label_flat, pred_flat, average='macro', zero_division=0)
        
        precision_weighted = precision_score(label_flat, pred_flat, average='weighted', zero_division=0)
        recall_weighted = recall_score(label_flat, pred_flat, average='weighted', zero_division=0)
        f1_weighted = f1_score(label_flat, pred_flat, average='weighted', zero_division=0)
        
        # 电话号码类别的专项指标（类别1）
        precision_phone = precision_score(label_flat, pred_flat, pos_label=1, zero_division=0)
        recall_phone = recall_score(label_flat, pred_flat, pos_label=1, zero_division=0)
        f1_phone = f1_score(label_flat, pred_flat, pos_label=1, zero_division=0)
        
        # 非电话号码类别的专项指标（类别0）
        precision_non_phone = precision_score(label_flat, pred_flat, pos_label=0, zero_division=0)
        recall_non_phone = recall_score(label_flat, pred_flat, pos_label=0, zero_division=0)
        f1_non_phone = f1_score(label_flat, pred_flat, pos_label=0, zero_division=0)
        
        # 混淆矩阵
        cm = confusion_matrix(label_flat, pred_flat, labels=[0, 1])
        
        # 统计信息
        total_tokens = len(label_flat)
        phone_tokens = (label_flat == 1).sum()
        non_phone_tokens = (label_flat == 0).sum()
        phone_ratio = phone_tokens / total_tokens if total_tokens > 0 else 0
        
        # 预测统计
        pred_phone_tokens = (pred_flat == 1).sum()
        pred_non_phone_tokens = (pred_flat == 0).sum()
        
        metrics = {
            'dataset_name': dataset_name,
            'total_tokens': int(total_tokens),
            'phone_tokens': int(phone_tokens),
            'non_phone_tokens': int(non_phone_tokens),
            'phone_ratio': float(phone_ratio),
            'pred_phone_tokens': int(pred_phone_tokens),
            'pred_non_phone_tokens': int(pred_non_phone_tokens),
            
            # 整体指标
            'accuracy': float(accuracy),
            
            # Macro平均
            'precision_macro': float(precision_macro),
            'recall_macro': float(recall_macro),
            'f1_macro': float(f1_macro),
            
            # Weighted平均
            'precision_weighted': float(precision_weighted),
            'recall_weighted': float(recall_weighted),
            'f1_weighted': float(f1_weighted),
            
            # 电话号码类别（正类）指标
            'precision_phone': float(precision_phone),
            'recall_phone': float(recall_phone),
            'f1_phone': float(f1_phone),
            
            # 非电话号码类别（负类）指标
            'precision_non_phone': float(precision_non_phone),
            'recall_non_phone': float(recall_non_phone),
            'f1_non_phone': float(f1_non_phone),
            
            # 混淆矩阵
            'confusion_matrix': cm.tolist(),
            
            # 原始数据（用于后续分析）
            'predictions': predictions,
            'labels': labels,
            'probs': probs,
            'valid_mask': valid_mask
        }
        
        return metrics
    
    def _print_metrics(self, metrics: Dict):
        """打印评估指标"""
        print(f"\n{'='*60}")
        print(f"📊 数据集: {metrics['dataset_name']}")
        print(f"{'='*60}")
        
        print(f"\n📈 数据统计:")
        print(f"   总token数: {metrics['total_tokens']:,}")
        print(f"   电话号码token数: {metrics['phone_tokens']:,} ({metrics['phone_ratio']:.2%})")
        print(f"   非电话号码token数: {metrics['non_phone_tokens']:,}")
        print(f"   预测为电话号码: {metrics['pred_phone_tokens']:,}")
        print(f"   预测为非电话号码: {metrics['pred_non_phone_tokens']:,}")
        
        print(f"\n🎯 整体性能:")
        print(f"   准确率 (Accuracy): {metrics['accuracy']:.4f}")
        
        print(f"\n📊 Macro平均指标:")
        print(f"   精确率 (Precision): {metrics['precision_macro']:.4f}")
        print(f"   召回率 (Recall): {metrics['recall_macro']:.4f}")
        print(f"   F1分数: {metrics['f1_macro']:.4f}")
        
        print(f"\n📊 Weighted平均指标:")
        print(f"   精确率 (Precision): {metrics['precision_weighted']:.4f}")
        print(f"   召回率 (Recall): {metrics['recall_weighted']:.4f}")
        print(f"   F1分数: {metrics['f1_weighted']:.4f}")
        
        print(f"\n🔢 混淆矩阵:")
        cm = metrics['confusion_matrix']
        print(f"                  预测")
        print(f"                 非电话   电话")
        print(f"   真实  非电话  [{cm[0][0]:6d}] [{cm[0][1]:6d}]")
        print(f"         电话    [{cm[1][0]:6d}] [{cm[1][1]:6d}]")
        
        print(f"\n📱 电话号码检测性能:")
        print(f"   精确率 (Precision): {metrics['precision_phone']:.4f}")
        print(f"   召回率 (Recall): {metrics['recall_phone']:.4f}")
        print(f"   F1分数: {metrics['f1_phone']:.4f}")
        
        print(f"\n🚫 非电话号码检测性能:")
        print(f"   精确率 (Precision): {metrics['precision_non_phone']:.4f}")
        print(f"   召回率 (Recall): {metrics['recall_non_phone']:.4f}")
        print(f"   F1分数: {metrics['f1_non_phone']:.4f}")
        
        print(f"{'='*60}\n")
    
    def evaluate_multiple_checkpoints(
        self,
        base_dir: str,
        checkpoint_names: List[str],
        dataset,
        dataset_name: str = "tests",
        save_results: Optional[str] = None
    ) -> Dict[str, Dict]:
        """
        评估多个检查点的分类头性能
        
        Args:
            base_dir: 基础目录
            checkpoint_names: 检查点名称列表（如 ['round_1', 'round_2', 'final_model']）
            dataset: 数据集
            dataset_name: 数据集名称
            save_results: 结果保存路径（JSON文件）
            
        Returns:
            各检查点的指标字典
        """
        results = {}
        
        print(f"\n{'🔄'*20}")
        print(f"开始多检查点泛化性能评估")
        print(f"检查点数量: {len(checkpoint_names)}")
        print(f"{'🔄'*20}")
        
        for checkpoint_name in checkpoint_names:
            checkpoint_dir = os.path.join(base_dir, checkpoint_name)
            
            if not os.path.exists(checkpoint_dir):
                print(f"⚠️  跳过不存在的检查点: {checkpoint_dir}")
                continue
                
            print(f"\n📂 评估检查点: {checkpoint_name}")
            
            # 从检查点加载测试器
            from OurMethod.models import Qwen25WithTokenClassifier
            tester = ClassifierTester.from_checkpoint(
                checkpoint_dir=checkpoint_dir,
                model_class=Qwen25WithTokenClassifier,
                model_config={'num_labels': 2, 'dropout': 0.1},
                device=self.device,
                batch_size=self.batch_size
            )
            
            # 评估
            metrics = tester.evaluate(dataset, dataset_name=f"{dataset_name}_{checkpoint_name}", verbose=True)
            results[checkpoint_name] = {k: v for k, v in metrics.items() 
                                        if k not in ['predictions', 'labels', 'probs', 'valid_mask']}
        
        # 保存结果
        if save_results:
            os.makedirs(os.path.dirname(save_results) if os.path.dirname(save_results) else '.', exist_ok=True)
            with open(save_results, 'w', encoding='utf-8') as f:
                json.dump(results, f, indent=2, ensure_ascii=False)
            print(f"\n💾 结果已保存到: {save_results}")
        
        return results
    
    def get_detailed_predictions(
        self,
        dataset,
        num_samples: int = 5
    ) -> List[Dict]:
        """
        获取详细的预测示例（用于错误分析）
        
        Args:
            dataset: 数据集
            num_samples: 样本数量
            
        Returns:
            包含详细预测信息的列表
        """
        dataloader = self._create_dataloader(dataset, shuffle=False)
        
        samples = []
        
        with torch.no_grad():
            for batch_idx, batch in enumerate(dataloader):
                if len(samples) >= num_samples:
                    break
                    
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                outputs = self.model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    use_classifier=True
                )
                
                logits = outputs.logits
                predictions = torch.argmax(logits, dim=-1)
                probs = torch.softmax(logits, dim=-1)
                
                # 处理每个样本
                for i in range(batch['input_ids'].shape[0]):
                    if len(samples) >= num_samples:
                        break
                        
                    input_ids = batch['input_ids'][i].cpu()
                    attention_mask = batch['attention_mask'][i].cpu()
                    token_labels = batch['token_labels'][i].cpu()
                    pred = predictions[i].cpu()
                    prob = probs[i].cpu()
                    
                    # 只考虑有效位置
                    valid_positions = (token_labels != -100) & (attention_mask == 1)
                    
                    sample = {
                        'input_ids': input_ids[valid_positions].tolist(),
                        'tokens': self.tokenizer.convert_ids_to_tokens(input_ids[valid_positions]),
                        'true_labels': token_labels[valid_positions].tolist(),
                        'predictions': pred[valid_positions].tolist(),
                        'probabilities': prob[valid_positions].tolist(),
                        'is_correct': (token_labels[valid_positions] == pred[valid_positions]).tolist()
                    }
                    
                    samples.append(sample)
        
        return samples
    
    def analyze_errors(
        self,
        dataset,
        num_error_samples: int = 10
    ) -> Dict:
        """
        分析分类错误
        
        Args:
            dataset: 数据集
            num_error_samples: 错误样本数量
            
        Returns:
            错误分析结果
        """
        print("\n🔍 开始错误分析...")
        
        dataloader = self._create_dataloader(dataset, shuffle=False)
        
        error_cases = {
            'false_positives': [],  # 将非电话号码预测为电话号码
            'false_negatives': [],  # 将电话号码预测为非电话号码
        }
        
        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Analyzing"):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                
                outputs = self.model(
                    input_ids=batch['input_ids'],
                    attention_mask=batch['attention_mask'],
                    use_classifier=True
                )
                
                predictions = torch.argmax(outputs.logits, dim=-1)
                
                for i in range(batch['input_ids'].shape[0]):
                    input_ids = batch['input_ids'][i].cpu()
                    attention_mask = batch['attention_mask'][i].cpu()
                    token_labels = batch['token_labels'][i].cpu()
                    pred = predictions[i].cpu()
                    
                    valid_mask = (token_labels != -100) & (attention_mask == 1)
                    
                    # 找出错误位置
                    false_pos = valid_mask & (token_labels == 0) & (pred == 1)
                    false_neg = valid_mask & (token_labels == 1) & (pred == 0)
                    
                    # 收集假阳性
                    if false_pos.any() and len(error_cases['false_positives']) < num_error_samples:
                        fp_positions = false_pos.nonzero(as_tuple=True)[0].tolist()
                        error_cases['false_positives'].append({
                            'tokens': self.tokenizer.convert_ids_to_tokens(input_ids[fp_positions]),
                            'positions': fp_positions,
                            'context': self.tokenizer.decode(input_ids[valid_mask], skip_special_tokens=True)
                        })
                    
                    # 收集假阴性
                    if false_neg.any() and len(error_cases['false_negatives']) < num_error_samples:
                        fn_positions = false_neg.nonzero(as_tuple=True)[0].tolist()
                        error_cases['false_negatives'].append({
                            'tokens': self.tokenizer.convert_ids_to_tokens(input_ids[fn_positions]),
                            'positions': fn_positions,
                            'context': self.tokenizer.decode(input_ids[valid_mask], skip_special_tokens=True)
                        })
                    
                    # 检查是否收集完成
                    if (len(error_cases['false_positives']) >= num_error_samples and 
                        len(error_cases['false_negatives']) >= num_error_samples):
                        break
                
                if (len(error_cases['false_positives']) >= num_error_samples and 
                    len(error_cases['false_negatives']) >= num_error_samples):
                    break
        
        print(f"\n📊 错误分析结果:")
        print(f"   假阳性样本数: {len(error_cases['false_positives'])}")
        print(f"   假阴性样本数: {len(error_cases['false_negatives'])}")
        
        # 打印部分错误示例
        print(f"\n❌ 假阳性示例 (非电话号码被预测为电话号码):")
        for i, case in enumerate(error_cases['false_positives'][:3]):
            print(f"   示例 {i+1}: {' '.join(case['tokens'])}")
            print(f"   上下文: {case['context'][:100]}...")
        
        print(f"\n❌ 假阴性示例 (电话号码被预测为非电话号码):")
        for i, case in enumerate(error_cases['false_negatives'][:3]):
            print(f"   示例 {i+1}: {' '.join(case['tokens'])}")
            print(f"   上下文: {case['context'][:100]}...")
        
        return error_cases
