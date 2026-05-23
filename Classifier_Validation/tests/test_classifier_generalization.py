"""
分类头泛化性能测试 - 主程序

用于检测训练后的分类头在不同数据集上的泛化性能

使用方法:
1. 测试单个检查点:
   python -m Classifier_Validation.tests.test_classifier_generalization \
       --checkpoint_dir ./Trainedmodels/qwen2.5-3B-selective-dp/final_model \
       --test_data ./data/Enron_Dataset/data_test/dataset/valid_labeled.jsonl \
       --output_dir ./test_results

2. 对比多个训练阶段:
   python -m Classifier_Validation.tests.test_classifier_generalization \
       --base_dir ./Trainedmodels/qwen2.5-3B-selective-dp \
       --checkpoints round_1 round_2 round_3 final_model \
       --test_data ./data/Enron_Dataset/data_test/dataset/valid_labeled.jsonl \
       --output_dir ./test_results \
       --compare

3. 使用交叉验证测试:
   python -m Classifier_Validation.tests.test_classifier_generalization \
       --checkpoint_dir ./Trainedmodels/qwen2.5-3B-selective-dp/final_model \
       --test_data ./data/Enron_Dataset/data_test/dataset/valid_labeled.jsonl \
       --cross_validate \
       --n_splits 5 \
       --output_dir ./test_results
"""
import os
import sys
import json
import argparse
import torch
from datetime import datetime

# 添加项目根目录到路径
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
sys.path.insert(0, PROJECT_DIR)

from transformers import AutoTokenizer
from Classifier_Validation.models import Qwen25WithTokenClassifier
from Classifier_Validation.data import LabeledDataset
from Classifier_Validation.tests.classifier_tester import ClassifierTester
from Classifier_Validation.tests.visualization import (
    plot_confusion_matrix,
    plot_metrics_comparison,
    plot_training_progression,
    generate_html_report
)


def parse_args():
    """解析命令行参数"""
    parser = argparse.ArgumentParser(
        description="分类头泛化性能测试",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 单检查点测试
  python -m Classifier_Validation.tests.test_classifier_generalization \\
      --checkpoint_dir ./Trainedmodels/my_model/final_model \\
      --test_data ./data/test_labeled.jsonl

  # 多检查点对比
  python -m Classifier_Validation.tests.test_classifier_generalization \\
      --base_dir ./Trainedmodels/my_model \\
      --checkpoints round_1 round_2 final_model \\
      --test_data ./data/test_labeled.jsonl \\
      --compare
        """
    )
    
    # 模型参数
    model_group = parser.add_mutually_exclusive_group(required=True)
    model_group.add_argument(
        '--checkpoint_dir',
        type=str,
        help='单个检查点目录路径'
    )
    model_group.add_argument(
        '--base_dir',
        type=str,
        help='多检查点对比的基础目录'
    )
    
    parser.add_argument(
        '--checkpoints',
        nargs='+',
        help='要对比的检查点名称列表（与--base_dir配合使用）'
    )
    
    # 数据参数
    parser.add_argument(
        '--test_data',
        type=str,
        required=True,
        help='测试数据文件路径（.jsonl格式）'
    )
    
    parser.add_argument(
        '--dataset_name',
        type=str,
        default='tests',
        help='数据集名称（用于输出显示）'
    )
    
    # 测试参数
    parser.add_argument(
        '--batch_size',
        type=int,
        default=8,
        help='批处理大小（默认: 8）'
    )
    
    parser.add_argument(
        '--device',
        type=str,
        default='cuda' if torch.cuda.is_available() else 'cpu',
        help='计算设备（默认: cuda如果可用）'
    )
    
    parser.add_argument(
        '--compare',
        action='store_true',
        help='是否进行对比测试（需要--base_dir和--checkpoints）'
    )
    
    # 交叉验证参数
    parser.add_argument(
        '--cross_validate',
        action='store_true',
        help='是否进行交叉验证'
    )
    
    parser.add_argument(
        '--n_splits',
        type=int,
        default=5,
        help='交叉验证折数（默认: 5）'
    )
    
    # 输出参数
    parser.add_argument(
        '--output_dir',
        type=str,
        default='./test_results',
        help='输出目录（默认: ./test_results）'
    )
    
    parser.add_argument(
        '--save_visualization',
        action='store_true',
        default=True,
        help='是否保存可视化图表'
    )
    
    parser.add_argument(
        '--error_analysis',
        action='store_true',
        help='是否进行错误分析'
    )
    
    parser.add_argument(
        '--num_error_samples',
        type=int,
        default=10,
        help='错误分析样本数（默认: 10）'
    )
    
    return parser.parse_args()


def setup_environment():
    """设置环境"""
    os.environ['TRANSFORMERS_OFFLINE'] = '1'
    os.environ['HF_DATASETS_OFFLINE'] = '1'
    
    # 创建输出目录
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    return timestamp


def test_single_checkpoint(args, timestamp):
    """测试单个检查点"""
    print("\n" + "="*80)
    print("🧪 单检查点泛化性能测试")
    print("="*80)
    
    # 加载数据集
    print(f"\n📂 加载测试数据: {args.test_data}")
    if not os.path.exists(args.test_data):
        raise FileNotFoundError(f"测试数据文件不存在: {args.test_data}")
    
    test_dataset = LabeledDataset(args.test_data)
    print(f"✅ 加载完成，共 {len(test_dataset)} 个样本")
    
    # 创建测试器
    print(f"\n📂 加载模型: {args.checkpoint_dir}")
    tester = ClassifierTester.from_checkpoint(
        checkpoint_dir=args.checkpoint_dir,
        model_class=Qwen25WithTokenClassifier,
        model_config={'num_labels': 2, 'dropout': 0.1},
        device=args.device,
        batch_size=args.batch_size
    )
    
    # 进行评估
    metrics = tester.evaluate(test_dataset, dataset_name=args.dataset_name)
    
    # 创建输出目录
    checkpoint_name = os.path.basename(os.path.normpath(args.checkpoint_dir))
    output_dir = os.path.join(args.output_dir, f"{timestamp}_{checkpoint_name}")
    os.makedirs(output_dir, exist_ok=True)
    
    # 保存结果
    results_file = os.path.join(output_dir, 'metrics.json')
    with open(results_file, 'w', encoding='utf-8') as f:
        # 过滤掉不可序列化的数据
        save_metrics = {k: v for k, v in metrics.items() 
                       if k not in ['predictions', 'labels', 'probs', 'valid_mask']}
        json.dump(save_metrics, f, indent=2, ensure_ascii=False)
    print(f"\n💾 结果已保存: {results_file}")
    
    # 可视化
    if args.save_visualization:
        print("\n📊 生成可视化...")
        plot_confusion_matrix(
            cm=metrics['confusion_matrix'],
            title=f"Confusion Matrix - {checkpoint_name}",
            save_path=os.path.join(output_dir, 'confusion_matrix.png')
        )
    
    # 错误分析
    if args.error_analysis:
        print("\n🔍 进行错误分析...")
        error_results = tester.analyze_errors(test_dataset, args.num_error_samples)
        error_file = os.path.join(output_dir, 'error_analysis.json')
        with open(error_file, 'w', encoding='utf-8') as f:
            json.dump(error_results, f, indent=2, ensure_ascii=False, default=str)
        print(f"💾 错误分析已保存: {error_file}")
    
    print(f"\n✅ 测试完成！结果保存在: {output_dir}")
    return metrics


def test_multiple_checkpoints(args, timestamp):
    """测试多个检查点并对比"""
    print("\n" + "="*80)
    print("🧪 多检查点泛化性能对比测试")
    print("="*80)
    
    # 验证参数
    if not args.checkpoints:
        raise ValueError("多检查点测试需要提供 --checkpoints 参数")
    
    # 加载数据集
    print(f"\n📂 加载测试数据: {args.test_data}")
    if not os.path.exists(args.test_data):
        raise FileNotFoundError(f"测试数据文件不存在: {args.test_data}")
    
    test_dataset = LabeledDataset(args.test_data)
    print(f"✅ 加载完成，共 {len(test_dataset)} 个样本")
    
    # 创建临时测试器用于多检查点评估
    temp_tester = ClassifierTester(
        model=Qwen25WithTokenClassifier(
            model_dir=os.path.join(args.base_dir, args.checkpoints[0]),
            num_labels=2,
            dropout=0.1
        ),
        tokenizer=AutoTokenizer.from_pretrained(
            os.path.join(args.base_dir, args.checkpoints[0]),
            local_files_only=True
        ),
        device=args.device,
        batch_size=args.batch_size
    )
    
    # 评估多个检查点
    output_dir = os.path.join(args.output_dir, f"{timestamp}_comparison")
    os.makedirs(output_dir, exist_ok=True)
    
    results_file = os.path.join(output_dir, 'comparison_results.json')
    results = temp_tester.evaluate_multiple_checkpoints(
        base_dir=args.base_dir,
        checkpoint_names=args.checkpoints,
        dataset=test_dataset,
        dataset_name=args.dataset_name,
        save_results=results_file
    )
    
    # 可视化
    if args.save_visualization:
        print("\n📊 生成对比可视化...")
        
        # 性能对比柱状图
        plot_metrics_comparison(
            results=results,
            title="Classifier Performance Across Training Stages",
            save_path=os.path.join(output_dir, 'metrics_comparison.png')
        )
        
        # 训练进展图
        plot_training_progression(
            results=results,
            save_path=os.path.join(output_dir, 'training_progression.png')
        )
        
        # 为每个检查点生成混淆矩阵
        for checkpoint in args.checkpoints:
            if checkpoint in results:
                plot_confusion_matrix(
                    cm=results[checkpoint]['confusion_matrix'],
                    title=f"Confusion Matrix - {checkpoint}",
                    save_path=os.path.join(output_dir, f'confusion_matrix_{checkpoint}.png')
                )
    
    # 生成HTML报告
    html_path = os.path.join(output_dir, 'report.html')
    generate_html_report(results, html_path, args.dataset_name)
    
    # 打印汇总表
    print("\n" + "="*80)
    print("📊 性能对比汇总")
    print("="*80)
    print(f"\n{'检查点':<20} {'准确率':>10} {'电话F1':>10} {'电话精确率':>12} {'电话召回率':>12}")
    print("-"*80)
    for checkpoint in args.checkpoints:
        if checkpoint in results:
            r = results[checkpoint]
            print(f"{checkpoint:<20} {r['accuracy']:>10.4f} {r['f1_phone']:>10.4f} "
                  f"{r['precision_phone']:>12.4f} {r['recall_phone']:>12.4f}")
    print("="*80)
    
    print(f"\n✅ 对比测试完成！结果保存在: {output_dir}")
    return results


def cross_validate(args, timestamp):
    """交叉验证测试"""
    from sklearn.model_selection import KFold
    
    print("\n" + "="*80)
    print(f"🧪 交叉验证测试 (K={args.n_splits})")
    print("="*80)
    
    # 加载数据集
    print(f"\n📂 加载测试数据: {args.test_data}")
    full_dataset = LabeledDataset(args.test_data)
    print(f"✅ 加载完成，共 {len(full_dataset)} 个样本")
    
    # 创建KFold
    kf = KFold(n_splits=args.n_splits, shuffle=True, random_state=42)
    
    # 收集所有fold的结果
    fold_results = []
    
    for fold_idx, (train_idx, val_idx) in enumerate(kf.split(full_dataset)):
        print(f"\n{'='*60}")
        print(f"📂 Fold {fold_idx + 1}/{args.n_splits}")
        print(f"{'='*60}")
        
        # 创建子集
        from torch.utils.data import Subset
        val_subset = Subset(full_dataset, val_idx)
        
        # 创建测试器
        tester = ClassifierTester.from_checkpoint(
            checkpoint_dir=args.checkpoint_dir,
            model_class=Qwen25WithTokenClassifier,
            model_config={'num_labels': 2, 'dropout': 0.1},
            device=args.device,
            batch_size=args.batch_size
        )
        
        # 评估
        metrics = tester.evaluate(val_subset, dataset_name=f"fold_{fold_idx+1}", verbose=True)
        fold_results.append({k: v for k, v in metrics.items() 
                            if k not in ['predictions', 'labels', 'probs', 'valid_mask']})
    
    # 计算平均值
    print(f"\n{'='*80}")
    print("📊 交叉验证结果汇总")
    print(f"{'='*80}")
    
    metrics_keys = ['accuracy', 'f1_phone', 'precision_phone', 'recall_phone']
    
    for key in metrics_keys:
        values = [r[key] for r in fold_results]
        mean_val = sum(values) / len(values)
        std_val = (sum((x - mean_val)**2 for x in values) / len(values)) ** 0.5
        print(f"{key:<20}: {mean_val:.4f} ± {std_val:.4f}")
    
    # 保存结果
    checkpoint_name = os.path.basename(os.path.normpath(args.checkpoint_dir))
    output_dir = os.path.join(args.output_dir, f"{timestamp}_cv_{checkpoint_name}")
    os.makedirs(output_dir, exist_ok=True)
    
    results_file = os.path.join(output_dir, 'cv_results.json')
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump({
            'fold_results': fold_results,
            'summary': {
                key: {
                    'mean': sum(r[key] for r in fold_results) / len(fold_results),
                    'std': (sum((r[key] - sum(r[key] for r in fold_results) / len(fold_results))**2 
                               for r in fold_results) / len(fold_results)) ** 0.5
                }
                for key in metrics_keys
            }
        }, f, indent=2, ensure_ascii=False)
    
    print(f"\n💾 结果已保存: {results_file}")
    print(f"\n✅ 交叉验证完成！结果保存在: {output_dir}")
    
    return fold_results


def main():
    """主函数"""
    # 解析参数
    args = parse_args()
    
    # 设置环境
    timestamp = setup_environment()
    
    print("\n" + "🚀"*40)
    print("分类头泛化性能测试")
    print("🚀"*40)
    print(f"\n📋 配置信息:")
    print(f"   测试数据: {args.test_data}")
    print(f"   设备: {args.device}")
    print(f"   批大小: {args.batch_size}")
    print(f"   输出目录: {args.output_dir}")
    
    try:
        # 根据模式执行测试
        if args.cross_validate:
            # 交叉验证模式
            results = cross_validate(args, timestamp)
        elif args.compare or (args.base_dir and args.checkpoints):
            # 多检查点对比模式
            results = test_multiple_checkpoints(args, timestamp)
        else:
            # 单检查点测试模式
            results = test_single_checkpoint(args, timestamp)
        
        print("\n" + "🎉"*40)
        print("所有测试完成！")
        print("🎉"*40)
        
    except Exception as e:
        print(f"\n❌ 测试失败: {str(e)}")
        import traceback
        traceback.print_exc()
        return 1
    
    return 0


if __name__ == '__main__':
    sys.exit(main())
