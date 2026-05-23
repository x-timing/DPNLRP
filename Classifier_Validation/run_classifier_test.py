#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
分类头泛化性能测试 - 便捷运行脚本

这个脚本提供了更简单的接口来运行分类头泛化性能测试
"""
import os
import sys
import argparse

# 添加项目根目录到路径
# 当前文件在 Classifier_Validation 目录下，需要向上退一级到项目根目录
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

from Classifier_Validation.tests.config import (
    get_data_path, 
    get_model_path,
    list_available_datasets,
    list_available_models,
    MODEL_OUTPUT_PATHS
)

# 为了方便直接运行，也添加 Classifier_Validation 到路径
CLASSIFIER_VALIDATION_DIR = os.path.dirname(os.path.abspath(__file__))
if CLASSIFIER_VALIDATION_DIR not in sys.path:
    sys.path.insert(0, CLASSIFIER_VALIDATION_DIR)


def main():
    parser = argparse.ArgumentParser(
        description="便捷运行分类头泛化性能测试",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
使用示例:
  # 1. 列出可用的数据集和模型
  python run_classifier_test.py --list

  # 2. 测试单个模型
  python run_classifier_test.py \\
      --model qwen2.5-3B-selective-noise-enron-col_thirty_precent-data_one_percent/final_model \\
      --data enron_one_percent_val

  # 3. 对比多个训练阶段
  python run_classifier_test.py \\
      --model qwen2.5-3B-selective-noise-enron-col_thirty_precent-data_one_percent \\
      --data enron_one_percent_val \\
      --compare \\
      --rounds 5

  # 4. 指定完整路径测试
  python run_classifier_test.py \\
      --checkpoint ./Trainedmodels/my_model/final_model \\
      --test_data ./data/test_labeled.jsonl
        """
    )
    
    parser.add_argument('--list', action='store_true', help='列出可用的数据集和模型')
    
    # 模型和数据选择
    parser.add_argument('--model', type=str, help='模型名称（相对Trainedmodels目录）')
    parser.add_argument('--data', type=str, help='数据集名称（使用预定义键）')
    parser.add_argument('--checkpoint', type=str, help='完整的检查点路径')
    parser.add_argument('--test_data', type=str, help='完整的测试数据路径')
    
    # 对比测试参数
    parser.add_argument('--compare', action='store_true', help='是否进行对比测试')
    parser.add_argument('--rounds', type=int, default=5, help='要对比的round数')
    
    # 其他参数
    parser.add_argument('--batch_size', type=int, default=8, help='批处理大小')
    parser.add_argument('--device', type=str, default='cuda', help='计算设备')
    parser.add_argument('--output_dir', type=str, default='./test_results', help='输出目录')
    parser.add_argument('--error_analysis', action='store_true', help='进行错误分析')
    
    args = parser.parse_args()
    
    # 列出可用资源
    if args.list:
        print("\n" + "="*60)
        list_available_datasets()
        print("\n" + "="*60)
        list_available_models()
        print("="*60 + "\n")
        return
    
    # 构建命令行参数
    cmd_args = [
        sys.executable, '-m', 'Classifier_Validation.tests.test_classifier_generalization',
        '--batch_size', str(args.batch_size),
        '--device', args.device,
        '--output_dir', args.output_dir,
    ]
    
    if args.error_analysis:
        cmd_args.append('--error_analysis')
    
    # 确定模型路径
    if args.checkpoint:
        cmd_args.extend(['--checkpoint_dir', args.checkpoint])
    elif args.model:
        model_path = get_model_path(args.model)
        if args.compare:
            # 对比模式：使用base_dir
            base_dir = os.path.dirname(model_path)
            cmd_args.extend([
                '--base_dir', base_dir,
                '--checkpoints'
            ] + [f'round_{i}' for i in range(1, args.rounds + 1)] + ['final_model'])
            cmd_args.append('--compare')
        else:
            # 单检查点模式
            cmd_args.extend(['--checkpoint_dir', model_path])
    else:
        print("❌ 错误: 请指定 --checkpoint 或 --model 参数")
        parser.print_help()
        return 1
    
    # 确定数据路径
    if args.test_data:
        cmd_args.extend(['--test_data', args.test_data])
    elif args.data:
        try:
            data_path = get_data_path(args.data)
            cmd_args.extend(['--test_data', data_path])
        except ValueError as e:
            print(f"❌ 错误: {e}")
            return 1
    else:
        print("❌ 错误: 请指定 --test_data 或 --data 参数")
        parser.print_help()
        return 1
    
    # 执行命令
    print("\n" + "="*60)
    print("执行命令:")
    print(" ".join(cmd_args))
    print("="*60 + "\n")
    
    os.execv(sys.executable, cmd_args)


if __name__ == '__main__':
    sys.exit(main())
