#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
使用Faker生成的数据测试分类头泛化性能

使用步骤:
1. 生成Faker数据（如果还没有）
2. 运行分类头测试

示例:
    # 完整流程：生成数据并测试
    python run_test_with_faker.py --generate --model my_model/final_model
    
    # 仅测试（使用已生成的数据）
    python run_test_with_faker.py --model my_model/final_model
    
    # 生成1000条数据
    python run_test_with_faker.py --generate --num_samples 1000 --phone_ratio 0.8
    
    # 对比多个训练阶段
    python run_test_with_faker.py --generate --model my_model --compare --rounds 5
"""
import os
import sys
import subprocess
import argparse

# 添加项目根目录到路径
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)


def run_command(cmd, description):
    """运行命令并显示输出"""
    print(f"\n{'='*60}")
    print(f"🔧 {description}")
    print(f"{'='*60}")
    print(f"命令: {' '.join(cmd)}")
    print("-"*60)
    
    result = subprocess.run(cmd, capture_output=False)
    if result.returncode != 0:
        print(f"❌ {description} 失败")
        return False
    print(f"✅ {description} 完成")
    return True


def main():
    parser = argparse.ArgumentParser(
        description="使用Faker数据测试分类头",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
示例:
  # 生成数据并测试单个模型
  python run_test_with_faker.py --generate --model my_model/final_model

  # 生成数据并对比多个阶段
  python run_test_with_faker.py --generate --model my_model --compare --rounds 5

  # 自定义生成参数
  python run_test_with_faker.py --generate --num_samples 2000 --phone_ratio 0.9 --model my_model
        """
    )
    
    # 数据生成参数
    parser.add_argument('--generate', action='store_true', help='是否生成Faker数据')
    parser.add_argument('--num_samples', type=int, default=1000, help='生成样本数（默认: 1000）')
    parser.add_argument('--phone_ratio', type=float, default=0.8, help='含电话号码比例（默认: 0.8）')
    
    # 模型参数（与run_classifier_test.py一致）
    parser.add_argument('--model', type=str, help='模型名称（相对Trainedmodels_testClassifier目录）')
    parser.add_argument('--checkpoint', type=str, help='完整的检查点路径')
    parser.add_argument('--compare', action='store_true', help='是否进行对比测试')
    parser.add_argument('--rounds', type=int, default=5, help='要对比的round数')
    
    # 其他参数
    parser.add_argument('--batch_size', type=int, default=8, help='批处理大小')
    parser.add_argument('--device', type=str, default='cuda', help='计算设备')
    parser.add_argument('--output_dir', type=str, default='./test_results/faker', help='输出目录')
    parser.add_argument('--error_analysis', action='store_true', help='进行错误分析')
    
    args = parser.parse_args()
    
    print("="*60)
    print("🧪 使用Faker数据测试分类头泛化性能")
    print("="*60)
    
    faker_data_path = os.path.join(PROJECT_DIR, 'Classifier_Validation', 'faker_data', 'faker_enron_labeled.jsonl')
    
    # 步骤1: 生成Faker数据（如果需要）
    if args.generate:
        generate_cmd = [
            sys.executable,
            os.path.join(PROJECT_DIR, 'Classifier_Validation', 'generate_test_data.py'),
            '--num_samples', str(args.num_samples),
            '--phone_ratio', str(args.phone_ratio),
            '--output_dir', os.path.join(PROJECT_DIR, 'Classifier_Validation', 'faker_data'),
        ]
        
        if not run_command(generate_cmd, "生成Faker数据"):
            return 1
    else:
        # 检查数据是否已存在
        if not os.path.exists(faker_data_path):
            print(f"\n❌ Faker数据不存在: {faker_data_path}")
            print("请先使用 --generate 参数生成数据")
            return 1
        print(f"\n✅ 使用已存在的Faker数据: {faker_data_path}")
    
    # 步骤2: 运行分类头测试
    test_cmd = [
        sys.executable,
        '-m', 'Classifier_Validation.tests.test_classifier_generalization',
        '--test_data', faker_data_path,
        '--dataset_name', 'faker_enron',
        '--batch_size', str(args.batch_size),
        '--device', args.device,
        '--output_dir', args.output_dir,
    ]
    
    if args.error_analysis:
        test_cmd.append('--error_analysis')
    
    # 确定模型路径
    if args.checkpoint:
        test_cmd.extend(['--checkpoint_dir', args.checkpoint])
    elif args.model:
        model_path = os.path.join(PROJECT_DIR, 'Trainedmodels_testClassifier', args.model)
        if args.compare:
            base_dir = os.path.dirname(model_path)
            test_cmd.extend([
                '--base_dir', base_dir,
                '--checkpoints'
            ] + [f'round_{i}' for i in range(1, args.rounds + 1)] + ['final_model'])
            test_cmd.append('--compare')
        else:
            test_cmd.extend(['--checkpoint_dir', model_path])
    else:
        print("\n❌ 错误: 请指定 --checkpoint 或 --model 参数")
        parser.print_help()
        return 1
    
    if not run_command(test_cmd, "运行分类头测试"):
        return 1
    
    print("\n" + "="*60)
    print("🎉 全部完成!")
    print("="*60)
    return 0


if __name__ == '__main__':
    sys.exit(main())
