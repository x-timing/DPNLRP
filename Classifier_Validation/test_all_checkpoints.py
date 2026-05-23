#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
批量测试中间检查点分类头性能（带自动显存释放）
"""
import os
import sys
import json
import argparse
import torch
import gc

# 添加项目根目录到路径
PROJECT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_DIR)

from Classifier_Validation.models import Qwen25WithTokenClassifier
from Classifier_Validation.data import LabeledDataset
from Classifier_Validation.tests import ClassifierTester
from Classifier_Validation.tests.visualization import (
    plot_metrics_comparison,
    plot_training_progression,
    generate_html_report
)


def release_memory():
    """强制释放显存和内存"""
    # 强制Python垃圾回收
    gc.collect()
    # 清空PyTorch CUDA缓存
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()  # 等待所有CUDA操作完成
        # 打印显存状态（调试用）
        allocated = torch.cuda.memory_allocated() / 1024**3
        reserved = torch.cuda.memory_reserved() / 1024**3
        print(f"   💾 显存状态: 已分配={allocated:.2f}GB, 预留={reserved:.2f}GB")


def main():
    # 解析命令行参数
    parser = argparse.ArgumentParser(description="批量测试中间检查点分类头性能（带自动显存释放）")
    parser.add_argument('--gpu', type=int, default=0, help='指定GPU ID (默认: 0)')
    parser.add_argument('--batch_size', type=int, default=4, help='批处理大小 (默认: 4，建议减小避免OOM)')
    parser.add_argument('--checkpoints', nargs='+', help='指定要测试的检查点列表（默认测试之前OOM的那些）')
    args = parser.parse_args()
    
    # 配置
    BASE_DIR = "/data2/shared/xst/code/DPNLRP/Trainedmodels_testClassifier/qwen2.5-3B-Baseline-8e-7-v2/intermediate_ckpts"
    TEST_DATA = "./faker_data/faker_enron_labeled.jsonl"
    OUTPUT_DIR = "./test_results/intermediate_checkpoints_v2"
    DEVICE = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    
    # 默认测试之前OOM失败的检查点
    if args.checkpoints:
        checkpoints = args.checkpoints
    else:
        # 之前OOM失败的检查点
        checkpoints = [
            # Round 2 - 全部OOM
            "round_2_save_1of5",
            "round_2_save_2of5",
            "round_2_save_3of5",
            # Round 3
            "round_3_save_1of5",
            # Round 4
            "round_4_save_2of5",
            # Round 5
            "round_5_save_1of5",
            "round_5_save_2of5",
            "round_5_save_3of5",
        ]
    
    print("="*80)
    print("🧪 批量测试中间检查点分类头性能（带自动显存释放）")
    print("="*80)
    print(f"\n📂 基础目录: {BASE_DIR}")
    print(f"📊 测试数据: {TEST_DATA}")
    print(f"📁 输出目录: {OUTPUT_DIR}")
    print(f"🖥️  使用设备: {DEVICE}")
    print(f"📦 批处理大小: {args.batch_size}")
    print(f"🔢 检查点数量: {len(checkpoints)}")
    print(f"\n💡 提示: 每个检查点测试后会自动释放显存")
    
    # 初始显存清理
    print("\n🧹 初始显存清理...")
    release_memory()
    
    # 加载测试数据集
    print(f"\n📂 加载测试数据...")
    test_dataset = LabeledDataset(TEST_DATA)
    print(f"✅ 加载完成，共 {len(test_dataset)} 个样本")
    
    # 收集所有结果
    results = {}
    failed_checkpoints = []
    
    for idx, checkpoint_name in enumerate(checkpoints, 1):
        checkpoint_dir = os.path.join(BASE_DIR, checkpoint_name)
        
        if not os.path.exists(checkpoint_dir):
            print(f"\n⚠️  跳过不存在的检查点 ({idx}/{len(checkpoints)}): {checkpoint_name}")
            continue
        
        print(f"\n{'='*80}")
        print(f"📂 [{idx}/{len(checkpoints)}] 测试检查点: {checkpoint_name}")
        print(f"{'='*80}")
        
        tester = None  # 确保变量存在
        try:
            # 再次清理显存（保险起见）
            release_memory()
            
            # 创建测试器
            print(f"\n📂 正在加载模型...")
            tester = ClassifierTester.from_checkpoint(
                checkpoint_dir=checkpoint_dir,
                model_class=Qwen25WithTokenClassifier,
                model_config={'num_labels': 2, 'dropout': 0.1},
                device=DEVICE,
                batch_size=args.batch_size
            )
            
            # 评估
            print(f"🔍 开始评估...")
            metrics = tester.evaluate(
                test_dataset, 
                dataset_name=checkpoint_name,
                verbose=True
            )
            
            # 保存结果（过滤掉不可序列化的数据）
            save_metrics = {k: v for k, v in metrics.items() 
                           if k not in ['predictions', 'labels', 'probs', 'valid_mask']}
            results[checkpoint_name] = save_metrics
            
            print(f"\n✅ 检查点 {checkpoint_name} 测试成功!")
            
        except torch.cuda.OutOfMemoryError as e:
            print(f"\n❌ OOM错误: {e}")
            print(f"   建议: 进一步减小 --batch_size (当前: {args.batch_size})")
            failed_checkpoints.append((checkpoint_name, "OOM"))
            
        except Exception as e:
            print(f"\n❌ 测试失败: {e}")
            import traceback
            traceback.print_exc()
            failed_checkpoints.append((checkpoint_name, str(e)))
            
        finally:
            # 删除测试器，释放模型占用的显存
            if tester is not None:
                print(f"\n🧹 释放模型显存...")
                # 删除模型引用
                if hasattr(tester, 'model'):
                    del tester.model
                del tester
                tester = None
            
            # 强制垃圾回收和显存清理
            release_memory()
    
    # 保存所有结果
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    results_file = os.path.join(OUTPUT_DIR, 'supplementary_results.json')
    with open(results_file, 'w', encoding='utf-8') as f:
        json.dump(results, f, indent=2, ensure_ascii=False)
    print(f"\n💾 结果已保存: {results_file}")
    
    # 合并之前的结果（如果存在）
    previous_results_file = os.path.join(OUTPUT_DIR, 'all_checkpoints_results.json')
    if os.path.exists(previous_results_file):
        print(f"📂 合并之前的结果: {previous_results_file}")
        with open(previous_results_file, 'r', encoding='utf-8') as f:
            previous_results = json.load(f)
        # 合并结果
        combined_results = {**previous_results, **results}
        combined_file = os.path.join(OUTPUT_DIR, 'combined_results.json')
        with open(combined_file, 'w', encoding='utf-8') as f:
            json.dump(combined_results, f, indent=2, ensure_ascii=False)
        print(f"💾 合并结果已保存: {combined_file}")
        # 使用合并后的结果生成可视化
        all_results = combined_results
    else:
        all_results = results
    
    # 生成可视化
    if len(all_results) > 0:
        print("\n📊 生成可视化...")
        
        # 性能对比图
        plot_metrics_comparison(
            results=all_results,
            metrics_to_plot=['accuracy', 'f1_phone', 'precision_phone', 'recall_phone'],
            title="Classifier Performance Across Training Stages",
            save_path=os.path.join(OUTPUT_DIR, 'metrics_comparison.png')
        )
        
        # 训练进展图
        plot_training_progression(
            results=all_results,
            save_path=os.path.join(OUTPUT_DIR, 'training_progression.png')
        )
        
        # HTML报告
        generate_html_report(
            results=all_results,
            output_path=os.path.join(OUTPUT_DIR, 'report.html'),
            dataset_name="Faker Enron Test Set"
        )
        
        print(f"✅ 可视化已保存到: {OUTPUT_DIR}")
    
    # 打印汇总表
    print("\n" + "="*80)
    print("📊 性能汇总表（本次测试）")
    print("="*80)
    print(f"\n{'检查点':<20} {'准确率':>10} {'电话F1':>10} {'电话精确率':>12} {'电话召回率':>12} {'电话比例':>10}")
    print("-"*80)
    
    for checkpoint_name in checkpoints:
        if checkpoint_name in results:
            r = results[checkpoint_name]
            print(f"{checkpoint_name:<20} {r['accuracy']:>10.4f} {r['f1_phone']:>10.4f} "
                  f"{r['precision_phone']:>12.4f} {r['recall_phone']:>12.4f} {r['phone_ratio']:>10.2%}")
    
    print("="*80)
    
    # 打印失败信息
    if failed_checkpoints:
        print("\n" + "❌"*40)
        print("📋 测试失败的检查点:")
        for name, reason in failed_checkpoints:
            print(f"   - {name}: {reason}")
        print("❌"*40)
    
    print(f"\n✨ 测试完成! 成功: {len(results)}/{len(checkpoints)}")
    
    # 最终显存清理
    print("\n🧹 最终显存清理...")
    release_memory()


if __name__ == '__main__':
    main()
