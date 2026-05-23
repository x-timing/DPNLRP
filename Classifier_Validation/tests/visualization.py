"""
可视化工具 - 分类头性能可视化
"""
import os
import json
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Optional


def plot_confusion_matrix(
    cm: List[List[int]],
    class_names: List[str] = ['Non-Phone', 'Phone'],
    title: str = "Confusion Matrix",
    save_path: Optional[str] = None,
    figsize: tuple = (8, 6)
):
    """
    绘制混淆矩阵
    
    Args:
        cm: 混淆矩阵数据
        class_names: 类别名称
        title: 图表标题
        save_path: 保存路径
        figsize: 图表大小
    """
    plt.figure(figsize=figsize)
    
    # 归一化
    cm_array = np.array(cm)
    cm_normalized = cm_array.astype('float') / cm_array.sum(axis=1)[:, np.newaxis]
    
    # 绘制
    sns.heatmap(
        cm_normalized,
        annot=True,
        fmt='.2%',
        cmap='Blues',
        xticklabels=class_names,
        yticklabels=class_names,
        annot_kws={'size': 14}
    )
    
    plt.title(title, fontsize=16, fontweight='bold')
    plt.xlabel('Predicted Label', fontsize=12)
    plt.ylabel('True Label', fontsize=12)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 混淆矩阵已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_metrics_comparison(
    results: Dict[str, Dict],
    metrics_to_plot: List[str] = ['accuracy', 'f1_phone', 'precision_phone', 'recall_phone'],
    metric_labels: Optional[Dict[str, str]] = None,
    title: str = "Classifier Performance Comparison",
    save_path: Optional[str] = None,
    figsize: tuple = (12, 6)
):
    """
    绘制多检查点性能对比图
    
    Args:
        results: 各检查点的指标字典
        metrics_to_plot: 要绘制的指标列表
        metric_labels: 指标名称映射
        title: 图表标题
        save_path: 保存路径
        figsize: 图表大小
    """
    if metric_labels is None:
        metric_labels = {
            'accuracy': 'Accuracy',
            'f1_macro': 'F1 (Macro)',
            'f1_weighted': 'F1 (Weighted)',
            'f1_phone': 'F1 (Phone)',
            'precision_phone': 'Precision (Phone)',
            'recall_phone': 'Recall (Phone)',
            'f1_non_phone': 'F1 (Non-Phone)',
            'precision_non_phone': 'Precision (Non-Phone)',
            'recall_non_phone': 'Recall (Non-Phone)',
        }
    
    # 准备数据
    checkpoints = list(results.keys())
    x = np.arange(len(checkpoints))
    width = 0.8 / len(metrics_to_plot)
    
    fig, ax = plt.subplots(figsize=figsize)
    
    colors = ['#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6', '#1abc9c']
    
    for i, metric in enumerate(metrics_to_plot):
        values = [results[cp].get(metric, 0) for cp in checkpoints]
        offset = (i - len(metrics_to_plot) / 2 + 0.5) * width
        bars = ax.bar(x + offset, values, width, 
                      label=metric_labels.get(metric, metric),
                      color=colors[i % len(colors)],
                      alpha=0.8)
        
        # 添加数值标签
        for bar, val in zip(bars, values):
            height = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2., height,
                   f'{val:.3f}',
                   ha='center', va='bottom', fontsize=8)
    
    ax.set_xlabel('Checkpoint', fontsize=12)
    ax.set_ylabel('Score', fontsize=12)
    ax.set_title(title, fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(checkpoints, rotation=45, ha='right')
    ax.legend(loc='lower right', fontsize=10)
    ax.set_ylim([0, 1.1])
    ax.grid(axis='y', alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 性能对比图已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def plot_training_progression(
    results: Dict[str, Dict],
    save_path: Optional[str] = None,
    figsize: tuple = (14, 10)
):
    """
    绘制训练进展图（多子图）
    
    Args:
        results: 各检查点的指标字典
        save_path: 保存路径
        figsize: 图表大小
    """
    checkpoints = list(results.keys())
    
    fig, axes = plt.subplots(2, 2, figsize=figsize)
    
    # 1. 整体准确率
    ax = axes[0, 0]
    accuracies = [results[cp].get('accuracy', 0) for cp in checkpoints]
    ax.plot(checkpoints, accuracies, 'o-', linewidth=2, markersize=8, color='#3498db')
    ax.set_title('Accuracy', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)
    ax.set_xticklabels(checkpoints, rotation=45, ha='right')
    for i, v in enumerate(accuracies):
        ax.text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=9)
    
    # 2. 电话号码检测 F1
    ax = axes[0, 1]
    f1_phones = [results[cp].get('f1_phone', 0) for cp in checkpoints]
    ax.plot(checkpoints, f1_phones, 'o-', linewidth=2, markersize=8, color='#e74c3c')
    ax.set_title('Phone Token F1 Score', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.grid(True, alpha=0.3)
    ax.set_xticklabels(checkpoints, rotation=45, ha='right')
    for i, v in enumerate(f1_phones):
        ax.text(i, v + 0.02, f'{v:.3f}', ha='center', fontsize=9)
    
    # 3. 精确率和召回率对比
    ax = axes[1, 0]
    precisions = [results[cp].get('precision_phone', 0) for cp in checkpoints]
    recalls = [results[cp].get('recall_phone', 0) for cp in checkpoints]
    x = np.arange(len(checkpoints))
    width = 0.35
    ax.bar(x - width/2, precisions, width, label='Precision', color='#2ecc71', alpha=0.8)
    ax.bar(x + width/2, recalls, width, label='Recall', color='#f39c12', alpha=0.8)
    ax.set_title('Phone Token Precision vs Recall', fontsize=12, fontweight='bold')
    ax.set_ylim([0, 1])
    ax.legend()
    ax.set_xticks(x)
    ax.set_xticklabels(checkpoints, rotation=45, ha='right')
    ax.grid(axis='y', alpha=0.3)
    
    # 4. 综合雷达图
    ax = axes[1, 1]
    metrics = ['accuracy', 'precision_phone', 'recall_phone', 'f1_phone', 'precision_non_phone']
    metric_names = ['Accuracy', 'Phone Precision', 'Phone Recall', 'Phone F1', 'Non-Phone Precision']
    
    angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
    angles += angles[:1]
    
    # 选择第一个和最后一个检查点进行对比
    for idx, cp_idx in enumerate([0, -1]):
        cp = checkpoints[cp_idx]
        values = [results[cp].get(m, 0) for m in metrics]
        values += values[:1]
        
        ax.plot(angles, values, 'o-', linewidth=2, 
                label=f'{cp} ({"Initial" if idx == 0 else "Final"})',
                color='#3498db' if idx == 0 else '#e74c3c')
        ax.fill(angles, values, alpha=0.15, 
                color='#3498db' if idx == 0 else '#e74c3c')
    
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(metric_names, fontsize=9)
    ax.set_ylim([0, 1])
    ax.set_title('Performance Radar', fontsize=12, fontweight='bold')
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
    ax.grid(True, alpha=0.3)
    
    plt.suptitle('Classifier Generalization Performance', fontsize=14, fontweight='bold', y=1.02)
    plt.tight_layout()
    
    if save_path:
        os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else '.', exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"💾 训练进展图已保存: {save_path}")
    else:
        plt.show()
    
    plt.close()


def generate_html_report(
    results: Dict[str, Dict],
    output_path: str,
    dataset_name: str = "Test Dataset"
):
    """
    生成HTML格式的报告
    
    Args:
        results: 各检查点的指标字典
        output_path: 输出路径
        dataset_name: 数据集名称
    """
    html_content = f"""
<!DOCTYPE html>
<html>
<head>
    <meta charset="UTF-8">
    <title>分类头泛化性能报告</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 20px;
            background-color: #f5f5f5;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 2px 10px rgba(0,0,0,0.1);
        }}
        h1 {{
            color: #2c3e50;
            border-bottom: 3px solid #3498db;
            padding-bottom: 10px;
        }}
        h2 {{
            color: #34495e;
            margin-top: 30px;
        }}
        table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
        }}
        th, td {{
            border: 1px solid #ddd;
            padding: 12px;
            text-align: center;
        }}
        th {{
            background-color: #3498db;
            color: white;
            font-weight: bold;
        }}
        tr:nth-child(even) {{
            background-color: #f9f9f9;
        }}
        tr:hover {{
            background-color: #f1f1f1;
        }}
        .metric-good {{
            color: #27ae60;
            font-weight: bold;
        }}
        .metric-medium {{
            color: #f39c12;
            font-weight: bold;
        }}
        .metric-poor {{
            color: #e74c3c;
            font-weight: bold;
        }}
        .summary {{
            background-color: #ecf0f1;
            padding: 20px;
            border-radius: 8px;
            margin: 20px 0;
        }}
    </style>
</head>
<body>
    <div class="container">
        <h1>📊 分类头泛化性能测试报告</h1>
        <p><strong>数据集:</strong> {dataset_name}</p>
        <p><strong>测试时间:</strong> {__import__('datetime').datetime.now().strftime('%Y-%m-%d %H:%M:%S')}</p>
        
        <h2>📈 性能指标汇总</h2>
        <table>
            <tr>
                <th>检查点</th>
                <th>准确率</th>
                <th>电话F1</th>
                <th>电话精确率</th>
                <th>电话召回率</th>
                <th>电话比例</th>
            </tr>
    """
    
    for checkpoint, metrics in results.items():
        acc_class = 'metric-good' if metrics.get('accuracy', 0) > 0.95 else ('metric-medium' if metrics.get('accuracy', 0) > 0.9 else 'metric-poor')
        f1_class = 'metric-good' if metrics.get('f1_phone', 0) > 0.8 else ('metric-medium' if metrics.get('f1_phone', 0) > 0.6 else 'metric-poor')
        
        html_content += f"""
            <tr>
                <td><strong>{checkpoint}</strong></td>
                <td class="{acc_class}">{metrics.get('accuracy', 0):.4f}</td>
                <td class="{f1_class}">{metrics.get('f1_phone', 0):.4f}</td>
                <td>{metrics.get('precision_phone', 0):.4f}</td>
                <td>{metrics.get('recall_phone', 0):.4f}</td>
                <td>{metrics.get('phone_ratio', 0):.2%}</td>
            </tr>
        """
    
    html_content += """
        </table>
        
        <h2>📋 指标说明</h2>
        <div class="summary">
            <ul>
                <li><strong>准确率 (Accuracy):</strong> 所有token中被正确分类的比例</li>
                <li><strong>精确率 (Precision):</strong> 预测为电话号码的token中真正是电话号码的比例</li>
                <li><strong>召回率 (Recall):</strong> 真实电话号码token中被正确检测出的比例</li>
                <li><strong>F1分数:</strong> 精确率和召回率的调和平均</li>
            </ul>
        </div>
    </div>
</body>
</html>
    """
    
    os.makedirs(os.path.dirname(output_path) if os.path.dirname(output_path) else '.', exist_ok=True)
    with open(output_path, 'w', encoding='utf-8') as f:
        f.write(html_content)
    
    print(f"💾 HTML报告已保存: {output_path}")
