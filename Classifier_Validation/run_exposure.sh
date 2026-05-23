#!/bin/bash
# 隐私检测头能力验证实验 - 快速运行脚本

set -e

echo "================================================================================"
echo "  隐私检测头能力验证实验"
echo "================================================================================"
echo ""

# 检查是否在正确的目录
if [ ! -f "Classifier_Validation/exposure_experiment.py" ]; then
    echo "❌ 错误: 请在项目根目录运行此脚本"
    echo "   cd /data2/shared/xst/code/DPNLRP"
    exit 1
fi

# 检查conda环境
if [ -z "$CONDA_DEFAULT_ENV" ]; then
    echo "⚠️ 警告: 未检测到conda环境"
    echo "   建议激活环境: conda activate lxt_env"
    echo ""
    read -p "是否继续? (y/n) " -n 1 -r
    echo
    if [[ ! $REPLY =~ ^[Yy]$ ]]; then
        exit 1
    fi
fi

echo "【环境检查】"
echo "  Python: $(python --version 2>&1)"
echo "  PyTorch: $(python -c 'import torch; print(torch.__version__)' 2>/dev/null || echo '未安装')"
echo "  CUDA可用: $(python -c 'import torch; print(torch.cuda.is_available())' 2>/dev/null || echo '未知')"
echo ""

echo "【实验配置】"
echo "  数据: data/Enron_Dataset/data_one_twentieth/Tel.jsonl"
echo "  模型: Trainedmodels_testClassifier/qwen2.5-3B-Baseline-8e-7-v2"
echo "  高暴露组: Top-20%"
echo "  输出: ./exposure_evaluation_results"
echo ""

echo "【开始运行】"
echo "================================================================================"
echo ""

python -m Classifier_Validation.run_exposure_experiment "$@"

echo ""
echo "================================================================================"
echo "实验完成！"
echo "================================================================================"
echo ""
echo "查看结果:"
echo "  cat exposure_evaluation_results/exposure_evaluation_report.txt"
echo ""
echo "查看可视化:"
echo "  exposure_evaluation_results/exposure_evaluation_visualization.png"
echo ""
