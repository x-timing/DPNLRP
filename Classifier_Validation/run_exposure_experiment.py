#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
隐私检测头能力验证实验 - 运行入口

快速启动命令：
    python -m Classifier_Validation.run_exposure_experiment

完整参数：
    python -m Classifier_Validation.run_exposure_experiment \
        --tel_jsonl /path/to/Tel.jsonl \
        --top_k 20 \
        --output_dir ./results
"""
import sys
from Classifier_Validation.exposure_experiment import run_experiment

if __name__ == '__main__':
    # 直接调用核心函数
    run_experiment()
