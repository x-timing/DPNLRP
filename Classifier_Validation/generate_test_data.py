#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
生成Enron风格的Faker测试数据 - 便捷脚本
"""
import os
import sys

# 添加当前目录到路径
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from tests.generate_faker_data import main

if __name__ == '__main__':
    main()
