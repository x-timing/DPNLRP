"""
DPNLPR Classifier_Validation Package
选择性差分隐私训练包
"""

__version__ = "1.0.0"
__author__ = "Your Name"

# ✅ 修改：使用绝对导入
from Location_Validation import config
from Location_Validation import data
from Location_Validation import models
from Location_Validation import training
from Location_Validation import utils

try:
    from Location_Validation import tests
except ImportError:
    tests = None

__all__ = [
    'config',
    'data',
    'models',
    'training',
    'utils',
    'tests',
]
