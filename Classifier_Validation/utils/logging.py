"""
日志和打印工具
"""
from typing import Dict, Any


def print_section(title: str, width: int = 80):
    """打印分隔线和标题"""
    print("\n" + "="*width)
    print(title)
    print("="*width)


def print_subsection(title: str, width: int = 80):
    """打印子标题"""
    print("\n" + "-"*width)
    print(title)
    print("-"*width)


def print_config(config: Dict[str, Any], title: str = "Configuration"):
    """打印配置信息"""
    print_section(title)
    for key, value in config.items():
        if isinstance(value, dict):
            print(f"\n{key}:")
            for k, v in value.items():
                print(f"  {k}: {v}")
        else:
            print(f"{key}: {value}")


def print_metrics(metrics: Dict[str, Any], prefix: str = ""):
    """打印评估指标"""
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{prefix}{key}: {value:.4f}")
        else:
            print(f"{prefix}{key}: {value}")
