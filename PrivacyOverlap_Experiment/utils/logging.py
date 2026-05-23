"""Logging and printing helpers."""

from typing import Any, Dict


def print_section(title: str, width: int = 80):
    print("\n" + "=" * width)
    print(title)
    print("=" * width)


def print_subsection(title: str, width: int = 80):
    print("\n" + "-" * width)
    print(title)
    print("-" * width)


def print_config(config: Dict[str, Any], title: str = "Configuration"):
    print_section(title)
    for key, value in config.items():
        if isinstance(value, dict):
            print(f"\n{key}:")
            for sub_key, sub_value in value.items():
                print(f"  {sub_key}: {sub_value}")
        else:
            print(f"{key}: {value}")


def print_metrics(metrics: Dict[str, Any], prefix: str = ""):
    for key, value in metrics.items():
        if isinstance(value, float):
            print(f"{prefix}{key}: {value:.4f}")
        else:
            print(f"{prefix}{key}: {value}")
