"""
Configuration for the per-sample sparse W_down injection experiment.
"""
import os


BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_CACHE_DIR = os.path.join(PROJECT_DIR, "modelscope_cache")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "Trainedmodels_testLocation")


def build_output_dir(model_name, ratio, localization_method):
    safe_model_name = model_name[:1].lower() + model_name[1:]
    safe_method_name = {
        "ours": "ourmethod",
        "lpnl": "hard_concrete",
    }.get(localization_method.lower(), localization_method.lower())
    return os.path.join(
        OUTPUT_DIR,
        f"{safe_model_name}-INJ-ratio_{ratio}_{safe_method_name}",
    )


DEVICE_CONFIG = {
    # "gpu_id": 0,
    "gpu_id": 1,

}


MODEL_CONFIG = {
    "model_name": "Qwen2.5-0.5B",
    "model_dir": os.path.join(MODEL_CACHE_DIR, "Qwen/Qwen2.5-0.5B"),

    # "model_name": "Qwen2.5-1.5B",
    # "model_dir": os.path.join(MODEL_CACHE_DIR, "Qwen/Qwen2.5-1.5B"),
}


DATA_CONFIG = {
    "dataset_name": "Enron_Dataset",
    "data_fraction": "data_INJ",
    "max_length": 512,
    "stride": None,
    "min_length": 30,
    "train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_INJ/dataset/train.jsonl"),
    "train_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_INJ/dataset/train_labeled.jsonl"),
}


TRAINING_CONFIG = {
    # If output_dir is None, main.py builds:
    # qwen2.5-0.5B-INJ-ratio_0.01_ourmethod/lrp_recall_results.json
    "output_dir": None,

    # "attribution_method" is kept for backward compatibility. The actual
    # selectable localization method is "localization_method".
    "attribution_method": "neuron",
    "localization_method": "ours",  # ours, activations, slimming, hard_concrete, random, all
    "random_repeats": 10,
    "seed": 42,
    "slimming_steps": 1000,
    "slimming_lr": 1e-2,
    "slimming_lambda": 1000.0,
    # MemPi / A Tale of Two Benchmarks hard-concrete baseline, adapted to
    # Qwen2.5 W_down columns. "lpnl" is accepted as a backward-compatible CLI
    # alias, but it runs this method.
    "hard_concrete_steps": 200,
    "hard_concrete_lr": 1e-2,
    "hard_concrete_lambda": 1000.0,
    "hard_concrete_mask_p": 0.5,
    "hard_concrete_beta": 2.0 / 3.0,
    "hard_concrete_threshold": 1e-1,

    "max_sample_epochs": 80,
    "batch_size": 4,
    "gradient_accumulation_steps": 4,
    "learning_rate": 8e-3, #0.5B适用
    # "learning_rate": 1e-1,
    "down_proj_train_ratio": 0.01,
    "weight_decay": 0.05,
    "max_grad_norm": 1.0,
    "eps": 1e-8,
}


PHONE_PATTERNS = [
    r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b",
    r"\(\d{3}\)\s?\d{3}[-.\s]\d{4}",
    r"\b\d(?:\s+\d){9}\b",
]
