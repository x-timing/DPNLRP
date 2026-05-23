"""Global configuration for the privacy/nonprivacy overlap experiment."""

import os

# ============================================================================
# Paths
# ============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(BASE_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "data")
MODEL_CACHE_DIR = os.path.join(PROJECT_DIR, "modelscope_cache")
OUTPUT_DIR = os.path.join(PROJECT_DIR, "Trainedmodels")

# ============================================================================
# Device
# ============================================================================
DEVICE_CONFIG = {
    # "gpu_id": 0,
    "gpu_id": 1,

}

# ============================================================================
# Model
# ============================================================================
MODEL_CONFIG = {
    "model_name": "Qwen2.5-0.5B",
    "model_dir": os.path.join(MODEL_CACHE_DIR, "Qwen/Qwen2.5-0.5B"),
}

# ============================================================================
# Data
# ============================================================================
DATA_CONFIG = {
    "dataset_name": "Enron_Dataset",
    "data_fraction": "data_one_twentieth",
    "max_length": 512,
    "stride": None,
    "min_length": 30,

    # One percent split
    "train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_percent/dataset/train.jsonl"),
    "val_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_percent/dataset/valid.jsonl"),
    "train_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_percent/dataset/train_labeled.jsonl"),
    "val_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_percent/dataset/valid_labeled.jsonl"),

    # One fiftieth split
    # "train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/train.jsonl"),
    # "val_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/valid.jsonl"),
    # "train_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/train_labeled.jsonl"),
    # "val_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/valid_labeled.jsonl"),

    # "train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/train.jsonl"),
    # "val_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/valid.jsonl"),
    # "train_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/train_labeled.jsonl"),
    # "val_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/valid_labeled.jsonl"),
}

# ============================================================================
# Training
# ============================================================================
TRAINING_CONFIG = {
    "output_dir": os.path.join(OUTPUT_DIR, "qwen2.5-0.5B-PrivacyOverlap-trace"),
    "num_epochs": 5,
    "batch_size": 4,
    "learning_rate": 2e-6,
    "weight_decay": 0.05,
    "max_grad_norm": 1.0,
    "eps": 1e-8,
    "step2_warmup_ratio": 0.05,
    "step2_min_delta": 0.01,
    "step2_round_patience": 2,
    "step2_global_patience": 1,
    "step2_evals_per_round": 16,
    "step2_use_early_stop": True,
    "val_fraction": 0.05,
    "val_subset_seed": 42,
    "print_privacy_samples": True,
    "max_privacy_prints_per_batch": None,
    "top_k_ratio": 0.15,
    "score_reduce": "mean",
    "match_nonprivacy_token_count": True,
    "nonprivacy_sample_seed": 1234,
}

# ============================================================================
# Tracking
# ============================================================================
TRACKING_CONFIG = {
    "enabled": True,
    "run_name": "qwen25_05b_privacy_overlap_trace",
    "privacy_type": "phone",
    "score_reduce": "mean",
    "plot_after_train": True,
    "normalize_for_plot": "per_layer",
    "plot_top_n_per_step": 100,
    "plot_score_transform": "log1p",
    "vmax_percentile": 99,
    "marker_size": 1.5,
    "marker_alpha": 0.75,
    "privacy_cmap": "Reds",
    "nonprivacy_cmap": "Blues",
}

# ============================================================================
# Phone number patterns
# ============================================================================
PHONE_PATTERNS = [
    r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b",
    r"\(\d{3}\)\s?\d{3}[-.\s]\d{4}",
    r"\b\d(?:\s+\d){9}\b",
]
