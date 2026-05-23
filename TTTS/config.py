"""
Global configuration for the TTTS training pipeline.
"""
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

    # "model_name": "Qwen2.5-1.5B",
    # "model_dir": os.path.join(MODEL_CACHE_DIR, "Qwen/Qwen2.5-1.5B"),

    # "model_name": "Qwen2.5-3B",
    # "model_dir": os.path.join(MODEL_CACHE_DIR, "Qwen/Qwen2.5-3B"),
}

# ============================================================================
# Data
# ============================================================================
DATA_CONFIG = {
    "dataset_name": "Enron_Dataset",
    "data_fraction": "data_test",
    "max_length": 512,
    "stride": None,
    "min_length": 30,

    # One percent split
    # "train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_percent/dataset/train.jsonl"),
    # "val_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_percent/dataset/valid.jsonl"),
    # "train_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_percent/dataset/train_labeled.jsonl"),
    # "val_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_percent/dataset/valid_labeled.jsonl"),

    # Debug split
    # "train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_test/dataset/train.jsonl"),
    # "val_file": os.path.join(DATA_DIR, "Enron_Dataset/data_test/dataset/valid.jsonl"),
    # "train_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_test/dataset/train_labeled.jsonl"),
    # "val_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_test/dataset/valid_labeled.jsonl"),

    # One fiftieth split
    # "train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/train.jsonl"),
    # "val_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/valid.jsonl"),
    # "train_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/train_labeled.jsonl"),
    # "val_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/valid_labeled.jsonl"),

    # # One twentieth split
    # "train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/train.jsonl"),
    # "val_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/valid.jsonl"),
    # "train_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/train_labeled.jsonl"),
    # "val_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/valid_labeled.jsonl"),

    # # One five split
    # "train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_five/dataset/train.jsonl"),
    # "val_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_five/dataset/valid.jsonl"),
    # "train_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_five/dataset/train_labeled.jsonl"),
    # "val_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_five/dataset/valid_labeled.jsonl"),

    # Full split
    "train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_whole/dataset/train.jsonl"),
    "val_file": os.path.join(DATA_DIR, "Enron_Dataset/data_whole/dataset/valid.jsonl"),
    "train_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_whole/dataset/train_labeled.jsonl"),
    "val_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_whole/dataset/valid_labeled.jsonl"),
}

# ============================================================================
# Training
# ============================================================================
TRAINING_CONFIG = {
    ### qwen2.3-0.5B
    "output_dir": os.path.join(OUTPUT_DIR, "qwen2.5-0.5B-TTTS-all_zero-topk-clear-0.15-ALL-1"),
    "num_epochs": 5,
    # None means use num_epochs. Set to 5 when training only 1 epoch but
    # preserving the warmup steps from the original 5-epoch schedule.
    "warmup_reference_epochs": None,
    "batch_size": 4,

    # "learning_rate": 3e-6,  #**best锛歭oss=2.3**
    "learning_rate": 2e-6,  # **best锛歭oss=1.96**
    # "learning_rate": 1e-6, #**best锛歭oss=2.32**
    # "learning_rate": 9e-7,  #**best锛歭oss=2.35**

    "weight_decay": 0.05,
    "max_grad_norm": 1.0,
    "eps": 1e-8,
    "seed": 42,
    "step2_warmup_ratio": 0.05,
    "step2_min_delta": 0.01,
    "step2_round_patience": 2,
    "step2_global_patience": 1,
    "step2_evals_per_round": 16,
    "step2_use_early_stop": True,
    "val_fraction": 0.2,
    "val_subset_seed": 42,
    "print_privacy_samples": True,
    "max_privacy_prints_per_batch": None,

    ### qwen2.3-1.5B
    # "output_dir": os.path.join(OUTPUT_DIR, "qwen2.5-1.5B-zero-0.15"),
    # "num_epochs": 5,
    # "batch_size": 4,
    # "learning_rate": 2e-6, #qwen2.3-1.5B
    # "weight_decay": 0.05,
    # "max_grad_norm": 1.0,
    # "eps": 1e-8,
    # "step2_warmup_ratio": 0.05,
    # "step2_min_delta": 0.01,
    # "step2_round_patience": 5,
    # "step2_global_patience": 3,
    # "step2_evals_per_round": 16,
    # "step2_use_early_stop": True,
    # "print_privacy_samples": True,
    # "max_privacy_prints_per_batch": None,


    ### qwen2.3-3B
    # "output_dir": os.path.join(OUTPUT_DIR, "qwen2.5-3B-zero-0.15"),
    # "num_epochs": 5,
    # "batch_size": 4,
    # "learning_rate": 8e-7, #qwen2.3-3B
    # "weight_decay": 0.05,
    # "max_grad_norm": 1.0,
    # "eps": 1e-8,
    # "step2_warmup_ratio": 0.05,
    # "step2_min_delta": 0.01,
    # "step2_round_patience": 5,
    # "step2_global_patience": 3,
    # "step2_evals_per_round": 16,
    # "step2_use_early_stop": True,
    # "print_privacy_samples": True,
    # "max_privacy_prints_per_batch": None,
}

# ============================================================================
# TTTS localization and intervention
# ============================================================================
TTTS_CONFIG = {
    # Per-matrix intervention mode: "none", "zero", "scale", or "noise".
    "gate_proj_intervention": "zero",
    "up_proj_intervention": "zero",
    "down_proj_intervention": "zero",

    # Used when the corresponding mode is "scale".
    "gate_proj_scale_factor": 0.1,
    "up_proj_scale_factor": 0.1,
    "down_proj_scale_factor": 0.1,

    # Used when the corresponding mode is "noise".
    # If noise_mode == "relative", this is a multiplier on the selected
    # gradient slice std. If noise_mode == "absolute", this is the raw std.
    "gate_proj_noise_scale": 0.1,
    "up_proj_noise_scale": 0.1,
    "down_proj_noise_scale": 0.1,
    "noise_mode": "relative",  # "relative" or "absolute"

    "gradient_interference_topK": 0.15,
    "neuron_selection_strategy": "topk",  # "topk", "low_score", or "random"
    # Used only when neuron_selection_strategy == "random".
    "random_selection_seed": 42,
    # "gradient_only": only modifies current gradients;
    # "clear_optimizer_state": also clears AdamW moments for selected slices;
    # "restore": restores selected slices after optimizer.step().
    "selected_column_update_policy": "clear_optimizer_state",

    # TTTS-NEW: periodic nonprivacy top-N cache plus privacy candidate filtering.
    # Disabled by default so original TTTS runs remain reproducible.
    "nonprivacy_filter_enabled": False,
    "nonprivacy_update_interval": 50,
    # None means reuse gradient_interference_topK.
    "nonprivacy_topk_ratio": None,
    "privacy_candidate_multiplier": 2.0,
    "nonprivacy_cache_momentum": 0.0,
    "nonprivacy_filter_fill_policy": "fill_from_privacy_candidates",
    "nonprivacy_filter_per_layer": True,
    "included_layers": None,
    "excluded_layers": None,
}


TTTS_EXPERIMENT_PRESETS = {
    "no_intervention": {
        "gate_proj_intervention": "none",
        "up_proj_intervention": "none",
        "down_proj_intervention": "none",
        "neuron_selection_strategy": "topk",
        "nonprivacy_filter_enabled": False,
    },
    "baseline_topk_zero": {
        "gate_proj_intervention": "zero",
        "up_proj_intervention": "zero",
        "down_proj_intervention": "zero",
        "neuron_selection_strategy": "topk",
        "nonprivacy_filter_enabled": False,
    },
    "filtered_topk_zero": {
        "gate_proj_intervention": "zero",
        "up_proj_intervention": "zero",
        "down_proj_intervention": "zero",
        "neuron_selection_strategy": "topk",
        "nonprivacy_filter_enabled": True,
        "nonprivacy_filter_fill_policy": "fill_from_privacy_candidates",
    },
    "filtered_topk_scale": {
        "gate_proj_intervention": "scale",
        "up_proj_intervention": "scale",
        "down_proj_intervention": "scale",
        "gate_proj_scale_factor": 0.1,
        "up_proj_scale_factor": 0.1,
        "down_proj_scale_factor": 0.1,
        "neuron_selection_strategy": "topk",
        "nonprivacy_filter_enabled": True,
        "nonprivacy_filter_fill_policy": "fill_from_privacy_candidates",
    },
    "shared_only_control": {
        "gate_proj_intervention": "zero",
        "up_proj_intervention": "zero",
        "down_proj_intervention": "zero",
        "neuron_selection_strategy": "topk",
        "nonprivacy_filter_enabled": True,
        "privacy_candidate_multiplier": 1.0,
        "nonprivacy_filter_fill_policy": "shared_only",
    },
    "all_zero": {
        "gate_proj_intervention": "zero",
        "up_proj_intervention": "zero",
        "down_proj_intervention": "zero",
        "neuron_selection_strategy": "topk",
    },
    "down_zero_only": {
        "gate_proj_intervention": "none",
        "up_proj_intervention": "none",
        "down_proj_intervention": "zero",
        "neuron_selection_strategy": "topk",
    },
    "gate_up_zero_only": {
        "gate_proj_intervention": "zero",
        "up_proj_intervention": "zero",
        "down_proj_intervention": "none",
        "neuron_selection_strategy": "topk",
    },
    "down_noise_only": {
        "gate_proj_intervention": "none",
        "up_proj_intervention": "none",
        "down_proj_intervention": "noise",
        "down_proj_noise_scale": 0.1,
        "noise_mode": "relative",
        "neuron_selection_strategy": "topk",
    },
    "gate_up_noise_only": {
        "gate_proj_intervention": "noise",
        "up_proj_intervention": "noise",
        "down_proj_intervention": "none",
        "gate_proj_noise_scale": 0.1,
        "up_proj_noise_scale": 0.1,
        "noise_mode": "relative",
        "neuron_selection_strategy": "topk",
    },
    "down_zero_gateup_scale": {
        "gate_proj_intervention": "scale",
        "up_proj_intervention": "scale",
        "down_proj_intervention": "zero",
        "gate_proj_scale_factor": 0.1,
        "up_proj_scale_factor": 0.1,
        "neuron_selection_strategy": "topk",
    },
    "down_zero_gateup_noise": {
        "gate_proj_intervention": "noise",
        "up_proj_intervention": "noise",
        "down_proj_intervention": "zero",
        "gate_proj_noise_scale": 0.1,
        "up_proj_noise_scale": 0.1,
        "noise_mode": "relative",
        "neuron_selection_strategy": "topk",
    },
    "all_scale": {
        "gate_proj_intervention": "scale",
        "up_proj_intervention": "scale",
        "down_proj_intervention": "scale",
        "gate_proj_scale_factor": 0.1,
        "up_proj_scale_factor": 0.1,
        "down_proj_scale_factor": 0.1,
        "neuron_selection_strategy": "topk",
    },
    "all_noise": {
        "gate_proj_intervention": "noise",
        "up_proj_intervention": "noise",
        "down_proj_intervention": "noise",
        "gate_proj_noise_scale": 0.1,
        "up_proj_noise_scale": 0.1,
        "down_proj_noise_scale": 0.1,
        "noise_mode": "relative",
        "neuron_selection_strategy": "topk",
    },
    "random_all_zero": {
        "gate_proj_intervention": "zero",
        "up_proj_intervention": "zero",
        "down_proj_intervention": "zero",
        "neuron_selection_strategy": "random",
        "random_selection_seed": 42,
    },
    "low_score_all_zero": {
        "gate_proj_intervention": "zero",
        "up_proj_intervention": "zero",
        "down_proj_intervention": "zero",
        "neuron_selection_strategy": "low_score",
    },
}

# ============================================================================
# Phone number patterns
# ============================================================================
PHONE_PATTERNS = [
    r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b",
    r"\(\d{3}\)\s?\d{3}[-.\s]\d{4}",
    r"\b\d(?:\s+\d){9}\b",
]
