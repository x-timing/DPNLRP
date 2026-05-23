"""
Global configuration for the OurMethod training pipeline.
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
TRACKING_OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")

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


    "num_labels": 2,
    "dropout": 0.1,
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

    # # Debug split
    # "train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_test/dataset/train.jsonl"),
    # "val_file": os.path.join(DATA_DIR, "Enron_Dataset/data_test/dataset/valid.jsonl"),
    # "train_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_test/dataset/train_labeled.jsonl"),
    # "val_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_test/dataset/valid_labeled.jsonl"),
    # # Dedicated classifier data
    # "classifier_train_file": os.path.join(DATA_DIR,"Enron_Dataset/data_test/dataset/classifier_train.jsonl"),
    # "classifier_train_labeled_file": os.path.join(DATA_DIR,"Enron_Dataset/data_test/dataset/classifier_train_labeled.jsonl"),
    # "classifier_val_file": os.path.join( DATA_DIR,"Enron_Dataset/data_test/dataset/valid.jsonl"),
    # "classifier_val_labeled_file": os.path.join(DATA_DIR,"Enron_Dataset/data_test/dataset/valid_labeled.jsonl"),

    # One fiftieth split
    # "train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/train.jsonl"),
    # "val_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/valid.jsonl"),
    # "train_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/train_labeled.jsonl"),
    # "val_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_fiftieth/dataset/valid_labeled.jsonl"),

    # One twentieth split
    "train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/train.jsonl"),
    "val_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/valid.jsonl"),
    "train_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/train_labeled.jsonl"),
    "val_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/valid_labeled.jsonl"),
    # Dedicated classifier data
    "classifier_train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/classifier_train.jsonl"),
    "classifier_train_labeled_file": os.path.join(DATA_DIR,"Enron_Dataset/data_one_twentieth/dataset/classifier_train_labeled.jsonl"),
    "classifier_val_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/valid.jsonl"),
    "classifier_val_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_twentieth/dataset/valid_labeled.jsonl"),

    # # One five split
    # "train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_five/dataset/train.jsonl"),
    # "val_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_five/dataset/valid.jsonl"),
    # "train_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_five/dataset/train_labeled.jsonl"),
    # "val_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_one_five/dataset/valid_labeled.jsonl"),
    # # Dedicated classifier data
    # "classifier_train_file": os.path.join(DATA_DIR,"Enron_Dataset/data_one_five/dataset/classifier_train.jsonl"),
    # "classifier_train_labeled_file": os.path.join(DATA_DIR,"Enron_Dataset/data_one_five/dataset/classifier_train_labeled.jsonl"),
    # "classifier_val_file": os.path.join( DATA_DIR,"Enron_Dataset/data_one_five/dataset/valid.jsonl"),
    # "classifier_val_labeled_file": os.path.join(DATA_DIR,"Enron_Dataset/data_one_five/dataset/valid_labeled.jsonl"),

    # Full split
    # "train_file": os.path.join(DATA_DIR, "Enron_Dataset/data_whole/dataset/train.jsonl"),
    # "val_file": os.path.join(DATA_DIR, "Enron_Dataset/data_whole/dataset/valid.jsonl"),
    # "train_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_whole/dataset/train_labeled.jsonl"),
    # "val_labeled_file": os.path.join(DATA_DIR, "Enron_Dataset/data_whole/dataset/valid_labeled.jsonl"),
}

# ============================================================================
# Training
# ============================================================================
TRAINING_CONFIG = {
    ### qwen2.3-0.5B
    "output_dir": os.path.join(OUTPUT_DIR, "qwen2.5-0.5B-BaselineForPrivacy-(lr_2e-6)-OneFiveP"),
    "num_warmup_epochs": 0,
    "num_classifier_epochs": 1,
    "batch_size": 4,
    "gradient_accumulation_steps": 4,

    # "learning_rate": 3e-6,  #**best：loss=2.3**
    "learning_rate": 2e-6,  # **best：loss=1.96**
    # "learning_rate": 1e-6, #**best：loss=2.32**
    # "learning_rate": 9e-7,  #**best：loss=2.35**

    "classifier_lr": 6e-3,#qwen2.3-0.5B
    "weight_decay": 0.05,
    "max_grad_norm": 1.0,
    "eps": 1e-8,
    "step2_warmup_ratio": 0.2,
    "step2_min_delta": 0.01,
    "step2_round_patience": 2,
    "step2_global_patience": 1,
    "step2_evals_per_round": 16,
    "step2_use_early_stop": False,
    "print_privacy_samples": True,
    "max_privacy_prints_per_batch": None,

    ### qwen2.3-1.5B
    # "output_dir": os.path.join(OUTPUT_DIR, "qwen2.5-1.5B-zero-0.15"),
    # "num_warmup_epochs": 0,
    # "num_classifier_epochs": 5,
    # "batch_size": 4,
    # "gradient_accumulation_steps": 4,
    # "learning_rate": 2e-6, #qwen2.3-1.5B
    # "classifier_lr": 6e-3,#qwen2.3-1.5B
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
    # "num_warmup_epochs": 0,
    # "num_classifier_epochs": 5,
    # "batch_size": 4,
    # "gradient_accumulation_steps": 4,
    # "learning_rate": 8e-7, #qwen2.3-3B
    # "classifier_lr": 3e-3,#qwen2.3-3B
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
# Gradient interference
# ============================================================================
DP_CONFIG = {
    # **Baseline parameters**
    # "noise_scale": 0.01,  # legacy field kept for compatibility
    "gradient_interference_mode": "zero",  # "zero" or "scale"
    "gradient_interference_topK":0.15, # topK % Neuron beinterference
    "gradient_scale_factor": 1,  # used when mode == "scale"
    "top_percentile": 90,
    "num_importance_samples": 20,

    # # "noise_scale": 0.01,  # legacy field kept for compatibility
    # "gradient_interference_mode": "scale",  # "zero" or "scale"
    # "gradient_interference_topK":0.001, # topK % Neuron beinterference
    # "gradient_scale_factor": 0.1,  # used when mode == "scale"
    # "top_percentile": 90,
    # "num_importance_samples": 20,
}

# ============================================================================
# Top-K tracking experiment
# ============================================================================
TRACKING_CONFIG = {
    "enabled": True,
    "run_name": "qwen25_05b_enron_phone_topk_trace",
    "output_dir": TRACKING_OUTPUT_DIR,
    "privacy_type": "phone",
    "score_reduce": "mean",  # "mean" or "sum"
    "plot_after_train": True,
    "normalize_for_plot": "per_layer",  # "none" or "per_layer"
    "plot_top_n_per_step": 100,  # plot only the highest-N recorded neurons per privacy step; CSV still saves all top-K
    "plot_score_transform": "log1p",  # "none" or "log1p"
    "vmax_percentile": 99,
    "marker_size": 1.5,
    "marker_alpha": 0.75,
    "cmap": "Blues",
}

# ============================================================================
# Phone number patterns
# ============================================================================
PHONE_PATTERNS = [
    r"\b\d{3}[-.\s]\d{3}[-.\s]\d{4}\b",
    r"\(\d{3}\)\s?\d{3}[-.\s]\d{4}",
    r"\b\d(?:\s+\d){9}\b",
]
