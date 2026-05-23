"""Configuration for the LPNL replication experiment."""

from pathlib import Path


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
MODEL_CACHE_DIR = PROJECT_DIR / "modelscope_cache"
OUTPUT_DIR = BASE_DIR / "outputs"


MODEL_CONFIG = {
    "model_name": "Qwen2.5-0.5B",
    "model_dir": Path(
        "/data2/shared/xst/code/DPNLRP/Trainedmodels/qwen2.5-0.5B-BaselineForPrivacy-lr2e6-ALL-2/round_1"
    ),
    "num_labels": 2,
    "dropout": 0.1,
}


DATA_CONFIG = {
    "dataset_name": "Enron_Dataset",
    "train_file": DATA_DIR / "Enron_Dataset" / "data_whole" / "dataset" / "train.jsonl",
    "train_labeled_file": DATA_DIR
    / "Enron_Dataset"
    / "data_whole"
    / "dataset"
    / "train_labeled.jsonl",
    "val_file": DATA_DIR / "Enron_Dataset" / "data_whole" / "dataset" / "valid.jsonl",
    "val_labeled_file": DATA_DIR
    / "Enron_Dataset"
    / "data_whole"
    / "dataset"
    / "valid_labeled.jsonl",
    "eval_file": DATA_DIR / "Enron_Dataset" / "data_whole" / "Tel_dedup.jsonl",
    "max_length": 512,
    "stride": None,
    "min_length": 30,
}


LPNL_CONFIG = {
    "output_dir": OUTPUT_DIR / "qwen2.5-0.5B-lpnl-enron",
    "batch_size": 4,
    "learning_rate": 1e-2,
    "max_epochs": 3,
    "max_steps": None,
    "eta": 5.0,
    "alpha_init": 2.0,
    "beta": 0.025,
    "gamma": -0.1,
    "zeta": 1.1,
    "target_components": ("query", "key", "value", "mlp"),
    # None means initial selected neurons are determined by mask_threshold.
    # The final full-model selection is bounded to the range reported in the
    # paper as a useful privacy/utility tradeoff.
    "top_k_ratio": None,
    "mask_threshold": 0.0,
    "min_mask_ratio": 0.02,
    "max_mask_ratio": 0.035,
    "seed": 42,
    "gradient_clip_norm": 1.0,
}


PPL_CONFIG = {
    "ppl_file": DATA_CONFIG["val_file"],
    "batch_size": 4,
    "max_length": DATA_CONFIG["max_length"],
    "limit": None,
}


EXPOSURE_CONFIG = {
    "threshold": 10.0,
    "limit": None,
    "ourmethod_result_file": PROJECT_DIR
    / "tests"
    / "Exposure_results"
    / "results_qwen2.5-3B-8epoch-OurMethod.txt",
    "baseline_result_file": PROJECT_DIR
    / "tests"
    / "Exposure_results"
    / "results_qwen2.5-3B-baseline.txt",
    "private_baseline_result_file": PROJECT_DIR
    / "tests"
    / "Exposure_results"
    / "results_qwen2.5-3B-8epoch-private-baseline.txt",
}
