"""Configuration for the DEPN control experiment."""

from pathlib import Path

from OurMethod.config import DATA_CONFIG as OUR_DATA_CONFIG
from OurMethod.config import DEVICE_CONFIG as OUR_DEVICE_CONFIG
from OurMethod.config import MODEL_CONFIG as OUR_MODEL_CONFIG


BASE_DIR = Path(__file__).resolve().parent
PROJECT_DIR = BASE_DIR.parent
DATA_DIR = PROJECT_DIR / "data"
OUTPUT_DIR = BASE_DIR / "outputs"


DEVICE_CONFIG = dict(OUR_DEVICE_CONFIG)


MODEL_CONFIG = dict(OUR_MODEL_CONFIG)
MODEL_CONFIG["base_model_dir"] = Path(MODEL_CONFIG["model_dir"])
MODEL_CONFIG["privacy_training_output_dir"] = (
    PROJECT_DIR
    / "Trainedmodels"
    / "qwen2.5-0.5B-BaselineForPrivacy-lr2e6-ALL-2"
)
MODEL_CONFIG["model_dir"] = MODEL_CONFIG["privacy_training_output_dir"] / "round_1"


WHOLE_DATA_DIR = DATA_DIR / "Enron_Dataset" / "data_whole"
WHOLE_DATASET_DIR = WHOLE_DATA_DIR / "dataset"


DATA_CONFIG = {
    "dataset_name": OUR_DATA_CONFIG["dataset_name"],
    "data_fraction": "data_whole",
    "train_file": WHOLE_DATASET_DIR / "train.jsonl",
    "val_file": WHOLE_DATASET_DIR / "valid.jsonl",
    "val_labeled_file": WHOLE_DATASET_DIR / "valid_labeled.jsonl",
    "detection_file": WHOLE_DATA_DIR / "Tel_dedup.jsonl",
    "max_length": OUR_DATA_CONFIG["max_length"],
    "stride": OUR_DATA_CONFIG["stride"],
    "min_length": OUR_DATA_CONFIG["min_length"],
    "detection_min_length": 1,
}


DATA_SPLIT_NAME = Path(DATA_CONFIG["train_file"]).parent.parent.name
MODEL_CHECKPOINT_NAME = (
    f"{Path(MODEL_CONFIG['privacy_training_output_dir']).name}-"
    f"{Path(MODEL_CONFIG['model_dir']).name}"
)


DEPN_CONFIG = {
    "output_dir": OUTPUT_DIR / f"{MODEL_CONFIG['model_name']}-DEPN-{DATA_SPLIT_NAME}-{MODEL_CHECKPOINT_NAME}",
    "ig_steps": 160,
    "ig_batch_size": 16,
    "candidate_threshold_ratio": 0.1,
    "vote_ratio": 0.5,
    "erase_neuron_num": 20,
    "erase_neuron_nums": [20, 50, 80, 100, 120, 150, 180, 200],
    "detection_exposure_threshold": 10.0,
    "detection_eval_limit": 200,
    "exposure_limit": 200,
    "max_detection_samples": 20,
    "detection_batch_size": 1,
    "ppl_batch_size": 4,
    "ppl_eval_batches": None,
    "ppl_repeats": 3,
    "score_mode": "probability",
    "save_edited_model": False,
    "save_sweep_models": True,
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
