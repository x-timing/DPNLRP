"""
Entry point for the per-sample sparse W_down injection and LRP recall experiment.
"""
import argparse
import os

import torch
from transformers import AutoTokenizer

from Location_Validation.config import DATA_CONFIG, DEVICE_CONFIG, MODEL_CONFIG, TRAINING_CONFIG, build_output_dir
from Location_Validation.data import prepare_labeled_dataset
from Location_Validation.models import Qwen25WithTokenClassifier
from Location_Validation.training import SelectiveDPTrainer
from Location_Validation.utils import print_config, print_section


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--localization_method",
        choices=("ours", "activations", "slimming", "hard_concrete", "lpnl", "random", "all"),
        default=None,
        help="Localization method to evaluate after each per-sample INJ training run. lpnl is a hard_concrete alias.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    if args.localization_method is not None:
        TRAINING_CONFIG["localization_method"] = (
            "hard_concrete" if args.localization_method == "lpnl" else args.localization_method
        )
    elif TRAINING_CONFIG.get("localization_method") == "lpnl":
        TRAINING_CONFIG["localization_method"] = "hard_concrete"

    resolved_output_dir = TRAINING_CONFIG.get("output_dir")
    if resolved_output_dir is None:
        resolved_output_dir = build_output_dir(
            MODEL_CONFIG["model_name"],
            TRAINING_CONFIG.get("down_proj_train_ratio", 0.1),
            TRAINING_CONFIG.get("localization_method", "ours"),
        )
        TRAINING_CONFIG["output_dir"] = resolved_output_dir

    if torch.cuda.is_available():
        if DEVICE_CONFIG.get("gpu_id") is not None:
            device = f'cuda:{DEVICE_CONFIG["gpu_id"]}'
            print(f"Using device: {device} (GPU {DEVICE_CONFIG['gpu_id']})")
        else:
            device = "cuda"
            print(f"Using device: {device}")
    else:
        device = "cpu"
        print(f"Using device: {device}")

    print_config(MODEL_CONFIG, "Model Configuration")
    print_config(DATA_CONFIG, "Data Configuration")
    print_config(TRAINING_CONFIG, "Training Configuration")

    print_section("Step 1: Preparing Labeled Dataset")
    if not os.path.exists(MODEL_CONFIG["model_dir"]):
        raise FileNotFoundError(
            f"Model path does not exist: {MODEL_CONFIG['model_dir']}\n"
            "Please ensure the local model directory is available."
        )

    tokenizer = AutoTokenizer.from_pretrained(MODEL_CONFIG["model_dir"], local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    prepare_labeled_dataset(
        DATA_CONFIG["train_file"],
        DATA_CONFIG["train_labeled_file"],
        tokenizer,
        max_length=DATA_CONFIG["max_length"],
        stride=DATA_CONFIG.get("stride"),
        min_length=DATA_CONFIG.get("min_length", 15),
    )

    print_section("Step 2: Loading Model")
    model = Qwen25WithTokenClassifier(
        model_dir=MODEL_CONFIG["model_dir"],
        tokenizer=tokenizer,
    )
    model.causal_model.gradient_checkpointing_enable()
    model.causal_model.config.use_cache = False
    print("Model loaded successfully")

    print_section("Step 3: Starting Experiment")
    trainer = SelectiveDPTrainer(
        model=model,
        tokenizer=tokenizer,
        train_labeled_file=DATA_CONFIG["train_labeled_file"],
        output_dir=resolved_output_dir,
        attribution_method=TRAINING_CONFIG.get("attribution_method", "weight"),
        max_sample_epochs=TRAINING_CONFIG["max_sample_epochs"],
        batch_size=TRAINING_CONFIG["batch_size"],
        gradient_accumulation_steps=TRAINING_CONFIG["gradient_accumulation_steps"],
        learning_rate=TRAINING_CONFIG["learning_rate"],
        down_proj_train_ratio=TRAINING_CONFIG.get("down_proj_train_ratio", 0.1),
        weight_decay=TRAINING_CONFIG["weight_decay"],
        max_grad_norm=TRAINING_CONFIG["max_grad_norm"],
        eps=TRAINING_CONFIG["eps"],
        localization_method=TRAINING_CONFIG.get("localization_method", "ours"),
        random_repeats=TRAINING_CONFIG.get("random_repeats", 10),
        seed=TRAINING_CONFIG.get("seed", 42),
        slimming_steps=TRAINING_CONFIG.get("slimming_steps", 1000),
        slimming_lr=TRAINING_CONFIG.get("slimming_lr", 1e-2),
        slimming_lambda=TRAINING_CONFIG.get("slimming_lambda", 1000.0),
        hard_concrete_steps=TRAINING_CONFIG.get(
            "hard_concrete_steps",
            TRAINING_CONFIG.get("lpnl_steps", 200),
        ),
        hard_concrete_lr=TRAINING_CONFIG.get(
            "hard_concrete_lr",
            TRAINING_CONFIG.get("lpnl_lr", 1e-2),
        ),
        hard_concrete_lambda=TRAINING_CONFIG.get("hard_concrete_lambda", 1000.0),
        hard_concrete_mask_p=TRAINING_CONFIG.get("hard_concrete_mask_p", 0.5),
        hard_concrete_beta=TRAINING_CONFIG.get("hard_concrete_beta", 2.0 / 3.0),
        hard_concrete_threshold=TRAINING_CONFIG.get("hard_concrete_threshold", 1e-1),
        device=device,
    )

    experiment_results = trainer.train()
    print("\n" + "=" * 40)
    print("Experiment Complete")
    print("=" * 40)
    print(f"Attribution method: {experiment_results.get('attribution_method', 'unknown')}")
    print(f"Localization method: {experiment_results.get('localization_method', 'unknown')}")
    print(f"Recall results saved to: {os.path.join(resolved_output_dir, 'lrp_recall_results.json')}")
    print(f"Average recall: {experiment_results.get('average_recall', 0.0):.6f}")
    return experiment_results


if __name__ == "__main__":
    main()
