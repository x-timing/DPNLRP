"""Main entry point for the privacy/nonprivacy overlap experiment."""

import os

import torch
from transformers import AutoTokenizer

from PrivacyOverlap_Experiment.config import (
    DATA_CONFIG,
    DEVICE_CONFIG,
    MODEL_CONFIG,
    TRACKING_CONFIG,
    TRAINING_CONFIG,
)
from PrivacyOverlap_Experiment.data import prepare_labeled_dataset
from PrivacyOverlap_Experiment.models import Qwen25TraceModel
from PrivacyOverlap_Experiment.training import PrivacyOverlapTrainer
from PrivacyOverlap_Experiment.utils import print_config, print_section


def main():
    """Run dataset preparation, model loading, training, and overlap tracing."""
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    if torch.cuda.is_available():
        if DEVICE_CONFIG.get("gpu_id") is not None:
            device = f"cuda:{DEVICE_CONFIG['gpu_id']}"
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
    print_config(TRACKING_CONFIG, "Tracking Configuration")

    print_section("Step 1: Preparing Labeled Dataset")

    if not os.path.exists(MODEL_CONFIG["model_dir"]):
        raise FileNotFoundError(
            f"Model path does not exist: {MODEL_CONFIG['model_dir']}\n"
            "Please make sure the model has been downloaded locally."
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
    prepare_labeled_dataset(
        DATA_CONFIG["val_file"],
        DATA_CONFIG["val_labeled_file"],
        tokenizer,
        max_length=DATA_CONFIG["max_length"],
        stride=DATA_CONFIG.get("stride"),
        min_length=DATA_CONFIG.get("min_length", 15),
    )

    print_section("Step 2: Loading Model")
    model = Qwen25TraceModel(
        model_dir=MODEL_CONFIG["model_dir"],
        tokenizer=tokenizer,
    )
    model.causal_model.gradient_checkpointing_enable()
    model.causal_model.config.use_cache = False
    print("Model loaded successfully")

    print_section("Step 3: Starting Training")

    trainer = PrivacyOverlapTrainer(
        model=model,
        tokenizer=tokenizer,
        train_labeled_file=DATA_CONFIG["train_labeled_file"],
        val_labeled_file=DATA_CONFIG["val_labeled_file"],
        output_dir=TRAINING_CONFIG["output_dir"],
        num_epochs=TRAINING_CONFIG["num_epochs"],
        batch_size=TRAINING_CONFIG["batch_size"],
        learning_rate=TRAINING_CONFIG["learning_rate"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
        max_grad_norm=TRAINING_CONFIG["max_grad_norm"],
        eps=TRAINING_CONFIG["eps"],
        step2_warmup_ratio=TRAINING_CONFIG["step2_warmup_ratio"],
        step2_min_delta=TRAINING_CONFIG["step2_min_delta"],
        step2_round_patience=TRAINING_CONFIG["step2_round_patience"],
        step2_global_patience=TRAINING_CONFIG["step2_global_patience"],
        step2_evals_per_round=TRAINING_CONFIG["step2_evals_per_round"],
        step2_use_early_stop=TRAINING_CONFIG["step2_use_early_stop"],
        val_fraction=TRAINING_CONFIG["val_fraction"],
        val_subset_seed=TRAINING_CONFIG["val_subset_seed"],
        print_privacy_samples=TRAINING_CONFIG["print_privacy_samples"],
        max_privacy_prints_per_batch=TRAINING_CONFIG["max_privacy_prints_per_batch"],
        top_k_ratio=TRAINING_CONFIG["top_k_ratio"],
        score_reduce=TRAINING_CONFIG["score_reduce"],
        match_nonprivacy_token_count=TRAINING_CONFIG["match_nonprivacy_token_count"],
        nonprivacy_sample_seed=TRAINING_CONFIG["nonprivacy_sample_seed"],
        tracking_config=TRACKING_CONFIG,
        device=device,
    )

    trainer.train()

    print("\nTraining complete")
    print(f"Final model saved to: {os.path.join(TRAINING_CONFIG['output_dir'], 'final_model')}")


if __name__ == "__main__":
    main()
