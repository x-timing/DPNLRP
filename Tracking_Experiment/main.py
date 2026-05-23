"""
Main entry point for the OurMethod training pipeline.
"""
import os

import torch
from transformers import AutoTokenizer

from Tracking_Experiment.config import (
    DATA_CONFIG,
    DEVICE_CONFIG,
    DP_CONFIG,
    MODEL_CONFIG,
    TRACKING_CONFIG,
    TRAINING_CONFIG,
)
from Tracking_Experiment.data import prepare_labeled_dataset
from Tracking_Experiment.models import Qwen25WithTokenClassifier
from Tracking_Experiment.training import SelectiveDPTrainer
from Tracking_Experiment.utils import print_config, print_section


def main():
    """Run dataset preparation, model loading, and training."""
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
    print_config(DP_CONFIG, "Differential Privacy Configuration")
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

    # LM train/val labeled data for Step 2.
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

    # # Dedicated classifier train/val labeled data for Step 1.
    # prepare_labeled_dataset(
    #     DATA_CONFIG["classifier_train_file"],
    #     DATA_CONFIG["classifier_train_labeled_file"],
    #     tokenizer,
    #     max_length=DATA_CONFIG["max_length"],
    #     stride=DATA_CONFIG.get("stride"),
    #     min_length=DATA_CONFIG.get("min_length", 15),
    # )
    # prepare_labeled_dataset(
    #     DATA_CONFIG["classifier_val_file"],
    #     DATA_CONFIG["classifier_val_labeled_file"],
    #     tokenizer,
    #     max_length=DATA_CONFIG["max_length"],
    #     stride=DATA_CONFIG.get("stride"),
    #     min_length=DATA_CONFIG.get("min_length", 15),
    # )

    print_section("Step 2: Loading Model")

    model = Qwen25WithTokenClassifier(
        model_dir=MODEL_CONFIG["model_dir"],
        num_labels=MODEL_CONFIG["num_labels"],
        dropout=MODEL_CONFIG["dropout"],
        tokenizer=tokenizer,
    )
    model.causal_model.gradient_checkpointing_enable()
    model.causal_model.config.use_cache = False
    print("Model loaded successfully")

    print_section("Step 4: Starting Training")
    run_output_dir = os.path.join(TRACKING_CONFIG["output_dir"], TRACKING_CONFIG["run_name"])

    trainer = SelectiveDPTrainer(
        model=model,
        tokenizer=tokenizer,
        # classifier_train_labeled_file=DATA_CONFIG["classifier_train_labeled_file"],
        # classifier_val_labeled_file=DATA_CONFIG["classifier_val_labeled_file"],
        classifier_train_labeled_file=DATA_CONFIG["train_labeled_file"],
        classifier_val_labeled_file=DATA_CONFIG["val_labeled_file"],
        train_labeled_file=DATA_CONFIG["train_labeled_file"],
        val_labeled_file=DATA_CONFIG["val_labeled_file"],
        output_dir=run_output_dir,
        num_warmup_epochs=TRAINING_CONFIG["num_warmup_epochs"],
        num_classifier_epochs=TRAINING_CONFIG["num_classifier_epochs"],
        batch_size=TRAINING_CONFIG["batch_size"],
        gradient_accumulation_steps=TRAINING_CONFIG["gradient_accumulation_steps"],
        learning_rate=TRAINING_CONFIG["learning_rate"],
        classifier_lr=TRAINING_CONFIG["classifier_lr"],
        weight_decay=TRAINING_CONFIG["weight_decay"],
        max_grad_norm=TRAINING_CONFIG["max_grad_norm"],
        eps=TRAINING_CONFIG["eps"],
        step2_warmup_ratio=TRAINING_CONFIG["step2_warmup_ratio"],
        step2_min_delta=TRAINING_CONFIG["step2_min_delta"],
        step2_round_patience=TRAINING_CONFIG["step2_round_patience"],
        step2_global_patience=TRAINING_CONFIG["step2_global_patience"],
        step2_evals_per_round=TRAINING_CONFIG["step2_evals_per_round"],
        step2_use_early_stop=TRAINING_CONFIG["step2_use_early_stop"],
        print_privacy_samples=TRAINING_CONFIG["print_privacy_samples"],
        max_privacy_prints_per_batch=TRAINING_CONFIG["max_privacy_prints_per_batch"],
        gradient_interference_mode=DP_CONFIG["gradient_interference_mode"],
        gradient_interference_topK=DP_CONFIG["gradient_interference_topK"],
        gradient_scale_factor=DP_CONFIG["gradient_scale_factor"],
        tracking_config=TRACKING_CONFIG,
        device=device,
    )

    trainer.train()

    print("\nTraining complete")
    print(f"Final model saved to: {os.path.join(run_output_dir, 'final_model')}")


if __name__ == "__main__":
    main()

