"""
Main entry point for the TTTS training pipeline.
"""
import argparse
from copy import deepcopy
import os
import random

from TTTS.config import (
    DATA_CONFIG,
    DATA_DIR,
    DEVICE_CONFIG,
    MODEL_CONFIG,
    OUTPUT_DIR,
    TTTS_CONFIG,
    TTTS_EXPERIMENT_PRESETS,
    TRAINING_CONFIG,
)
from TTTS.utils import print_config, print_section


INTERVENTION_MODES = ("none", "zero", "scale", "noise")
DATA_FRACTION_CHOICES = (
    "data_test",
    "data_one_percent",
    "data_one_fiftieth",
    "data_one_twentieth",
    "data_one_five",
    "data_whole",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--experiment",
        choices=sorted(TTTS_EXPERIMENT_PRESETS),
        default=None,
        help="Apply a named TTTS intervention preset.",
    )
    parser.add_argument(
        "--run_name",
        default=None,
        help="Run name under Trainedmodels/. Defaults to the experiment name when set.",
    )
    parser.add_argument(
        "--output_dir",
        default=None,
        help="Full output directory. Overrides --run_name.",
    )
    parser.add_argument(
        "--data_fraction",
        choices=DATA_FRACTION_CHOICES,
        default=None,
        help="Choose a prepared Enron split without editing TTTS/config.py.",
    )

    for target in ("gate_proj", "up_proj", "down_proj"):
        parser.add_argument(
            f"--{target}_intervention",
            choices=INTERVENTION_MODES,
            default=None,
            help=f"Override {target} intervention mode.",
        )
        parser.add_argument(
            f"--{target}_scale_factor",
            type=float,
            default=None,
            help=f"Override {target} scale factor.",
        )
        parser.add_argument(
            f"--{target}_noise_scale",
            type=float,
            default=None,
            help=f"Override {target} noise scale.",
        )

    parser.add_argument(
        "--scale_factor",
        type=float,
        default=None,
        help="Set all per-matrix scale factors unless a per-matrix value is also given.",
    )
    parser.add_argument(
        "--noise_scale",
        type=float,
        default=None,
        help="Set all per-matrix noise scales unless a per-matrix value is also given.",
    )
    parser.add_argument(
        "--noise_mode",
        choices=("relative", "absolute"),
        default=None,
        help="Relative noise scales with selected gradient std; absolute noise uses raw std.",
    )
    parser.add_argument(
        "--top_k_ratio",
        type=float,
        default=None,
        help="Override gradient_interference_topK.",
    )
    parser.add_argument(
        "--neuron_selection_strategy",
        choices=("topk", "low_score", "random"),
        default=None,
        help="Override neuron selection strategy.",
    )
    parser.add_argument(
        "--random_selection_seed",
        type=int,
        default=None,
        help="Seed for the random same-budget localization control.",
    )
    parser.add_argument(
        "--selected_column_update_policy",
        choices=("gradient_only", "clear_optimizer_state", "restore"),
        default=None,
        help="Override selected-slice optimizer update policy.",
    )
    filter_group = parser.add_mutually_exclusive_group()
    filter_group.add_argument(
        "--nonprivacy_filter_enabled",
        dest="nonprivacy_filter_enabled",
        action="store_true",
        default=None,
        help="Enable TTTS-NEW periodic nonprivacy-cache filtering.",
    )
    filter_group.add_argument(
        "--no_nonprivacy_filter_enabled",
        dest="nonprivacy_filter_enabled",
        action="store_false",
        help="Disable TTTS-NEW nonprivacy-cache filtering.",
    )
    parser.add_argument(
        "--nonprivacy_update_interval",
        type=int,
        default=None,
        help="Update the cached nonprivacy top-N neurons every N optimizer steps.",
    )
    parser.add_argument(
        "--nonprivacy_topk_ratio",
        type=float,
        default=None,
        help="Top-N ratio for cached nonprivacy neurons. Defaults to privacy topK ratio.",
    )
    parser.add_argument(
        "--privacy_candidate_multiplier",
        type=float,
        default=None,
        help="Multiplier for the privacy candidate pool before nonprivacy filtering.",
    )
    parser.add_argument(
        "--nonprivacy_cache_momentum",
        type=float,
        default=None,
        help="EMA momentum for nonprivacy score cache. 0 disables EMA.",
    )
    parser.add_argument(
        "--nonprivacy_filter_fill_policy",
        choices=("fill_from_privacy_candidates", "shared_only"),
        default=None,
        help="How to fill after removing cached nonprivacy neurons.",
    )
    per_layer_group = parser.add_mutually_exclusive_group()
    per_layer_group.add_argument(
        "--nonprivacy_filter_per_layer",
        dest="nonprivacy_filter_per_layer",
        action="store_true",
        default=None,
        help="Keep nonprivacy filtering layer-local.",
    )
    per_layer_group.add_argument(
        "--no_nonprivacy_filter_per_layer",
        dest="nonprivacy_filter_per_layer",
        action="store_false",
        help="Disable layer-local filtering. This is rejected by the trainer.",
    )
    parser.add_argument(
        "--included_layers",
        default=None,
        help="Comma-separated layer indices or ranges to filter, e.g. 0,1,8-15.",
    )
    parser.add_argument(
        "--excluded_layers",
        default=None,
        help="Comma-separated layer indices or ranges to skip during filtering.",
    )
    parser.add_argument("--num_epochs", type=int, default=None)
    parser.add_argument(
        "--warmup_reference_epochs",
        type=float,
        default=None,
        help=(
            "Epoch count used only to compute warmup steps. "
            "Use 5 with --num_epochs 1 to keep the original 5-epoch warmup."
        ),
    )
    parser.add_argument("--batch_size", type=int, default=None)
    parser.add_argument("--learning_rate", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--val_fraction", type=float, default=None)
    parser.add_argument("--val_subset_seed", type=int, default=None)
    parser.add_argument("--step2_warmup_ratio", type=float, default=None)
    parser.add_argument("--step2_round_patience", type=int, default=None)
    parser.add_argument("--step2_global_patience", type=int, default=None)
    parser.add_argument("--step2_evals_per_round", type=int, default=None)
    early_stop_group = parser.add_mutually_exclusive_group()
    early_stop_group.add_argument(
        "--step2_use_early_stop",
        dest="step2_use_early_stop",
        action="store_true",
        default=None,
        help="Enable Step 2 early stopping.",
    )
    early_stop_group.add_argument(
        "--no_step2_use_early_stop",
        dest="step2_use_early_stop",
        action="store_false",
        help="Disable Step 2 early stopping for fixed-epoch ablations.",
    )
    return parser.parse_args()


def _apply_data_overrides(data_config, args):
    if args.data_fraction is None:
        return

    split_dir = os.path.join(
        DATA_DIR,
        "Enron_Dataset",
        args.data_fraction,
        "dataset",
    )
    data_config["data_fraction"] = args.data_fraction
    data_config["train_file"] = os.path.join(split_dir, "train.jsonl")
    data_config["val_file"] = os.path.join(split_dir, "valid.jsonl")
    data_config["train_labeled_file"] = os.path.join(split_dir, "train_labeled.jsonl")
    data_config["val_labeled_file"] = os.path.join(split_dir, "valid_labeled.jsonl")


def _apply_ttts_overrides(ttts_config, args):
    if args.experiment:
        ttts_config.update(TTTS_EXPERIMENT_PRESETS[args.experiment])

    for key in (
        "noise_mode",
        "neuron_selection_strategy",
        "random_selection_seed",
        "selected_column_update_policy",
        "nonprivacy_filter_enabled",
        "nonprivacy_update_interval",
        "nonprivacy_topk_ratio",
        "privacy_candidate_multiplier",
        "nonprivacy_cache_momentum",
        "nonprivacy_filter_fill_policy",
        "nonprivacy_filter_per_layer",
        "included_layers",
        "excluded_layers",
    ):
        value = getattr(args, key)
        if value is not None:
            ttts_config[key] = value

    if args.top_k_ratio is not None:
        ttts_config["gradient_interference_topK"] = args.top_k_ratio

    if args.scale_factor is not None:
        for target in ("gate_proj", "up_proj", "down_proj"):
            ttts_config[f"{target}_scale_factor"] = args.scale_factor

    if args.noise_scale is not None:
        for target in ("gate_proj", "up_proj", "down_proj"):
            ttts_config[f"{target}_noise_scale"] = args.noise_scale

    for target in ("gate_proj", "up_proj", "down_proj"):
        for suffix in ("intervention", "scale_factor", "noise_scale"):
            key = f"{target}_{suffix}"
            value = getattr(args, key)
            if value is not None:
                ttts_config[key] = value


def _apply_training_overrides(training_config, model_config, args):
    for key in (
        "num_epochs",
        "warmup_reference_epochs",
        "batch_size",
        "learning_rate",
        "seed",
        "val_fraction",
        "val_subset_seed",
        "step2_warmup_ratio",
        "step2_round_patience",
        "step2_global_patience",
        "step2_evals_per_round",
        "step2_use_early_stop",
    ):
        value = getattr(args, key)
        if value is not None:
            training_config[key] = value

    if args.output_dir:
        training_config["output_dir"] = args.output_dir
    elif args.run_name:
        training_config["output_dir"] = os.path.join(OUTPUT_DIR, args.run_name)
    elif args.experiment:
        training_config["output_dir"] = os.path.join(
            OUTPUT_DIR,
            f"{model_config['model_name']}-TTTS-{args.experiment}",
        )


def _set_global_seed(seed, torch_module):
    if seed is None:
        return

    seed = int(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    torch_module.manual_seed(seed)
    if torch_module.cuda.is_available():
        torch_module.cuda.manual_seed_all(seed)


def main():
    """Run dataset preparation, model loading, and training."""
    args = parse_args()
    model_config = deepcopy(MODEL_CONFIG)
    data_config = deepcopy(DATA_CONFIG)
    training_config = deepcopy(TRAINING_CONFIG)
    ttts_config = deepcopy(TTTS_CONFIG)
    _apply_data_overrides(data_config, args)
    _apply_ttts_overrides(ttts_config, args)
    _apply_training_overrides(training_config, model_config, args)

    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    import torch
    from transformers import AutoTokenizer

    from TTTS.data import prepare_labeled_dataset
    from TTTS.models import Qwen25TTTSModel
    from TTTS.training import TTTSTrainer

    _set_global_seed(training_config.get("seed"), torch)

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

    if args.experiment:
        print(f"TTTS experiment preset: {args.experiment}")
    print_config(model_config, "Model Configuration")
    print_config(data_config, "Data Configuration")
    print_config(training_config, "Training Configuration")
    print_config(ttts_config, "TTTS Configuration")

    print_section("Step 1: Preparing Labeled Dataset")

    if not os.path.exists(model_config["model_dir"]):
        raise FileNotFoundError(
            f"Model path does not exist: {model_config['model_dir']}\n"
            "Please make sure the model has been downloaded locally."
        )

    tokenizer = AutoTokenizer.from_pretrained(model_config["model_dir"], local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    # TTTS uses dataset token_labels directly as the privacy mask.
    prepare_labeled_dataset(
        data_config["train_file"],
        data_config["train_labeled_file"],
        tokenizer,
        max_length=data_config["max_length"],
        stride=data_config.get("stride"),
        min_length=data_config.get("min_length", 15),
    )
    prepare_labeled_dataset(
        data_config["val_file"],
        data_config["val_labeled_file"],
        tokenizer,
        max_length=data_config["max_length"],
        stride=data_config.get("stride"),
        min_length=data_config.get("min_length", 15),
    )

    print_section("Step 2: Loading Model")

    model = Qwen25TTTSModel(
        model_dir=model_config["model_dir"],
        tokenizer=tokenizer,
    )
    model.causal_model.gradient_checkpointing_enable()
    model.causal_model.config.use_cache = False
    print("Model loaded successfully")

    print_section("Step 3: Starting Training")

    trainer = TTTSTrainer(
        model=model,
        tokenizer=tokenizer,
        train_labeled_file=data_config["train_labeled_file"],
        val_labeled_file=data_config["val_labeled_file"],
        output_dir=training_config["output_dir"],
        num_epochs=training_config["num_epochs"],
        warmup_reference_epochs=training_config["warmup_reference_epochs"],
        batch_size=training_config["batch_size"],
        learning_rate=training_config["learning_rate"],
        weight_decay=training_config["weight_decay"],
        max_grad_norm=training_config["max_grad_norm"],
        eps=training_config["eps"],
        step2_warmup_ratio=training_config["step2_warmup_ratio"],
        step2_min_delta=training_config["step2_min_delta"],
        step2_round_patience=training_config["step2_round_patience"],
        step2_global_patience=training_config["step2_global_patience"],
        step2_evals_per_round=training_config["step2_evals_per_round"],
        step2_use_early_stop=training_config["step2_use_early_stop"],
        val_fraction=training_config["val_fraction"],
        val_subset_seed=training_config["val_subset_seed"],
        print_privacy_samples=training_config["print_privacy_samples"],
        max_privacy_prints_per_batch=training_config["max_privacy_prints_per_batch"],
        gate_proj_intervention=ttts_config["gate_proj_intervention"],
        up_proj_intervention=ttts_config["up_proj_intervention"],
        down_proj_intervention=ttts_config["down_proj_intervention"],
        gate_proj_scale_factor=ttts_config["gate_proj_scale_factor"],
        up_proj_scale_factor=ttts_config["up_proj_scale_factor"],
        down_proj_scale_factor=ttts_config["down_proj_scale_factor"],
        gate_proj_noise_scale=ttts_config["gate_proj_noise_scale"],
        up_proj_noise_scale=ttts_config["up_proj_noise_scale"],
        down_proj_noise_scale=ttts_config["down_proj_noise_scale"],
        noise_mode=ttts_config["noise_mode"],
        gradient_interference_topK=ttts_config["gradient_interference_topK"],
        neuron_selection_strategy=ttts_config["neuron_selection_strategy"],
        random_selection_seed=ttts_config["random_selection_seed"],
        selected_column_update_policy=ttts_config["selected_column_update_policy"],
        nonprivacy_filter_enabled=ttts_config["nonprivacy_filter_enabled"],
        nonprivacy_update_interval=ttts_config["nonprivacy_update_interval"],
        nonprivacy_topk_ratio=ttts_config["nonprivacy_topk_ratio"],
        privacy_candidate_multiplier=ttts_config["privacy_candidate_multiplier"],
        nonprivacy_cache_momentum=ttts_config["nonprivacy_cache_momentum"],
        nonprivacy_filter_fill_policy=ttts_config["nonprivacy_filter_fill_policy"],
        nonprivacy_filter_per_layer=ttts_config["nonprivacy_filter_per_layer"],
        included_layers=ttts_config["included_layers"],
        excluded_layers=ttts_config["excluded_layers"],
        device=device,
    )

    trainer.train()

    print("\nTraining complete")
    print(f"Final model saved to: {os.path.join(training_config['output_dir'], 'final_model')}")


if __name__ == "__main__":
    main()

