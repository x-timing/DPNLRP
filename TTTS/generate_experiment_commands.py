"""
Generate TTTS stability experiment commands.

This script only prints bash commands. Run the printed commands on the server.
"""
import argparse
import sys
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))

from TTTS.config import TTTS_EXPERIMENT_PRESETS


DEFAULT_SEEDS = (1, 2, 3, 4, 5)
DEFAULT_SCALE_FACTORS = (0.05, 0.1, 0.2, 0.3)
DEFAULT_NOISE_SCALES = (0.02, 0.05, 0.1, 0.2, 0.3)
DEFAULT_TOPK_RATIOS = (0.05, 0.1, 0.15, 0.2)

PILOT_METHODS = (
    "no_intervention",
    "random_all_zero",
    "low_score_all_zero",
    "down_zero_only",
    "gate_up_zero_only",
    "down_noise_only",
    "gate_up_noise_only",
    "all_zero",
    "down_zero_gateup_scale",
    "down_zero_gateup_noise",
)

MAIN_METHODS = (
    "no_intervention",
    "down_zero_only",
    "gate_up_zero_only",
    "down_noise_only",
    "gate_up_noise_only",
    "all_zero",
    "down_zero_gateup_scale",
    "down_zero_gateup_noise",
    "all_scale",
    "all_noise",
    "random_all_zero",
    "low_score_all_zero",
)

TTTS_NEW_METHODS = (
    "baseline_topk_zero",
    "filtered_topk_zero",
    "filtered_topk_scale",
    "shared_only_control",
)


def parse_csv_ints(value):
    if not value:
        return []
    return [int(item.strip()) for item in value.split(",") if item.strip()]


def parse_csv_floats(value):
    if not value:
        return []
    return [float(item.strip()) for item in value.split(",") if item.strip()]


def format_float(value):
    text = f"{value:g}"
    return text.replace("-", "m").replace(".", "p")


def short_data_fraction(data_fraction):
    return data_fraction.replace("data_", "")


def build_run_name(args, method, seed, extra_name=None, top_k_ratio=None):
    top_k_ratio = args.top_k_ratio if top_k_ratio is None else top_k_ratio
    parts = [
        args.run_prefix,
        "TTTS",
        short_data_fraction(args.data_fraction),
        f"k{format_float(top_k_ratio)}",
        f"s{seed}",
        method,
    ]
    if extra_name:
        parts.append(extra_name)
    return "-".join(parts)


def command_for(args, method, seed, extra_args=None, extra_name=None, top_k_ratio=None):
    if method not in TTTS_EXPERIMENT_PRESETS:
        raise ValueError(f"Unknown TTTS experiment preset: {method}")

    top_k_ratio = args.top_k_ratio if top_k_ratio is None else top_k_ratio
    run_name = build_run_name(
        args=args,
        method=method,
        seed=seed,
        extra_name=extra_name,
        top_k_ratio=top_k_ratio,
    )
    cmd = [
        args.python,
        "-m",
        "TTTS.main",
        "--experiment",
        method,
        "--data_fraction",
        args.data_fraction,
        "--seed",
        str(seed),
        "--val_subset_seed",
        str(args.val_subset_seed),
        "--top_k_ratio",
        str(top_k_ratio),
        "--num_epochs",
        str(args.num_epochs),
        "--run_name",
        run_name,
    ]
    if args.warmup_reference_epochs is not None:
        cmd.extend(["--warmup_reference_epochs", str(args.warmup_reference_epochs)])
    if args.fixed_epochs:
        cmd.append("--no_step2_use_early_stop")
    if method == "random_all_zero":
        cmd.extend(["--random_selection_seed", str(seed)])
    if extra_args:
        cmd.extend(extra_args)
    return " ".join(cmd)


def emit_method_grid(args, methods, seeds, top_k_ratio=None):
    for seed in seeds:
        for method in methods:
            print(command_for(args, method, seed, top_k_ratio=top_k_ratio))


def emit_scale_sweep(args, seeds):
    for seed in seeds:
        for method in ("down_zero_gateup_scale", "all_scale"):
            for factor in args.scale_factors:
                print(
                    command_for(
                        args,
                        method,
                        seed,
                        extra_args=["--scale_factor", str(factor)],
                        extra_name=f"scale{format_float(factor)}",
                    )
                )


def emit_noise_sweep(args, seeds):
    for seed in seeds:
        for method in (
            "down_noise_only",
            "gate_up_noise_only",
            "down_zero_gateup_noise",
            "all_noise",
        ):
            for noise_scale in args.noise_scales:
                print(
                    command_for(
                        args,
                        method,
                        seed,
                        extra_args=[
                            "--noise_mode",
                            args.noise_mode,
                            "--noise_scale",
                            str(noise_scale),
                        ],
                        extra_name=f"{args.noise_mode}_noise{format_float(noise_scale)}",
                    )
                )


def emit_topk_sweep(args, seeds):
    for seed in seeds:
        for top_k_ratio in args.topk_ratios:
            for method in ("down_zero_only", "all_zero", "down_zero_gateup_noise"):
                print(
                    command_for(
                        args,
                        method,
                        seed,
                        extra_name=f"topsweep{format_float(top_k_ratio)}",
                        top_k_ratio=top_k_ratio,
                    )
                )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--stage",
        choices=(
            "pilot",
            "main",
            "scale_sweep",
            "noise_sweep",
            "topk_sweep",
            "ttts_new",
            "all",
        ),
        default="pilot",
    )
    parser.add_argument("--data_fraction", default="data_one_twentieth")
    parser.add_argument("--seeds", default=",".join(str(seed) for seed in DEFAULT_SEEDS))
    parser.add_argument("--top_k_ratio", type=float, default=0.1)
    parser.add_argument("--num_epochs", type=int, default=5)
    parser.add_argument(
        "--warmup_reference_epochs",
        type=float,
        default=None,
        help="Compute warmup steps as if training this many epochs.",
    )
    parser.add_argument("--val_subset_seed", type=int, default=42)
    parser.add_argument("--run_prefix", default="qwen2.5-0.5B")
    parser.add_argument("--python", default="python")
    parser.add_argument(
        "--fixed_epochs",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Use --no_step2_use_early_stop by default for fair ablations.",
    )
    parser.add_argument(
        "--scale_factors",
        default=",".join(str(value) for value in DEFAULT_SCALE_FACTORS),
    )
    parser.add_argument(
        "--noise_scales",
        default=",".join(str(value) for value in DEFAULT_NOISE_SCALES),
    )
    parser.add_argument("--noise_mode", choices=("relative", "absolute"), default="relative")
    parser.add_argument(
        "--topk_ratios",
        default=",".join(str(value) for value in DEFAULT_TOPK_RATIOS),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    args.seeds = parse_csv_ints(args.seeds)
    args.scale_factors = parse_csv_floats(args.scale_factors)
    args.noise_scales = parse_csv_floats(args.noise_scales)
    args.topk_ratios = parse_csv_floats(args.topk_ratios)

    print("cd /data2/shared/xst/code/DPNLRP")

    if args.stage in {"pilot", "all"}:
        print("\n# Pilot: 3-5 seeds, screen unstable or weak methods")
        emit_method_grid(args, PILOT_METHODS, args.seeds)

    if args.stage in {"main", "all"}:
        print("\n# Main paired-seed table")
        emit_method_grid(args, MAIN_METHODS, args.seeds)

    if args.stage in {"scale_sweep", "all"}:
        print("\n# Scale strength sweep")
        emit_scale_sweep(args, args.seeds)

    if args.stage in {"noise_sweep", "all"}:
        print("\n# Noise strength sweep")
        emit_noise_sweep(args, args.seeds)

    if args.stage in {"topk_sweep", "all"}:
        print("\n# Top-k ratio sweep")
        emit_topk_sweep(args, args.seeds)

    if args.stage in {"ttts_new", "all"}:
        print("\n# TTTS-NEW nonprivacy-cache filtering")
        emit_method_grid(args, TTTS_NEW_METHODS, args.seeds)


if __name__ == "__main__":
    main()
