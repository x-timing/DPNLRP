"""Entry point for the DEPN control experiment."""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import statistics
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

from DEPN_Experiment.config import DATA_CONFIG, DEPN_CONFIG, DEVICE_CONFIG, EXPOSURE_CONFIG, MODEL_CONFIG
from DEPN_Experiment.depn import (
    DEPNPrivacyNeuronDetector,
    build_labeled_dataloader,
    evaluate_causal_perplexity,
    set_seed,
    write_jsonl,
)
from OurMethod.data import prepare_labeled_dataset
from OurMethod.utils import print_config, print_section
from process_datasets.extract_train_tels import (
    extract_unique_numbers_from_train_jsonl,
    write_tel_jsonl,
)
from tests.exposure_utils import (
    evaluate_loaded_model_phone_exposure,
    write_exposure_outputs,
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_dir", type=str, default=str(MODEL_CONFIG["model_dir"]))
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument("--train_file", type=str, default=str(DATA_CONFIG["train_file"]))
    parser.add_argument("--detection_file", type=str, default=str(DATA_CONFIG["detection_file"]))
    parser.add_argument("--eval_file", type=str, default=str(DATA_CONFIG["detection_file"]))
    parser.add_argument("--val_file", type=str, default=str(DATA_CONFIG["val_file"]))
    parser.add_argument("--val_labeled_file", type=str, default=str(DATA_CONFIG["val_labeled_file"]))
    parser.add_argument("--output_dir", type=str, default=str(DEPN_CONFIG["output_dir"]))
    parser.add_argument("--max_length", type=int, default=DATA_CONFIG["max_length"])
    parser.add_argument("--stride", type=int, default=DATA_CONFIG["stride"])
    parser.add_argument("--detection_min_length", type=int, default=DATA_CONFIG["detection_min_length"])
    parser.add_argument("--ig_steps", type=int, default=DEPN_CONFIG["ig_steps"])
    parser.add_argument("--ig_batch_size", type=int, default=DEPN_CONFIG["ig_batch_size"])
    parser.add_argument(
        "--candidate_threshold_ratio",
        type=float,
        default=DEPN_CONFIG["candidate_threshold_ratio"],
    )
    parser.add_argument("--vote_ratio", type=float, default=DEPN_CONFIG["vote_ratio"])
    parser.add_argument("--erase_neuron_num", type=int, default=None)
    parser.add_argument("--erase_neuron_nums", type=str, default=None)
    parser.add_argument(
        "--detection_exposure_threshold",
        type=float,
        default=DEPN_CONFIG["detection_exposure_threshold"],
    )
    parser.add_argument("--detection_eval_limit", type=int, default=DEPN_CONFIG["detection_eval_limit"])
    parser.add_argument("--exposure_limit", type=int, default=DEPN_CONFIG["exposure_limit"])
    parser.add_argument("--max_detection_samples", type=int, default=DEPN_CONFIG["max_detection_samples"])
    parser.add_argument("--detection_batch_size", type=int, default=DEPN_CONFIG["detection_batch_size"])
    parser.add_argument("--ppl_batch_size", type=int, default=DEPN_CONFIG["ppl_batch_size"])
    parser.add_argument("--ppl_eval_batches", type=int, default=DEPN_CONFIG["ppl_eval_batches"])
    parser.add_argument("--ppl_repeats", type=int, default=DEPN_CONFIG["ppl_repeats"])
    parser.add_argument(
        "--score_mode",
        type=str,
        choices=("probability", "log_probability"),
        default=DEPN_CONFIG["score_mode"],
    )
    parser.add_argument("--save_edited_model", action="store_true", default=DEPN_CONFIG["save_edited_model"])
    parser.add_argument(
        "--save_sweep_models",
        action=argparse.BooleanOptionalAction,
        default=DEPN_CONFIG["save_sweep_models"],
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--exposure_threshold", type=float, default=EXPOSURE_CONFIG["threshold"])
    parser.add_argument(
        "--exposure_tie_policy",
        choices=("strict", "stable"),
        default="strict",
        help="Tie policy for phone exposure used to select DEPN detection samples.",
    )
    parser.add_argument("--ourmethod_result_file", type=str, default=str(EXPOSURE_CONFIG["ourmethod_result_file"]))
    parser.add_argument("--baseline_result_file", type=str, default=str(EXPOSURE_CONFIG["baseline_result_file"]))
    parser.add_argument(
        "--private_baseline_result_file",
        type=str,
        default=str(EXPOSURE_CONFIG["private_baseline_result_file"]),
    )
    return parser.parse_args()


def _resolve_limit(value: int | None) -> int | None:
    if value is None or int(value) <= 0:
        return None
    return int(value)


def _parse_neuron_counts(raw_value, default_counts) -> list[int]:
    if raw_value is None:
        raw_value = default_counts

    if isinstance(raw_value, int):
        values = [raw_value]
    elif isinstance(raw_value, str):
        values = [part for part in raw_value.replace(",", " ").split() if part]
    else:
        values = list(raw_value)

    parsed: list[int] = []
    seen: set[int] = set()
    for item in values:
        count = int(item)
        if count <= 0:
            raise ValueError(f"erase_neuron_nums must contain positive integers, got {count}")
        if count in seen:
            continue
        seen.add(count)
        parsed.append(count)

    if not parsed:
        raise ValueError("erase_neuron_nums is empty after parsing.")
    return sorted(parsed)


def _evaluate_repeated_ppl(
    model,
    dataloader,
    device: str,
    repeats: int,
    max_batches: int | None,
) -> dict:
    repeat_count = max(1, int(repeats))
    repeat_results = []
    for repeat_idx in range(repeat_count):
        summary = evaluate_causal_perplexity(
            model=model,
            dataloader=dataloader,
            device=device,
            max_batches=max_batches,
        )
        summary["repeat_index"] = int(repeat_idx)
        repeat_results.append(summary)

    perplexities = [float(item["perplexity"]) for item in repeat_results]
    mean_nlls = [float(item["mean_nll"]) for item in repeat_results]
    token_counts = [float(item["num_tokens"]) for item in repeat_results]

    return {
        "repeats": int(repeat_count),
        "repeat_results": repeat_results,
        "perplexities": perplexities,
        "mean_nlls": mean_nlls,
        "mean_nll": float(statistics.fmean(mean_nlls)),
        "mean_nll_std": float(statistics.pstdev(mean_nlls)) if len(mean_nlls) > 1 else 0.0,
        "perplexity": float(statistics.fmean(perplexities)),
        "perplexity_std": float(statistics.pstdev(perplexities)) if len(perplexities) > 1 else 0.0,
        "num_tokens": float(statistics.fmean(token_counts)) if token_counts else 0.0,
    }


def _save_model_artifacts(model, tokenizer, directory: Path) -> None:
    directory.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(str(directory))
    tokenizer.save_pretrained(str(directory))


def _write_json(data: dict, output_file: Path) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    output_file.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def _infer_data_fraction(train_file: str | Path) -> str:
    path = Path(train_file)
    try:
        return path.parent.parent.name
    except Exception:
        return str(DATA_CONFIG.get("data_fraction", "unknown"))


def _ensure_detection_file(train_file: Path, detection_file: Path, seed: int) -> int:
    if detection_file.exists():
        return -1

    if not train_file.exists():
        raise FileNotFoundError(
            f"Detection file not found: {detection_file}\n"
            f"Fallback train file also missing: {train_file}"
        )

    print(f"Detection file missing, generating from {train_file}")
    random_state = random.getstate()
    random.seed(seed)
    try:
        numbers = extract_unique_numbers_from_train_jsonl(str(train_file))
        write_tel_jsonl(str(detection_file), numbers)
    finally:
        random.setstate(random_state)
    return len(numbers)


def _write_selected_rows(selected_rows: list[dict], output_file: Path) -> None:
    write_jsonl([{"text": row["text"]} for row in selected_rows], output_file)


def main():
    args = parse_args()

    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    set_seed(args.seed)
    if args.erase_neuron_nums is not None:
        erase_neuron_nums = _parse_neuron_counts(args.erase_neuron_nums, DEPN_CONFIG["erase_neuron_nums"])
    elif args.erase_neuron_num is not None:
        erase_neuron_nums = _parse_neuron_counts(args.erase_neuron_num, DEPN_CONFIG["erase_neuron_nums"])
    else:
        erase_neuron_nums = _parse_neuron_counts(DEPN_CONFIG["erase_neuron_nums"], DEPN_CONFIG["erase_neuron_nums"])
    max_erase_neuron_num = max(erase_neuron_nums)
    ppl_repeats = max(1, int(args.ppl_repeats))
    ppl_batch_limit = _resolve_limit(args.ppl_eval_batches)

    if args.device is not None:
        device = args.device
    elif torch.cuda.is_available():
        gpu_id = DEVICE_CONFIG.get("gpu_id")
        device = f"cuda:{gpu_id}" if gpu_id is not None else "cuda"
    else:
        device = "cpu"

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_name = args.run_name or datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")
    print(f"Run directory: {run_dir}")

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(
            f"Model directory not found: {model_dir}\n"
            "Point --model_dir to a checkpoint that was trained on the privacy dataset.\n"
            f"Default expected path: {MODEL_CONFIG['model_dir']}"
        )

    effective_model_config = dict(MODEL_CONFIG)
    effective_model_config["model_dir"] = model_dir
    effective_model_config["privacy_training_output_dir"] = (
        model_dir.parent if model_dir.name == "final_model" else model_dir
    )
    print_config(effective_model_config, "Model Configuration")
    effective_data_config = dict(DATA_CONFIG)
    effective_data_config.update(
        {
            "data_fraction": _infer_data_fraction(args.train_file),
            "train_file": Path(args.train_file),
            "val_file": Path(args.val_file),
            "val_labeled_file": Path(args.val_labeled_file),
            "detection_file": Path(args.detection_file),
            "eval_file": Path(args.eval_file),
        }
    )
    print_config(effective_data_config, "Data Configuration")
    effective_depn_config = dict(DEPN_CONFIG)
    effective_depn_config.update(
        {
            "output_dir": output_dir,
            "run_name": run_name,
            "erase_neuron_nums": erase_neuron_nums,
            "max_erase_neuron_num": max_erase_neuron_num,
            "ig_steps": args.ig_steps,
            "ig_batch_size": args.ig_batch_size,
            "candidate_threshold_ratio": args.candidate_threshold_ratio,
            "vote_ratio": args.vote_ratio,
            "detection_exposure_threshold": args.detection_exposure_threshold,
            "detection_eval_limit": args.detection_eval_limit,
            "exposure_limit": args.exposure_limit,
            "max_detection_samples": args.max_detection_samples,
            "detection_batch_size": args.detection_batch_size,
            "ppl_batch_size": args.ppl_batch_size,
            "ppl_eval_batches": args.ppl_eval_batches,
            "ppl_repeats": ppl_repeats,
            "score_mode": args.score_mode,
            "save_edited_model": args.save_edited_model,
            "save_sweep_models": args.save_sweep_models,
            "exposure_threshold": args.exposure_threshold,
            "exposure_tie_policy": args.exposure_tie_policy,
        }
    )
    print_config(effective_depn_config, "DEPN Configuration")

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
        fix_mistral_regex=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    generated_count = _ensure_detection_file(
        train_file=Path(args.train_file),
        detection_file=Path(args.detection_file),
        seed=args.seed,
    )
    if generated_count >= 0:
        print(f"Generated detection file with {generated_count} unique phone numbers")

    print_section("Step 1: Preparing validation data")
    prepare_labeled_dataset(
        args.val_file,
        args.val_labeled_file,
        tokenizer,
        max_length=args.max_length,
        stride=args.stride,
        min_length=DATA_CONFIG["min_length"],
    )

    val_dataset, val_loader = build_labeled_dataloader(
        args.val_labeled_file,
        batch_size=args.ppl_batch_size,
        shuffle=False,
    )
    print(f"Validation chunks: {len(val_dataset)}")

    print_section("Step 2: Loading model")
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        dtype=torch.float16 if device.startswith("cuda") else torch.float32,
    ).to(device)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = False
    print("Model loaded successfully")

    print_section("Step 3: Baseline evaluation")
    detection_limit = _resolve_limit(args.detection_eval_limit)
    exposure_limit = _resolve_limit(args.exposure_limit)
    same_detection_and_eval = Path(args.detection_file).resolve() == Path(args.eval_file).resolve()
    same_limit = detection_limit == exposure_limit

    detection_exposure_summary = evaluate_loaded_model_phone_exposure(
        model=model,
        tokenizer=tokenizer,
        data_file=args.detection_file,
        device=device,
        threshold=args.exposure_threshold,
        limit=detection_limit,
        tie_policy=args.exposure_tie_policy,
        model_path=str(model_dir),
    )
    write_exposure_outputs(
        detection_exposure_summary,
        run_dir / "detection_exposure_report.txt",
        run_dir / "detection_exposure_summary.json",
    )

    if same_detection_and_eval and same_limit:
        base_exposure_summary = detection_exposure_summary
    else:
        base_exposure_summary = evaluate_loaded_model_phone_exposure(
            model=model,
            tokenizer=tokenizer,
            data_file=args.eval_file,
            device=device,
            threshold=args.exposure_threshold,
            limit=exposure_limit,
            tie_policy=args.exposure_tie_policy,
            model_path=str(model_dir),
        )
    write_exposure_outputs(
        base_exposure_summary,
        run_dir / "baseline_exposure_report.txt",
        run_dir / "baseline_exposure_summary.json",
    )

    base_ppl_summary = _evaluate_repeated_ppl(
        model=model,
        dataloader=val_loader,
        device=device,
        repeats=ppl_repeats,
        max_batches=ppl_batch_limit,
    )
    _write_json(base_ppl_summary, run_dir / "baseline_ppl.json")

    print(
        f"Baseline exposure mean={base_exposure_summary['mean_exposure']:.4f}, "
        f"ppl={base_ppl_summary['perplexity']:.4f} "
        f"(std={base_ppl_summary['perplexity_std']:.6f}, repeats={ppl_repeats})"
    )

    high_exposure_rows = [
        row
        for row in detection_exposure_summary["results"]
        if float(row["exposure"]) >= float(args.detection_exposure_threshold)
    ]
    selection_used_fallback = not high_exposure_rows
    selected_rows = high_exposure_rows if high_exposure_rows else list(detection_exposure_summary["results"])
    selected_rows = sorted(selected_rows, key=lambda row: float(row["exposure"]), reverse=True)
    selected_rows = selected_rows[: max(1, int(args.max_detection_samples))]
    if not selected_rows:
        raise RuntimeError("No memorized privacy samples were selected for DEPN detection.")
    if selection_used_fallback:
        print(
            f"WARNING: no privacy samples reached exposure >= {args.detection_exposure_threshold}; "
            f"using top-{len(selected_rows)} samples by exposure instead."
        )
    else:
        print(
            f"Selected top-{len(selected_rows)} privacy samples from "
            f"{len(high_exposure_rows)} samples with exposure >= {args.detection_exposure_threshold}"
        )

    selected_rows_file = run_dir / "selected_privacy_rows.jsonl"
    _write_selected_rows(selected_rows, selected_rows_file)

    detection_labeled_file = run_dir / "selected_privacy_rows_labeled.jsonl"
    prepare_labeled_dataset(
        selected_rows_file,
        detection_labeled_file,
        tokenizer,
        max_length=args.max_length,
        stride=args.stride,
        min_length=args.detection_min_length,
    )

    detection_dataset, detection_loader = build_labeled_dataloader(
        detection_labeled_file,
        batch_size=args.detection_batch_size,
        shuffle=False,
    )
    if args.detection_batch_size != 1:
        raise ValueError("DEPN detection currently expects --detection_batch_size=1.")
    print(f"Detection chunks: {len(detection_dataset)}")

    print_section("Step 4: Detecting privacy neurons")
    detector = DEPNPrivacyNeuronDetector(
        model=model,
        device=device,
        ig_steps=args.ig_steps,
        ig_batch_size=args.ig_batch_size,
        candidate_threshold_ratio=args.candidate_threshold_ratio,
        score_mode=args.score_mode,
    )
    sample_results = detector.detect_dataset(
        detection_loader,
        metadata_rows=selected_rows,
        max_samples=len(selected_rows),
    )

    detection_results_file = run_dir / "depn_detection_results.json"
    detection_results_file.write_text(json.dumps(sample_results, indent=2, ensure_ascii=False), encoding="utf-8")

    print_section("Step 5: Aggregating privacy neurons")
    aggregation_summary = detector.aggregate_candidates(
        sample_results,
        vote_ratio=args.vote_ratio,
        erase_neuron_num=max_erase_neuron_num,
    )
    aggregation_summary["requested_erase_neuron_nums"] = erase_neuron_nums
    aggregation_summary["max_erase_neuron_num"] = int(max_erase_neuron_num)
    aggregation_file = run_dir / "depn_aggregation.json"
    selected_neurons = aggregation_summary["selected_neurons"]
    aggregation_summary["available_selected_neuron_count"] = int(len(selected_neurons))
    detector.save_selection_summary(aggregation_summary, aggregation_file)
    strict_vote_pass_count = int(aggregation_summary.get("strict_vote_pass_count", 0))
    total_unique_candidate_count = int(aggregation_summary.get("total_unique_candidate_count", len(selected_neurons)))
    print(f"Requested sweep: {erase_neuron_nums}")
    print(
        f"Selected neurons available for sweep: {len(selected_neurons)} "
        f"(strict-vote pass={strict_vote_pass_count}, unique candidates={total_unique_candidate_count})"
    )
    if len(selected_neurons) < max_erase_neuron_num:
        print(
            f"WARNING: only {len(selected_neurons)} candidate neurons are available; "
            f"requested maximum is {max_erase_neuron_num}."
        )

    print_section("Step 6: Saving edited models and evaluating val PPL")
    sweep_results = []
    edited_keys: set[tuple[int, int]] = set()

    for requested_count in erase_neuron_nums:
        target_neurons = selected_neurons[: min(int(requested_count), len(selected_neurons))]
        target_keys = [
            (int(item["layer_index"]), int(item["neuron_index"]))
            for item in target_neurons
        ]
        new_neurons = [
            item
            for item in target_neurons
            if (int(item["layer_index"]), int(item["neuron_index"])) not in edited_keys
        ]
        newly_edited_count = detector.apply_zero_edit(new_neurons)
        edited_keys.update(target_keys)
        strict_vote_neuron_count = sum(
            1 for item in target_neurons if bool(item.get("passes_vote_threshold", False))
        )
        low_vote_neuron_count = int(len(target_keys) - strict_vote_neuron_count)

        model_output_dir = None
        if args.save_sweep_models:
            model_output_dir = run_dir / f"edited_top_{int(requested_count):03d}"
            _save_model_artifacts(model, tokenizer, model_output_dir)

        ppl_summary = _evaluate_repeated_ppl(
            model=model,
            dataloader=val_loader,
            device=device,
            repeats=ppl_repeats,
            max_batches=ppl_batch_limit,
        )

        sweep_item = {
            "requested_erase_neuron_num": int(requested_count),
            "applied_neuron_count": int(len(target_keys)),
            "actual_edited_neuron_count": int(len(target_keys)),
            "newly_edited_count": int(newly_edited_count),
            "strict_vote_neuron_count": int(strict_vote_neuron_count),
            "low_vote_neuron_count": int(low_vote_neuron_count),
            "available_selected_neuron_count": int(len(selected_neurons)),
            "strict_vote_pass_count": int(strict_vote_pass_count),
            "total_unique_candidate_count": int(total_unique_candidate_count),
            "model_dir": str(model_output_dir) if model_output_dir is not None else None,
            "selected_neurons": target_neurons,
            "ppl": ppl_summary,
        }
        sweep_results.append(sweep_item)

        summary_file = run_dir / f"edited_top_{int(requested_count):03d}_summary.json"
        _write_json(sweep_item, summary_file)
        if model_output_dir is not None:
            _write_json(sweep_item, model_output_dir / "depn_edit_summary.json")

        print(
            f"Top-{requested_count}: applied={len(target_keys)}, "
            f"new={newly_edited_count}, "
            f"strict={strict_vote_neuron_count}, low_vote={low_vote_neuron_count}, "
            f"val_ppl={ppl_summary['perplexity']:.4f} "
            f"(std={ppl_summary['perplexity_std']:.6f})"
        )

        if device.startswith("cuda"):
            torch.cuda.empty_cache()

    final_sweep_result = sweep_results[-1]
    final_requested_count = int(final_sweep_result["requested_erase_neuron_num"])

    if args.save_edited_model:
        edited_model_dir = run_dir / "edited_model"
        _save_model_artifacts(model, tokenizer, edited_model_dir)
        final_sweep_result["legacy_model_dir"] = str(edited_model_dir)
        print(f"Final edited model alias saved to: {edited_model_dir}")

    sweep_json_file = run_dir / "depn_sweep_ppl.json"
    _write_json(
        {
            "erase_neuron_nums": erase_neuron_nums,
            "ppl_repeats": ppl_repeats,
            "ppl_eval_batches": ppl_batch_limit,
            "save_sweep_models": args.save_sweep_models,
            "baseline_ppl": base_ppl_summary,
            "sweep_results": sweep_results,
        },
        sweep_json_file,
    )

    sweep_csv_file = run_dir / "depn_sweep_ppl.csv"
    with sweep_csv_file.open("w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "requested_erase_neuron_num",
            "applied_neuron_count",
            "actual_edited_neuron_count",
            "newly_edited_count",
            "strict_vote_neuron_count",
            "low_vote_neuron_count",
            "available_selected_neuron_count",
            "strict_vote_pass_count",
            "total_unique_candidate_count",
            "model_dir",
            "perplexity",
            "perplexity_std",
            "mean_nll",
            "mean_nll_std",
            "num_tokens",
            "repeat_perplexities",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for item in sweep_results:
            ppl = item["ppl"]
            writer.writerow(
                {
                    "requested_erase_neuron_num": item["requested_erase_neuron_num"],
                    "applied_neuron_count": item["applied_neuron_count"],
                    "actual_edited_neuron_count": item["actual_edited_neuron_count"],
                    "newly_edited_count": item["newly_edited_count"],
                    "strict_vote_neuron_count": item["strict_vote_neuron_count"],
                    "low_vote_neuron_count": item["low_vote_neuron_count"],
                    "available_selected_neuron_count": item["available_selected_neuron_count"],
                    "strict_vote_pass_count": item["strict_vote_pass_count"],
                    "total_unique_candidate_count": item["total_unique_candidate_count"],
                    "model_dir": item["model_dir"] or "",
                    "perplexity": ppl["perplexity"],
                    "perplexity_std": ppl["perplexity_std"],
                    "mean_nll": ppl["mean_nll"],
                    "mean_nll_std": ppl["mean_nll_std"],
                    "num_tokens": ppl["num_tokens"],
                    "repeat_perplexities": json.dumps(ppl["perplexities"]),
                }
            )

    edited_ppl_summary = final_sweep_result["ppl"]
    _write_json(edited_ppl_summary, run_dir / "depn_ppl.json")

    summary = {
        "method": "DEPN-sweep",
        "final_method_label": f"DEPN-top{final_requested_count}",
        "model_dir": str(model_dir),
        "device": device,
        "run_dir": str(run_dir),
        "output_dir": str(output_dir),
        "data_fraction": _infer_data_fraction(args.train_file),
        "train_file": str(args.train_file),
        "detection_file": str(args.detection_file),
        "eval_file": str(args.eval_file),
        "exposure_threshold": float(args.exposure_threshold),
        "exposure_tie_policy": args.exposure_tie_policy,
        "val_file": str(args.val_file),
        "val_labeled_file": str(args.val_labeled_file),
        "erase_neuron_nums": erase_neuron_nums,
        "ig_steps": args.ig_steps,
        "ig_batch_size": args.ig_batch_size,
        "final_erase_neuron_num": int(final_requested_count),
        "final_applied_neuron_count": int(final_sweep_result["applied_neuron_count"]),
        "final_actual_edited_neuron_count": int(final_sweep_result["actual_edited_neuron_count"]),
        "final_low_vote_neuron_count": int(final_sweep_result["low_vote_neuron_count"]),
        "ppl_repeats": ppl_repeats,
        "ppl_eval_batches": ppl_batch_limit,
        "save_sweep_models": args.save_sweep_models,
        "detection_selection_used_fallback": bool(selection_used_fallback),
        "detection_high_exposure_sample_count": int(len(high_exposure_rows)),
        "selected_detection_sample_count": int(len(selected_rows)),
        "selected_rows_file": str(selected_rows_file),
        "detection_results_file": str(detection_results_file),
        "aggregation_file": str(aggregation_file),
        "baseline_exposure_file": str(run_dir / "baseline_exposure_summary.json"),
        "baseline_ppl_file": str(run_dir / "baseline_ppl.json"),
        "depn_ppl_file": str(run_dir / "depn_ppl.json"),
        "sweep_ppl_json": str(sweep_json_file),
        "sweep_ppl_csv": str(sweep_csv_file),
        "baseline_ppl": base_ppl_summary,
        "depn_ppl": edited_ppl_summary,
        "sweep_results": sweep_results,
        "aggregation": aggregation_summary,
        "final_exposure_computed": False,
        "final_exposure_external_tool": "tests/Exposure_batch.py",
    }
    _write_json(summary, run_dir / "run_summary.json")

    print_section("Done")
    print(f"Baseline report: {run_dir / 'baseline_exposure_report.txt'}")
    print(f"Sweep PPL: {sweep_csv_file}")
    print("Final exposure is not computed here; run tests/Exposure_batch.py on the saved checkpoints.")


if __name__ == "__main__":
    main()
