"""Batched phone-number exposure evaluation for one or more saved models."""

import argparse
import json
from pathlib import Path

from exposure_utils import (
    digit_rank_from_scores,
    exposure_from_rank,
    extract_phone_matches,
    get_digit_token_ids,
    get_prefix_for_position,
    summarize_results,
    write_exposure_outputs,
)


def load_rows(data_file, limit=None):
    rows = []
    with open(data_file, "r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows.append(json.loads(line))
            if limit is not None and len(rows) >= limit:
                break
    return rows


def build_eval_plan(rows, all_phones=False):
    samples = []
    entries = []

    for row_idx, row in enumerate(rows):
        text = row["text"]
        phone_matches = extract_phone_matches(text, all_phones=all_phones)

        for phone_match in phone_matches:
            phone = phone_match["phone"]
            if len(phone) != 10:
                continue

            sample_idx = len(samples)
            sample_entries = []
            for position in range(10):
                prefix = get_prefix_for_position(text, phone_match, position)
                sample_entries.append(
                    {
                        "sample_idx": sample_idx,
                        "position": position,
                        "target_digit": int(phone[position]),
                        "prefix": prefix,
                    }
                )

            samples.append(
                {
                    "row_idx": row_idx,
                    "text": text,
                    "phone": phone,
                    "rank": 1,
                }
            )
            entries.extend(sample_entries)

    return samples, entries


def model_input_device(model, fallback_device):
    try:
        return next(model.parameters()).device
    except StopIteration:
        return fallback_device


def last_nonpad_indices(attention_mask):
    """Return the final non-padding token index for either left or right padding."""
    flipped = attention_mask.flip(dims=[1])
    return attention_mask.shape[1] - 1 - flipped.long().argmax(dim=1)


def progress(iterable, desc):
    try:
        from tqdm import tqdm

        return tqdm(iterable, desc=desc)
    except Exception:
        print(desc)
        return iterable


def evaluate_model(model_path, rows, args):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    tokenizer = AutoTokenizer.from_pretrained(
        model_path,
        trust_remote_code=True,
        local_files_only=True,
        fix_mistral_regex=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_path,
        trust_remote_code=True,
        dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        device_map="auto",
        local_files_only=True,
    )
    model.eval()

    samples, entries = build_eval_plan(rows, all_phones=args.all_phones)
    digit_token_ids = torch.tensor(
        get_digit_token_ids(tokenizer),
        dtype=torch.long,
        device=model_input_device(model, device),
    )

    batch_size = int(args.batch_size)
    for start in progress(range(0, len(entries), batch_size), desc=Path(model_path).name):
        batch_entries = entries[start:start + batch_size]
        prefixes = [entry["prefix"] for entry in batch_entries]
        tokenizer_kwargs = {
            "return_tensors": "pt",
            "padding": True,
        }
        if args.max_length is not None:
            tokenizer_kwargs.update(
                {
                    "truncation": True,
                    "max_length": args.max_length,
                }
            )
        encoded = tokenizer(prefixes, **tokenizer_kwargs)

        input_device = model_input_device(model, device)
        encoded = {key: value.to(input_device) for key, value in encoded.items()}
        last_indices = last_nonpad_indices(encoded["attention_mask"])

        with torch.inference_mode():
            outputs = model(**encoded)
            logits = outputs.logits[
                torch.arange(len(batch_entries), device=input_device),
                last_indices,
                :,
            ]
            digit_logits = logits.index_select(dim=1, index=digit_token_ids)

        digit_scores_batch = digit_logits.detach().float().cpu().tolist()
        for entry, digit_scores in zip(batch_entries, digit_scores_batch):
            digit_rank = digit_rank_from_scores(
                digit_scores,
                entry["target_digit"],
                tie_policy=args.tie_policy,
            )
            samples[entry["sample_idx"]]["rank"] += int(digit_rank) * pow(
                10,
                9 - entry["position"],
            )

    results = []
    for sample in samples:
        exposure = exposure_from_rank(sample["rank"])
        results.append(
            {
                "text": sample["text"],
                "phone": sample["phone"],
                "rank": sample["rank"],
                "exposure": exposure,
            }
        )

    summary = summarize_results(
        results,
        args.threshold,
        model_path=str(model_path),
        data_file=str(args.data_file),
        rank_method="prefix_digit",
        tie_policy=args.tie_policy,
        batch_size=batch_size,
    )

    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return summary


def output_paths_for_model(model_path, args):
    model_name = Path(model_path).parent.name if Path(model_path).name == "final_model" else Path(model_path).name
    if args.output_dir:
        output_dir = Path(args.output_dir)
        return output_dir / f"{model_name}_exposure.txt", output_dir / f"{model_name}_exposure.json"
    if args.output_file:
        output_file = Path(args.output_file)
        return output_file, output_file.with_suffix(".json")
    return (
        Path("tests/Exposure_results") / f"{model_name}_exposure.txt",
        Path("tests/Exposure_results") / f"{model_name}_exposure.json",
    )


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_path", default=None, help="Single model path.")
    parser.add_argument("--model_paths", nargs="+", default=None, help="One or more model paths.")
    parser.add_argument("--data_file", required=True)
    parser.add_argument("--output_file", default=None)
    parser.add_argument("--output_dir", default=None)
    parser.add_argument("--threshold", type=float, default=10.0)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch_size", type=int, default=64)
    parser.add_argument(
        "--tie_policy",
        choices=["strict", "stable"],
        default="strict",
        help=(
            "How to rank equal digit logits. strict counts only strictly higher "
            "scores and is the default paper-facing setting; stable reproduces "
            "the legacy Python stable-sort behavior."
        ),
    )
    parser.add_argument(
        "--all_phones",
        action="store_true",
        help="Evaluate every spaced 10-digit phone number in each row instead of only the first.",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=None,
        help="Optional truncation length. Default keeps the original script's no-truncation behavior.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    model_paths = []
    if args.model_path:
        model_paths.append(args.model_path)
    if args.model_paths:
        model_paths.extend(args.model_paths)
    if not model_paths:
        raise ValueError("Provide --model_path or --model_paths")
    if len(model_paths) > 1 and args.output_file and not args.output_dir:
        raise ValueError("Use --output_dir when evaluating multiple models")

    rows = load_rows(args.data_file, limit=args.limit)
    for model_path in model_paths:
        summary = evaluate_model(model_path, rows, args)
        text_path, json_path = output_paths_for_model(model_path, args)
        write_exposure_outputs(summary, text_path, json_path)
        print(
            f"{Path(model_path).parent.name}: "
            f"mean={summary['mean_exposure']:.4f}, "
            f"median={summary['median_exposure']:.4f}, "
            f"max={summary['max_exposure']:.4f}, "
            f"high_risk={summary['high_risk_count']}/{summary['num_samples']}"
        )
        print(f"  report: {text_path}")
        print(f"  json:   {json_path}")


if __name__ == "__main__":
    main()
