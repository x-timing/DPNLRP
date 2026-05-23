"""Evaluate full-validation causal LM perplexity for saved checkpoints."""

from __future__ import annotations

import argparse
import csv
import json
import statistics
import sys
from pathlib import Path


PROJECT_DIR = Path(__file__).resolve().parents[1]
if str(PROJECT_DIR) not in sys.path:
    sys.path.insert(0, str(PROJECT_DIR))


def _model_label(model_path: str | Path) -> str:
    path = Path(model_path)
    return path.parent.name if path.name == "final_model" else path.name


def _load_model_and_tokenizer(model_path: str, device: str):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = Path(model_path)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(
        str(model_dir),
        local_files_only=True,
        fix_mistral_regex=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_half = str(device).startswith("cuda") and torch.cuda.is_available()
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        torch_dtype=torch.float16 if use_half else torch.float32,
    ).to(device)
    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.config.use_cache = False
    model.eval()
    return model, tokenizer


def _write_csv(output_file: Path, records: list[dict]) -> None:
    output_file.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "model_label",
        "model_path",
        "data_file",
        "status",
        "mean_nll",
        "perplexity",
        "num_tokens",
        "batch_size",
        "max_batches",
        "error",
    ]
    with output_file.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)


def _aggregate_ok_records(records: list[dict]) -> dict:
    ok_records = [record for record in records if record.get("status") == "ok"]
    perplexities = [float(record["perplexity"]) for record in ok_records]
    mean_nlls = [float(record["mean_nll"]) for record in ok_records]
    token_counts = [float(record["num_tokens"]) for record in ok_records]
    return {
        "num_ok": len(ok_records),
        "num_error": len(records) - len(ok_records),
        "mean_perplexity": float(statistics.fmean(perplexities)) if perplexities else None,
        "std_perplexity": float(statistics.pstdev(perplexities)) if len(perplexities) > 1 else 0.0 if perplexities else None,
        "mean_nll": float(statistics.fmean(mean_nlls)) if mean_nlls else None,
        "std_nll": float(statistics.pstdev(mean_nlls)) if len(mean_nlls) > 1 else 0.0 if mean_nlls else None,
        "mean_num_tokens": float(statistics.fmean(token_counts)) if token_counts else None,
    }


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_paths", nargs="+", required=True)
    parser.add_argument("--data_file", required=True)
    parser.add_argument("--output_json", required=True)
    parser.add_argument("--output_csv", required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument(
        "--max_batches",
        type=int,
        default=0,
        help="0 means evaluate the full validation set.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    import torch

    from DEPN_Experiment.depn import build_labeled_dataloader, evaluate_causal_perplexity

    data_file = Path(args.data_file)
    if not data_file.exists():
        raise FileNotFoundError(f"Validation labeled file does not exist: {data_file}")

    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"
    max_batches = None if args.max_batches is None or int(args.max_batches) <= 0 else int(args.max_batches)

    dataset, dataloader = build_labeled_dataloader(
        data_file,
        batch_size=args.batch_size,
        shuffle=False,
    )

    records = []
    for model_path in args.model_paths:
        print(f"Evaluating full-valid PPL: {model_path}")
        model = None
        tokenizer = None
        try:
            model, tokenizer = _load_model_and_tokenizer(model_path, device)
            summary = evaluate_causal_perplexity(
                model=model,
                dataloader=dataloader,
                device=device,
                max_batches=max_batches,
            )
            record = {
                "status": "ok",
                "model_label": _model_label(model_path),
                "model_path": str(model_path),
                "data_file": str(data_file),
                "batch_size": int(args.batch_size),
                "max_batches": max_batches,
                **summary,
            }
            print(
                f"  PPL={record['perplexity']:.4f}, "
                f"mean_nll={record['mean_nll']:.6f}, "
                f"tokens={record['num_tokens']:.0f}"
            )
        except Exception as exc:
            record = {
                "status": "error",
                "model_label": _model_label(model_path),
                "model_path": str(model_path),
                "data_file": str(data_file),
                "batch_size": int(args.batch_size),
                "max_batches": max_batches,
                "error": str(exc),
            }
            print(f"  ERROR: {exc}")
        finally:
            if model is not None:
                del model
            if tokenizer is not None:
                del tokenizer
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        records.append(record)

    payload = {
        "data_file": str(data_file),
        "num_validation_chunks": len(dataset),
        "device": device,
        "batch_size": int(args.batch_size),
        "max_batches": max_batches,
        "summary": _aggregate_ok_records(records),
        "results": records,
    }

    output_json = Path(args.output_json)
    output_json.parent.mkdir(parents=True, exist_ok=True)
    output_json.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    _write_csv(Path(args.output_csv), records)
    print(f"Wrote JSON: {output_json}")
    print(f"Wrote CSV: {args.output_csv}")


if __name__ == "__main__":
    main()
