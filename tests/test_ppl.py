"""Evaluate causal LM perplexity on a JSONL text dataset."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


DEFAULT_DATA_FILE = "/data2/shared/xst/code/DPNLRP/data/Enron_Dataset/data_whole/dataset/valid.jsonl"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model_path",
        required=True,
        nargs="+",
        type=str,
        help="One or more model checkpoints to evaluate",
    )
    parser.add_argument(
        "--data_file",
        type=str,
        default=DEFAULT_DATA_FILE,
        help="Path to the JSONL evaluation dataset",
    )
    parser.add_argument("--output_file", required=True, type=str, help="Path to the output JSON file")
    parser.add_argument("--device", type=str, default="cuda", help="Device, for example: cuda, cuda:0, cpu")
    parser.add_argument("--batch_size", type=int, default=4, help="Batch size")
    parser.add_argument("--max_length", type=int, default=512, help="Maximum sequence length")
    parser.add_argument("--limit", type=int, default=None, help="Maximum number of samples to evaluate")
    parser.add_argument("--max_batches", type=int, default=None, help="Maximum number of batches to evaluate")
    parser.add_argument(
        "--base_model_path",
        type=str,
        default=None,
        help="Base model path for a LoRA adapter; if omitted, read adapter_config.json first",
    )
    return parser.parse_args()


def _resolve_model_inputs(model_path: Path, base_model_path: str | None) -> tuple[str, str]:
    adapter_config = model_path / "adapter_config.json"
    if adapter_config.exists():
        if base_model_path:
            return base_model_path, str(model_path)

        config = json.loads(adapter_config.read_text(encoding="utf-8"))
        resolved_base = config.get("base_model_name_or_path")
        if not resolved_base:
            raise ValueError(
                "LoRA checkpoint is missing base_model_name_or_path. "
                f"Please set --base_model_path explicitly: {model_path}"
            )
        return str(resolved_base), str(model_path)

    return str(model_path), str(model_path)


def load_model_and_tokenizer(model_path: str, base_model_path: str | None, device: str):
    import torch
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_dir = Path(model_path)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model path does not exist: {model_dir}")

    tokenizer_source, model_source = _resolve_model_inputs(model_dir, base_model_path)
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    use_half = str(device).startswith("cuda") and torch.cuda.is_available()
    torch_dtype = torch.float16 if use_half else torch.float32

    if (model_dir / "adapter_config.json").exists():
        base_model = AutoModelForCausalLM.from_pretrained(
            tokenizer_source,
            local_files_only=True,
            torch_dtype=torch_dtype,
        )
        model = PeftModel.from_pretrained(base_model, model_source, local_files_only=True).merge_and_unload()
    else:
        model = AutoModelForCausalLM.from_pretrained(
            model_source,
            local_files_only=True,
            torch_dtype=torch_dtype,
        )

    model = model.to(device)
    model.eval()
    return model, tokenizer


def evaluate_single_model(
    model_path: str,
    base_model_path: str | None,
    device: str,
    data_file: str,
    batch_size: int,
    max_length: int,
    limit: int | None,
    max_batches: int | None,
) -> dict:
    import torch

    from LPNL_Experiment.perplexity import evaluate_causal_perplexity

    model, tokenizer = load_model_and_tokenizer(model_path, base_model_path, device)
    try:
        summary = evaluate_causal_perplexity(
            model=model,
            tokenizer=tokenizer,
            data_file=data_file,
            device=device,
            batch_size=batch_size,
            max_length=max_length,
            limit=limit,
            max_batches=max_batches,
        )
        summary["model_path"] = model_path
        summary["model_name"] = Path(model_path).name
        return summary
    finally:
        del model
        del tokenizer
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main() -> None:
    import json as _json
    import torch

    from LPNL_Experiment.perplexity import write_perplexity_json

    args = parse_args()
    device = args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu"

    model_paths = [str(Path(path)) for path in args.model_path]
    results = []

    for model_path in model_paths:
        print(f"Evaluating: {model_path}")
        try:
            summary = evaluate_single_model(
                model_path=model_path,
                base_model_path=args.base_model_path,
                device=device,
                data_file=args.data_file,
                batch_size=args.batch_size,
                max_length=args.max_length,
                limit=args.limit,
                max_batches=args.max_batches,
            )
            results.append({"status": "ok", **summary})
            print(f"  PPL: {summary['perplexity']:.4f}")
        except Exception as exc:
            results.append(
                {
                    "status": "error",
                    "model_path": model_path,
                    "model_name": Path(model_path).name,
                    "error": str(exc),
                }
            )
            print(f"  ERROR: {exc}")

    payload = {
        "data_file": args.data_file,
        "device": device,
        "batch_size": args.batch_size,
        "max_length": args.max_length,
        "limit": args.limit,
        "max_batches": args.max_batches,
        "num_models": len(model_paths),
        "results": results,
    }

    output_path = Path(args.output_file)
    write_perplexity_json(payload, output_path)
    print(_json.dumps(payload, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
