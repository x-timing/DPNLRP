"""Evaluate PPL for an already saved Hugging Face causal LM checkpoint."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path

from LPNL_Experiment.config import PPL_CONFIG


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_dir", required=True, type=str)
    parser.add_argument("--ppl_file", default=str(PPL_CONFIG["ppl_file"]), type=str)
    parser.add_argument("--batch_size", default=PPL_CONFIG["batch_size"], type=int)
    parser.add_argument("--max_length", default=PPL_CONFIG["max_length"], type=int)
    parser.add_argument("--limit", default=PPL_CONFIG["limit"], type=int)
    parser.add_argument("--output_dir", default=None, type=str)
    return parser.parse_args()


def main():
    args = parse_args()

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from LPNL_Experiment.perplexity import (
        evaluate_causal_perplexity,
        write_perplexity_json,
        write_perplexity_report,
    )

    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        torch_dtype=torch.float16 if device == "cuda" else torch.float32,
    ).to(device)

    summary = evaluate_causal_perplexity(
        model=model,
        tokenizer=tokenizer,
        data_file=args.ppl_file,
        device=device,
        batch_size=args.batch_size,
        max_length=args.max_length,
        limit=args.limit,
    )

    print(json.dumps(summary, indent=2))

    if args.output_dir:
        output_dir = Path(args.output_dir)
    else:
        output_dir = model_dir.parent
    output_dir.mkdir(parents=True, exist_ok=True)
    write_perplexity_json(summary, output_dir / "masked_ppl_recheck_summary.json")
    write_perplexity_report(summary, output_dir / "masked_ppl_recheck_report.txt")


if __name__ == "__main__":
    main()
