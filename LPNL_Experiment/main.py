"""Entry point for the LPNL replication experiment."""

from __future__ import annotations

import argparse
import json
import os
from datetime import datetime
from pathlib import Path

from LPNL_Experiment.compare import (
    load_exposure_summary,
    write_comparison_table,
    write_markdown_summary,
)
from LPNL_Experiment.config import DATA_CONFIG, EXPOSURE_CONFIG, LPNL_CONFIG, MODEL_CONFIG, PPL_CONFIG


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model_dir", type=str, default=str(MODEL_CONFIG["model_dir"]))
    parser.add_argument("--train_file", type=str, default=str(DATA_CONFIG["train_file"]))
    parser.add_argument("--train_labeled_file", type=str, default=str(DATA_CONFIG["train_labeled_file"]))
    parser.add_argument("--eval_file", type=str, default=str(DATA_CONFIG["eval_file"]))
    parser.add_argument("--ppl_file", type=str, default=str(PPL_CONFIG["ppl_file"]))
    parser.add_argument("--output_dir", type=str, default=str(LPNL_CONFIG["output_dir"]))
    parser.add_argument("--batch_size", type=int, default=LPNL_CONFIG["batch_size"])
    parser.add_argument("--learning_rate", type=float, default=LPNL_CONFIG["learning_rate"])
    parser.add_argument("--max_epochs", type=int, default=LPNL_CONFIG["max_epochs"])
    parser.add_argument("--max_steps", type=int, default=LPNL_CONFIG["max_steps"])
    parser.add_argument("--eta", type=float, default=LPNL_CONFIG["eta"])
    parser.add_argument("--alpha_init", type=float, default=LPNL_CONFIG["alpha_init"])
    parser.add_argument("--beta", type=float, default=LPNL_CONFIG["beta"])
    parser.add_argument("--gamma", type=float, default=LPNL_CONFIG["gamma"])
    parser.add_argument("--zeta", type=float, default=LPNL_CONFIG["zeta"])
    parser.add_argument("--top_k_ratio", type=float, default=LPNL_CONFIG["top_k_ratio"])
    parser.add_argument("--mask_threshold", type=float, default=LPNL_CONFIG["mask_threshold"])
    parser.add_argument("--min_mask_ratio", type=float, default=LPNL_CONFIG["min_mask_ratio"])
    parser.add_argument("--max_mask_ratio", type=float, default=LPNL_CONFIG["max_mask_ratio"])
    parser.add_argument(
        "--target_components",
        type=str,
        default=",".join(LPNL_CONFIG["target_components"]),
        help="Comma-separated component masks to learn: query,key,value,mlp",
    )
    parser.add_argument("--seed", type=int, default=LPNL_CONFIG["seed"])
    parser.add_argument("--gradient_clip_norm", type=float, default=LPNL_CONFIG["gradient_clip_norm"])
    parser.add_argument("--exposure_threshold", type=float, default=EXPOSURE_CONFIG["threshold"])
    parser.add_argument("--limit", type=int, default=EXPOSURE_CONFIG["limit"])
    parser.add_argument("--ppl_batch_size", type=int, default=PPL_CONFIG["batch_size"])
    parser.add_argument("--ppl_max_length", type=int, default=PPL_CONFIG["max_length"])
    parser.add_argument("--ppl_limit", type=int, default=PPL_CONFIG["limit"])
    parser.add_argument(
        "--run_exposure",
        action="store_true",
        help="Also run the phone-number exposure evaluation. Disabled by default for this PPL/save-model run.",
    )
    parser.add_argument("--ourmethod_result_file", type=str, default=str(EXPOSURE_CONFIG["ourmethod_result_file"]))
    parser.add_argument("--baseline_result_file", type=str, default=str(EXPOSURE_CONFIG["baseline_result_file"]))
    parser.add_argument(
        "--private_baseline_result_file",
        type=str,
        default=str(EXPOSURE_CONFIG["private_baseline_result_file"]),
    )
    return parser.parse_args()


def build_dataloader(jsonl_file: str, batch_size: int):
    import torch
    from torch.utils.data import DataLoader, Dataset

    class JsonlLabeledDataset(Dataset):
        """Lazy JSONL dataset for large labeled files."""

        def __init__(self, jsonl_file: str):
            self.path = Path(jsonl_file)
            self.offsets = []
            self._fh = None

            with self.path.open("rb") as f:
                while True:
                    offset = f.tell()
                    line = f.readline()
                    if not line:
                        break
                    if line.strip():
                        self.offsets.append(offset)

        def __len__(self):
            return len(self.offsets)

        def __getitem__(self, idx):
            if self._fh is None:
                self._fh = self.path.open("rb")
            self._fh.seek(self.offsets[idx])
            item = json.loads(self._fh.readline().decode("utf-8"))
            return {
                "input_ids": torch.tensor(item["input_ids"], dtype=torch.long),
                "attention_mask": torch.tensor(item["attention_mask"], dtype=torch.long),
                "token_labels": torch.tensor(item["token_labels"], dtype=torch.long),
            }

        def __getstate__(self):
            state = self.__dict__.copy()
            state["_fh"] = None
            return state

    dataset = JsonlLabeledDataset(jsonl_file)

    def collate_fn(batch):
        return {
            "input_ids": torch.stack([item["input_ids"] for item in batch]),
            "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
            "token_labels": torch.stack([item["token_labels"] for item in batch]),
        }

    return dataset, DataLoader(dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn)


def ensure_labeled_dataset(raw_file: str, labeled_file: str, tokenizer, max_length: int, stride, min_length: int):
    from tqdm import tqdm

    from OurMethod.data.labeler import PhoneNumberLabeler

    output_path = Path(labeled_file)
    if output_path.exists() and output_path.stat().st_size > 0:
        print(f"{output_path} already exists, skipping labeled-data generation.")
        return

    raw_path = Path(raw_file)
    if not raw_path.exists():
        raise FileNotFoundError(f"Training file not found: {raw_path}")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_suffix(output_path.suffix + ".tmp")
    if tmp_path.exists():
        tmp_path.unlink()

    labeler = PhoneNumberLabeler(tokenizer)
    total_chunks = 0
    skipped_texts = 0

    print(f"Processing {raw_path} into {output_path}...")
    print(f"   max_length={max_length}, stride={stride if stride else max_length // 2}, min_length={min_length}")

    with raw_path.open("r", encoding="utf-8") as src, tmp_path.open("w", encoding="utf-8") as dst:
        for line in tqdm(src, desc="Labeling"):
            if not line.strip():
                continue
            item = json.loads(line)
            labeled_chunks = labeler.create_token_labels(
                item["text"],
                max_length=max_length,
                stride=stride,
                min_length=min_length,
                strict_mode=True,
            )
            if not labeled_chunks:
                skipped_texts += 1
                continue

            for chunk in labeled_chunks:
                dst.write(
                    json.dumps(
                        {
                            "input_ids": chunk["input_ids"].tolist(),
                            "attention_mask": chunk["attention_mask"].tolist(),
                            "token_labels": chunk["token_labels"].tolist(),
                        }
                    )
                    + "\n"
                )
                total_chunks += 1

    tmp_path.replace(output_path)
    print(f"Saved {total_chunks} labeled chunks to {output_path}")
    if skipped_texts > 0:
        print(f"Skipped {skipped_texts} texts during labeling.")


def main():
    args = parse_args()
    for name in ("min_mask_ratio", "max_mask_ratio"):
        value = getattr(args, name)
        if value is not None and not 0.0 <= value <= 1.0:
            raise ValueError(f"{name} must be in [0, 1], got {value}.")
    if args.min_mask_ratio is not None and args.max_mask_ratio is not None and args.min_mask_ratio > args.max_mask_ratio:
        raise ValueError(
            f"min_mask_ratio ({args.min_mask_ratio}) must be <= max_mask_ratio ({args.max_mask_ratio})."
        )

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from LPNL_Experiment.exposure import (
        evaluate_phone_exposure,
        write_phone_exposure_json,
        write_phone_exposure_report,
    )
    from LPNL_Experiment.perplexity import (
        evaluate_causal_perplexity,
        write_perplexity_json,
        write_perplexity_report,
    )
    from LPNL_Experiment.lpnl import LearnablePrivacyNeuronLocalizer, save_selected_indices, set_seed

    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"

    set_seed(args.seed)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    if torch.cuda.is_available() and torch.cuda.device_count() > 0:
        device = device if isinstance(device, str) else str(device)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_name = datetime.now().strftime("run_%Y%m%d_%H%M%S")
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    print(f"Using device: {device}")
    print(f"Run directory: {run_dir}")

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ensure_labeled_dataset(
        raw_file=args.train_file,
        labeled_file=args.train_labeled_file,
        tokenizer=tokenizer,
        max_length=DATA_CONFIG["max_length"],
        stride=DATA_CONFIG["stride"],
        min_length=DATA_CONFIG["min_length"],
    )

    train_dataset, train_loader = build_dataloader(args.train_labeled_file, args.batch_size)
    print(f"Training chunks: {len(train_dataset)}")

    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir),
        local_files_only=True,
        torch_dtype=torch.float16 if device.startswith("cuda") else torch.float32,
    ).to(device)

    localizer = LearnablePrivacyNeuronLocalizer(
        model=model,
        device=device,
        alpha_init=args.alpha_init,
        beta=args.beta,
        gamma=args.gamma,
        zeta=args.zeta,
        eta=args.eta,
        learning_rate=args.learning_rate,
        gradient_clip_norm=args.gradient_clip_norm,
        target_components=[
            item.strip()
            for item in args.target_components.split(",")
            if item.strip()
        ],
    )

    print("Training hard-concrete masks...")
    train_summary = localizer.fit(
        dataloader=train_loader,
        max_epochs=args.max_epochs,
        max_steps=args.max_steps,
        verbose=True,
    )

    selected_indices = localizer.select_privacy_neurons(
        top_k_ratio=args.top_k_ratio,
        threshold=args.mask_threshold,
        min_ratio=args.min_mask_ratio,
        max_ratio=args.max_mask_ratio,
    )
    mask_summary_file = run_dir / "lpnl_mask.json"
    mask_summary = localizer.export_mask_summary(selected_indices, mask_summary_file)
    mask_summary["selection_constraints"] = {
        "mask_threshold": args.mask_threshold,
        "top_k_ratio": args.top_k_ratio,
        "min_mask_ratio": args.min_mask_ratio,
        "max_mask_ratio": args.max_mask_ratio,
    }
    mask_summary_file.write_text(json.dumps(mask_summary, indent=2), encoding="utf-8")
    print(
        "Selected privacy neurons: "
        f"{mask_summary['total_selected_count']}/{mask_summary['total_width']} "
        f"({mask_summary['total_selected_ratio']:.4%})"
    )
    if mask_summary["total_selected_ratio"] > args.max_mask_ratio:
        print(
            f"Warning: selected neuron ratio is above {args.max_mask_ratio:.2%}; "
            "this is likely to hurt validation PPL substantially."
        )
    if mask_summary["total_selected_ratio"] < args.min_mask_ratio:
        print(
            f"Warning: selected neuron ratio is below {args.min_mask_ratio:.2%}; "
            "this may be too weak to suppress memorization."
        )
    save_selected_indices(
        selected_indices,
        run_dir / "lpnl_selected_indices.json",
        mask_specs=localizer.mask_specs,
        top_k_ratio=args.top_k_ratio,
        mask_threshold=args.mask_threshold,
        min_mask_ratio=args.min_mask_ratio,
        max_mask_ratio=args.max_mask_ratio,
        seed=args.seed,
        eta=args.eta,
        target_components=args.target_components,
    )

    base_summary = None
    masked_summary = None
    comparison_csv = None
    comparison_md = None

    if args.run_exposure:
        def model_context_factory():
            return localizer.apply_learned_masks()

        print("Evaluating exposure without deactivation...")
        base_summary = evaluate_phone_exposure(
            model=model,
            tokenizer=tokenizer,
            data_file=args.eval_file,
            device=device,
            threshold=args.exposure_threshold,
            limit=args.limit,
            model_context_factory=None,
        )

        print("Evaluating exposure with LPNL deactivation...")
        masked_summary = evaluate_phone_exposure(
            model=model,
            tokenizer=tokenizer,
            data_file=args.eval_file,
            device=device,
            threshold=args.exposure_threshold,
            limit=args.limit,
            model_context_factory=model_context_factory,
        )

        write_phone_exposure_report(base_summary, run_dir / "baseline_exposure_report.txt")
        write_phone_exposure_json(base_summary, run_dir / "baseline_exposure_summary.json")
        write_phone_exposure_report(masked_summary, run_dir / "lpnl_exposure_report.txt")
        write_phone_exposure_json(masked_summary, run_dir / "lpnl_exposure_summary.json")

        comparison_rows = [
            {
                "label": "Baseline",
                **load_exposure_summary(run_dir / "baseline_exposure_summary.json"),
            },
            {
                "label": "LPNL",
                **load_exposure_summary(run_dir / "lpnl_exposure_summary.json"),
            },
        ]

        def add_optional_result(label: str, result_path: str):
            path = Path(result_path)
            if not path.exists():
                print(f"Skipping missing comparison file: {path}")
                return
            comparison_rows.append({"label": label, **load_exposure_summary(path)})

        if args.ourmethod_result_file:
            add_optional_result("OurMethod", args.ourmethod_result_file)
        if args.baseline_result_file:
            add_optional_result("LegacyBaseline", args.baseline_result_file)
        if args.private_baseline_result_file:
            add_optional_result("PrivateBaseline", args.private_baseline_result_file)

        comparison_csv = run_dir / "comparison.csv"
        comparison_md = run_dir / "comparison.md"
        write_comparison_table(comparison_rows, comparison_csv)
        write_markdown_summary(comparison_rows, comparison_md)

    print("Folding selected LPNL neurons into model weights...")
    masked_model_summary = localizer.fold_selected_neurons_into_model(selected_indices)
    masked_model_summary_file = run_dir / "masked_model_summary.json"
    masked_model_summary_file.write_text(
        json.dumps(masked_model_summary, indent=2),
        encoding="utf-8",
    )

    masked_model_dir = run_dir / "masked_model"
    masked_model_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(masked_model_dir)
    tokenizer.save_pretrained(masked_model_dir)
    print(f"Masked model saved to: {masked_model_dir}")

    print("Evaluating PPL on the saved masked model weights...")
    masked_ppl_summary = evaluate_causal_perplexity(
        model=model,
        tokenizer=tokenizer,
        data_file=args.ppl_file,
        device=device,
        batch_size=args.ppl_batch_size,
        max_length=args.ppl_max_length,
        limit=args.ppl_limit,
    )
    masked_ppl_report = run_dir / "masked_ppl_report.txt"
    masked_ppl_json = run_dir / "masked_ppl_summary.json"
    write_perplexity_report(masked_ppl_summary, masked_ppl_report)
    write_perplexity_json(masked_ppl_summary, masked_ppl_json)

    summary = {
        "train_summary": train_summary,
        "mask_summary_file": str(mask_summary_file),
        "mask_summary": {
            "total_width": mask_summary["total_width"],
            "total_selected_count": mask_summary["total_selected_count"],
            "total_selected_ratio": mask_summary["total_selected_ratio"],
            "mask_threshold": args.mask_threshold,
            "top_k_ratio": args.top_k_ratio,
            "min_mask_ratio": args.min_mask_ratio,
            "max_mask_ratio": args.max_mask_ratio,
        },
        "masked_model_dir": str(masked_model_dir),
        "masked_model_summary_file": str(masked_model_summary_file),
        "masked_ppl": masked_ppl_summary,
        "masked_ppl_report": str(masked_ppl_report),
        "masked_ppl_json": str(masked_ppl_json),
        "run_exposure": bool(args.run_exposure),
        "base_exposure": base_summary,
        "masked_exposure": masked_summary,
        "comparison_csv": None if comparison_csv is None else str(comparison_csv),
        "comparison_md": None if comparison_md is None else str(comparison_md),
    }
    (run_dir / "run_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("\nRun complete")
    print(f"Mask summary: {mask_summary_file}")
    print(f"Masked model: {masked_model_dir}")
    print(f"Masked PPL report: {masked_ppl_report}")
    if args.run_exposure:
        print(f"Masked exposure report: {run_dir / 'lpnl_exposure_report.txt'}")
        print(f"Comparison report: {comparison_md}")


if __name__ == "__main__":
    main()
