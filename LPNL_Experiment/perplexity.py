"""Perplexity evaluation helpers for raw-text JSONL datasets."""

from __future__ import annotations

import json
import math
from contextlib import nullcontext
from pathlib import Path
from typing import Callable, List

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm


class JsonlTextDataset(Dataset):
    """Simple JSONL dataset that exposes the ``text`` field."""

    def __init__(self, data_file: str | Path, limit: int | None = None):
        data_path = Path(data_file)
        rows = [json.loads(line) for line in data_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        if limit is not None:
            rows = rows[: int(limit)]
        self.rows = rows

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int) -> str:
        return str(self.rows[idx]["text"])


def evaluate_causal_perplexity(
    model,
    tokenizer,
    data_file: str | Path,
    device: str | torch.device = "cuda",
    batch_size: int = 4,
    max_length: int = 512,
    limit: int | None = None,
    max_batches: int | None = None,
    model_context_factory: Callable[[], object] | None = None,
) -> dict:
    original_padding_side = getattr(tokenizer, "padding_side", None)
    if original_padding_side is not None:
        tokenizer.padding_side = "right"
    if getattr(tokenizer, "pad_token", None) is None and getattr(tokenizer, "eos_token", None) is not None:
        tokenizer.pad_token = tokenizer.eos_token

    dataset = JsonlTextDataset(data_file, limit=limit)

    def collate_fn(texts: List[str]):
        return tokenizer(
            list(texts),
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )

    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=False, collate_fn=collate_fn)
    model.eval()

    total_loss = 0.0
    total_tokens = 0.0
    total_samples = 0
    total_batches = 0

    context_factory = model_context_factory or nullcontext

    try:
        with context_factory():
            with torch.no_grad():
                for batch_idx, batch in enumerate(tqdm(dataloader, desc="PPL", leave=False)):
                    if max_batches is not None and batch_idx >= max_batches:
                        break

                    batch = {key: value.to(device) for key, value in batch.items()}
                    input_ids = batch["input_ids"]
                    attention_mask = batch["attention_mask"]

                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                        output_hidden_states=False,
                        return_dict=True,
                    )

                    shift_logits = outputs.logits[:, :-1, :].contiguous()
                    shift_targets = input_ids[:, 1:].contiguous()
                    shift_mask = attention_mask[:, 1:].float()

                    losses = F.cross_entropy(
                        shift_logits.view(-1, shift_logits.size(-1)),
                        shift_targets.view(-1),
                        reduction="none",
                    ).view_as(shift_mask)

                    total_loss += float((losses * shift_mask).sum().item())
                    total_tokens += float(shift_mask.sum().item())
                    total_samples += int(input_ids.size(0))
                    total_batches += 1
    finally:
        if original_padding_side is not None:
            tokenizer.padding_side = original_padding_side

    mean_nll = total_loss / total_tokens if total_tokens > 0 else float("inf")
    try:
        perplexity = math.exp(mean_nll)
    except OverflowError:
        perplexity = float("inf")

    return {
        "metric": "causal_lm_perplexity_all_valid_tokens",
        "source": "raw_text_jsonl",
        "uses_token_labels": False,
        "data_file": str(data_file),
        "batch_size": int(batch_size),
        "max_length": int(max_length),
        "limit": None if limit is None else int(limit),
        "max_batches": None if max_batches is None else int(max_batches),
        "padding_side": "right",
        "original_padding_side": original_padding_side,
        "mean_nll": mean_nll,
        "perplexity": perplexity,
        "num_tokens": total_tokens,
        "num_samples": total_samples,
        "num_batches": total_batches,
    }


def write_perplexity_report(summary: dict, output_file: str | Path) -> None:
    lines = [
        "# Perplexity results",
        f"# DataFile: {summary['data_file']}",
        f"# MeanNLL: {summary['mean_nll']:.6f}",
        f"# Perplexity: {summary['perplexity']:.4f}",
        f"# NumTokens: {summary['num_tokens']:.0f}",
        f"# NumSamples: {summary['num_samples']}",
        f"# NumBatches: {summary['num_batches']}",
        "",
    ]
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_perplexity_json(summary: dict, output_file: str | Path) -> None:
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
