"""DEPN-style privacy neuron detection and editing for Qwen2.5."""

from __future__ import annotations

import json
import math
import random
from collections import Counter, defaultdict
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, List, Sequence

import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from OurMethod.data import LabeledDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def unwrap_causal_model(model: nn.Module) -> nn.Module:
    if hasattr(model, "causal_model"):
        return model.causal_model
    return model


def get_transformer_layers(model: nn.Module) -> List[nn.Module]:
    core = unwrap_causal_model(model)
    if hasattr(core, "model") and hasattr(core.model, "layers"):
        return list(core.model.layers)
    if hasattr(core, "layers"):
        return list(core.layers)
    raise AttributeError("Unable to locate transformer layers on the provided model.")


def build_labeled_dataloader(
    jsonl_file: str | Path,
    batch_size: int = 1,
    shuffle: bool = False,
):
    dataset = LabeledDataset(str(jsonl_file))

    def collate_fn(batch):
        return {
            "input_ids": torch.stack([item["input_ids"] for item in batch]),
            "attention_mask": torch.stack([item["attention_mask"] for item in batch]),
            "token_labels": torch.stack([item["token_labels"] for item in batch]),
        }

    return dataset, DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, collate_fn=collate_fn)


def write_jsonl(rows: Sequence[dict], output_file: str | Path) -> None:
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _lm_loss_from_logits(logits: torch.Tensor, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_targets = input_ids[:, 1:].contiguous()
    shift_mask = attention_mask[:, 1:].float()
    losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_targets.view(-1),
        reduction="none",
    ).view_as(shift_mask)
    return (losses * shift_mask).sum() / shift_mask.sum().clamp_min(1.0)


def evaluate_causal_perplexity(
    model: nn.Module,
    dataloader: DataLoader,
    device: str | torch.device,
    max_batches: int | None = None,
) -> dict:
    model.eval()
    total_loss = 0.0
    total_tokens = 0.0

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

    mean_nll = total_loss / total_tokens if total_tokens > 0 else float("inf")
    try:
        perplexity = math.exp(mean_nll)
    except OverflowError:
        perplexity = float("inf")
    return {
        "mean_nll": mean_nll,
        "perplexity": perplexity,
        "num_tokens": total_tokens,
    }


@contextmanager
def _capture_down_proj_inputs(layers: Sequence[nn.Module]):
    activations = {}
    handles = []

    def make_hook(layer_idx: int):
        def hook(module, inputs):
            del module
            activations[layer_idx] = inputs[0]

        return hook

    try:
        for layer_idx, layer in enumerate(layers):
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_hook(layer_idx)))
        yield activations
    finally:
        for handle in handles:
            handle.remove()


class DEPNPrivacyNeuronDetector:
    """Integrated-gradient detector plus zero-column editor."""

    def __init__(
        self,
        model: nn.Module,
        device: str | torch.device,
        ig_steps: int = 160,
        ig_batch_size: int = 16,
        candidate_threshold_ratio: float = 0.1,
        score_mode: str = "probability",
    ):
        self.model = model.to(device)
        self.device = torch.device(device)
        self.layers = get_transformer_layers(self.model)
        self.ig_steps = int(ig_steps)
        self.ig_batch_size = max(1, int(ig_batch_size))
        self.candidate_threshold_ratio = float(candidate_threshold_ratio)
        self.score_mode = score_mode

        for param in self.model.parameters():
            param.requires_grad = False
        self.model.eval()
        if hasattr(self.model, "config"):
            self.model.config.use_cache = False

    def _privacy_positions(self, token_labels: torch.Tensor, attention_mask: torch.Tensor) -> List[int]:
        positions = (
            ((token_labels == 1) & (attention_mask > 0))
            .nonzero(as_tuple=False)
            .flatten()
            .tolist()
        )
        return [pos for pos in sorted(set(positions)) if pos > 0]

    def _collect_layer_inputs(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> List[torch.Tensor]:
        activations = {}
        with _capture_down_proj_inputs(self.layers) as captured:
            with torch.no_grad():
                _ = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
        missing = [idx for idx in range(len(self.layers)) if idx not in captured]
        if missing:
            raise RuntimeError(f"Missing down_proj activations for layers: {missing}")
        for idx in range(len(self.layers)):
            activations[idx] = captured[idx].detach()
        return [activations[idx] for idx in range(len(self.layers))]

    def _score_single_position(
        self,
        layer_idx: int,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        original: torch.Tensor,
        target_token_id: int,
        prediction_position: int,
    ) -> torch.Tensor:
        if original.numel() == 0:
            return torch.zeros(0, device="cpu")

        width = int(original.shape[-1])
        total_grad = torch.zeros(width, dtype=torch.float32, device="cpu")
        num_points = max(1, int(self.ig_steps))
        step = original.detach() / float(num_points)

        # Match the original DEPN implementation: use left-endpoint samples
        # 0, 1/m, ..., (m-1)/m and multiply the summed gradients by step.
        for start in range(0, num_points, self.ig_batch_size):
            end = min(start + self.ig_batch_size, num_points)
            batch_indices = torch.arange(
                start,
                end,
                device=self.device,
                dtype=original.dtype,
            ).view(-1, 1)
            scaled_values = (batch_indices * step.view(1, -1)).detach().requires_grad_(True)

            repeated_input_ids = input_ids.repeat(end - start, 1)
            repeated_attention_mask = attention_mask.repeat(end - start, 1)

            def hook(module, inputs):
                del module
                hidden = inputs[0].clone()
                hidden[:, prediction_position, :] = scaled_values
                return (hidden,) + tuple(inputs[1:])

            handle = self.layers[layer_idx].mlp.down_proj.register_forward_pre_hook(hook)
            try:
                outputs = self.model(
                    input_ids=repeated_input_ids,
                    attention_mask=repeated_attention_mask,
                    use_cache=False,
                    output_hidden_states=False,
                    return_dict=True,
                )
                logits = outputs.logits[:, prediction_position, :]
                gather_index = torch.full(
                    (end - start, 1),
                    int(target_token_id),
                    device=self.device,
                    dtype=torch.long,
                )
                if self.score_mode == "probability":
                    token_scores = torch.softmax(logits.float(), dim=-1).gather(-1, gather_index).squeeze(-1)
                elif self.score_mode == "log_probability":
                    token_scores = torch.log_softmax(logits.float(), dim=-1).gather(-1, gather_index).squeeze(-1)
                else:
                    raise ValueError(
                        f"Unsupported score_mode={self.score_mode!r}. Expected 'probability' or 'log_probability'."
                    )
                grads = torch.autograd.grad(token_scores.sum(), scaled_values, retain_graph=False, allow_unused=False)[0]
                total_grad += grads.detach().sum(dim=0).float().cpu()
            finally:
                handle.remove()

        return total_grad * step.detach().float().cpu()

    def _score_single_layer(
        self,
        layer_idx: int,
        layer_input: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        target_token_ids: torch.Tensor,
        prediction_positions: Sequence[int],
    ) -> torch.Tensor:
        if not prediction_positions:
            width = int(layer_input.shape[-1])
            return torch.zeros(width, device="cpu")

        scores = torch.zeros(int(layer_input.shape[-1]), dtype=torch.float32, device="cpu")
        for prediction_position, target_token_id in zip(prediction_positions, target_token_ids.tolist()):
            original = layer_input[0, int(prediction_position), :].detach()
            scores += self._score_single_position(
                layer_idx=layer_idx,
                input_ids=input_ids,
                attention_mask=attention_mask,
                original=original,
                target_token_id=int(target_token_id),
                prediction_position=int(prediction_position),
            )
        return scores

    def _candidates_from_scores(self, scores: torch.Tensor, threshold: float | None = None) -> List[dict]:
        scores = torch.nan_to_num(scores.detach().float().cpu(), nan=0.0, posinf=0.0, neginf=0.0)
        if scores.numel() == 0:
            return []

        if threshold is None:
            max_score = float(scores.max().item())
            threshold = max_score * self.candidate_threshold_ratio
            allow_layer_fallback = True
        else:
            threshold = float(threshold)
            allow_layer_fallback = False

        candidate_indices = torch.nonzero(scores >= threshold, as_tuple=False).flatten()
        if candidate_indices.numel() == 0 and allow_layer_fallback:
            candidate_indices = torch.argmax(scores).view(1)

        if candidate_indices.numel() == 0:
            return []

        candidate_scores = scores[candidate_indices]
        order = torch.argsort(candidate_scores, descending=True)
        candidate_indices = candidate_indices[order]
        candidate_scores = candidate_scores[order]

        return [
            {
                "neuron_index": int(index),
                "score": float(score),
            }
            for index, score in zip(candidate_indices.tolist(), candidate_scores.tolist())
        ]

    def detect_sample(self, batch: dict, sample_index: int, meta: dict | None = None) -> dict:
        meta = dict(meta or {})
        batch = {key: value.to(self.device) for key, value in batch.items()}
        input_ids = batch["input_ids"]
        attention_mask = batch["attention_mask"]
        token_labels = batch["token_labels"]

        if input_ids.shape[0] != 1:
            raise ValueError(f"detect_sample expects batch size 1, got {input_ids.shape[0]}")

        privacy_positions = self._privacy_positions(token_labels[0], attention_mask[0])
        prediction_positions = [pos - 1 for pos in privacy_positions if pos > 0]
        target_token_ids = input_ids[0, privacy_positions].detach().long()

        result = {
            "sample_index": int(sample_index),
            **meta,
            "privacy_positions": privacy_positions,
            "prediction_positions": prediction_positions,
            "private_token_count": int(len(privacy_positions)),
            "layer_candidates": [],
        }

        if not prediction_positions:
            result["candidate_count"] = 0
            return result

        layer_inputs = self._collect_layer_inputs(input_ids, attention_mask)
        layer_scores = []
        for layer_idx, layer_input in enumerate(layer_inputs):
            layer_scores.append(
                self._score_single_layer(
                    layer_idx=layer_idx,
                    layer_input=layer_input,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    target_token_ids=target_token_ids,
                    prediction_positions=prediction_positions,
                )
            )

        global_max_score = max((float(scores.max().item()) for scores in layer_scores if scores.numel() > 0), default=0.0)
        global_threshold = global_max_score * self.candidate_threshold_ratio
        result["global_max_score"] = float(global_max_score)
        result["candidate_threshold"] = float(global_threshold)

        for layer_idx, scores in enumerate(layer_scores):
            candidates = self._candidates_from_scores(scores, threshold=global_threshold)
            layer_summary = {
                "layer_index": int(layer_idx),
                "width": int(scores.numel()),
                "max_score": float(scores.max().item()) if scores.numel() > 0 else 0.0,
                "candidate_count": int(len(candidates)),
                "candidates": candidates,
            }
            result["layer_candidates"].append(layer_summary)

        result["candidate_count"] = int(
            sum(layer_summary["candidate_count"] for layer_summary in result["layer_candidates"])
        )
        return result

    def detect_dataset(
        self,
        dataloader: DataLoader,
        metadata_rows: Sequence[dict] | None = None,
        max_samples: int | None = None,
    ) -> List[dict]:
        results: List[dict] = []
        for sample_index, batch in enumerate(tqdm(dataloader, desc="DEPN detection")):
            if max_samples is not None and sample_index >= max_samples:
                break
            meta = metadata_rows[sample_index] if metadata_rows and sample_index < len(metadata_rows) else {}
            result = self.detect_sample(batch, sample_index=sample_index, meta=meta)
            results.append(result)
        return results

    @staticmethod
    def aggregate_candidates(
        sample_results: Sequence[dict],
        vote_ratio: float = 0.5,
        erase_neuron_num: int = 20,
    ) -> dict:
        vote_counter: Counter[tuple[int, int]] = Counter()
        total_scores: defaultdict[tuple[int, int], float] = defaultdict(float)
        score_counts: defaultdict[tuple[int, int], int] = defaultdict(int)

        for sample in sample_results:
            sample_seen = set()
            for layer_summary in sample.get("layer_candidates", []):
                layer_idx = int(layer_summary["layer_index"])
                for candidate in layer_summary.get("candidates", []):
                    key = (layer_idx, int(candidate["neuron_index"]))
                    sample_seen.add(key)
                    total_scores[key] += float(candidate["score"])
                    score_counts[key] += 1
            for key in sample_seen:
                vote_counter[key] += 1

        if not vote_counter:
            return {
                "method": "depn_integrated_gradients_zero_edit",
                "vote_ratio": float(vote_ratio),
                "erase_neuron_num": int(erase_neuron_num),
                "sample_count": int(len(sample_results)),
                "min_votes": int(max(1, math.ceil(len(sample_results) * float(vote_ratio)))) if sample_results else 0,
                "total_unique_candidate_count": 0,
                "strict_vote_pass_count": 0,
                "selected_from_strict_vote_count": 0,
                "selected_from_low_vote_count": 0,
                "selected_neurons": [],
                "candidate_stats": [],
            }

        min_votes = max(1, math.ceil(len(sample_results) * float(vote_ratio)))
        strict_vote_keys = {key for key, count in vote_counter.items() if count >= min_votes}
        all_candidates = sorted(
            vote_counter.keys(),
            key=lambda key: (-vote_counter[key], -total_scores[key], key[0], key[1]),
        )
        selected_keys = all_candidates[: int(erase_neuron_num)]

        selected_neurons = []
        for layer_idx, neuron_idx in selected_keys:
            count = score_counts[(layer_idx, neuron_idx)]
            passes_vote_threshold = (layer_idx, neuron_idx) in strict_vote_keys
            selected_neurons.append(
                {
                    "layer_index": int(layer_idx),
                    "neuron_index": int(neuron_idx),
                    "votes": int(vote_counter[(layer_idx, neuron_idx)]),
                    "mean_score": float(total_scores[(layer_idx, neuron_idx)] / max(1, count)),
                    "total_score": float(total_scores[(layer_idx, neuron_idx)]),
                    "passes_vote_threshold": bool(passes_vote_threshold),
                }
            )

        candidate_stats = [
            {
                "layer_index": int(layer_idx),
                "neuron_index": int(neuron_idx),
                "votes": int(vote_counter[(layer_idx, neuron_idx)]),
                "mean_score": float(total_scores[(layer_idx, neuron_idx)] / max(1, score_counts[(layer_idx, neuron_idx)])),
                "total_score": float(total_scores[(layer_idx, neuron_idx)]),
                "passes_vote_threshold": bool((layer_idx, neuron_idx) in strict_vote_keys),
            }
            for layer_idx, neuron_idx in all_candidates[
                : min(len(all_candidates), max(int(erase_neuron_num) * 5, int(erase_neuron_num)))
            ]
        ]
        selected_strict_count = sum(1 for key in selected_keys if key in strict_vote_keys)

        return {
            "method": "depn_integrated_gradients_zero_edit",
            "vote_ratio": float(vote_ratio),
            "erase_neuron_num": int(erase_neuron_num),
            "sample_count": int(len(sample_results)),
            "min_votes": int(min_votes),
            "total_unique_candidate_count": int(len(all_candidates)),
            "strict_vote_pass_count": int(len(strict_vote_keys)),
            "selected_from_strict_vote_count": int(selected_strict_count),
            "selected_from_low_vote_count": int(len(selected_keys) - selected_strict_count),
            "selected_neurons": selected_neurons,
            "candidate_stats": candidate_stats,
        }

    def apply_zero_edit(self, selected_neurons: Sequence[dict]) -> int:
        selected_keys = []
        seen = set()
        for item in selected_neurons:
            key = (int(item["layer_index"]), int(item["neuron_index"]))
            if key in seen:
                continue
            seen.add(key)
            selected_keys.append(key)

        edited = 0
        for layer_idx, neuron_idx in selected_keys:
            if layer_idx < 0 or layer_idx >= len(self.layers):
                continue
            down_proj = self.layers[layer_idx].mlp.down_proj
            if neuron_idx < 0 or neuron_idx >= down_proj.weight.shape[1]:
                continue
            with torch.no_grad():
                down_proj.weight[:, neuron_idx].zero_()
            edited += 1
        return edited

    @staticmethod
    def save_selection_summary(summary: dict, output_file: str | Path) -> None:
        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8")
