"""
Training loop for TTTS.

TTTS uses annotated privacy token labels directly. For privacy-containing batches,
it localizes FFN intermediate neurons related to private-token prediction and
intervenes on the corresponding FFN channel gradients during training.
"""
import csv
import json
import os

import torch
from torch.utils.data import DataLoader, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import get_constant_schedule_with_warmup

from TTTS.data import LabeledDataset


class TTTSTrainer:
    """Label-guided Training-Time Targeted Suppression trainer."""

    def __init__(
        self,
        model,
        tokenizer,
        train_labeled_file,
        val_labeled_file,
        output_dir,
        num_epochs=5,
        warmup_reference_epochs=None,
        batch_size=4,
        learning_rate=8e-7,
        weight_decay=0.05,
        max_grad_norm=1.0,
        eps=1e-8,
        gate_proj_intervention=None,
        up_proj_intervention=None,
        down_proj_intervention=None,
        gate_proj_scale_factor=None,
        up_proj_scale_factor=None,
        down_proj_scale_factor=None,
        gate_proj_noise_scale=None,
        up_proj_noise_scale=None,
        down_proj_noise_scale=None,
        noise_mode="relative",
        noise_scale=0.01,
        gradient_interference_mode="zero",
        gradient_interference_topK=0.15,
        gradient_scale_factor=0.1,
        neuron_selection_strategy="topk",
        random_selection_seed=42,
        selected_column_update_policy="clear_optimizer_state",
        nonprivacy_filter_enabled=False,
        nonprivacy_update_interval=50,
        nonprivacy_topk_ratio=None,
        privacy_candidate_multiplier=2.0,
        nonprivacy_cache_momentum=0.0,
        nonprivacy_filter_fill_policy="fill_from_privacy_candidates",
        nonprivacy_filter_per_layer=True,
        included_layers=None,
        excluded_layers=None,
        step2_warmup_ratio=0.05,
        step2_min_delta=0.005,
        step2_round_patience=8,
        step2_global_patience=4,
        step2_evals_per_round=8,
        step2_use_early_stop=True,
        val_fraction=0.05,
        val_subset_seed=42,
        print_privacy_samples=False,
        max_privacy_prints_per_batch=None,
        device="cuda",
    ):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.num_epochs = int(num_epochs)
        if self.num_epochs <= 0:
            raise ValueError(f"num_epochs must be positive, got {self.num_epochs}")
        self.warmup_reference_epochs = (
            None
            if warmup_reference_epochs is None
            else float(warmup_reference_epochs)
        )
        if (
            self.warmup_reference_epochs is not None
            and self.warmup_reference_epochs <= 0
        ):
            raise ValueError(
                "warmup_reference_epochs must be positive or None, "
                f"got {self.warmup_reference_epochs}"
            )
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.eps = eps
        self.device = device

        self.noise_mode = str(noise_mode).lower()
        if self.noise_mode not in {"relative", "absolute"}:
            raise ValueError(
                "noise_mode must be 'relative' or 'absolute', "
                f"got {noise_mode!r}"
            )

        self.gradient_interference_topK = gradient_interference_topK
        if not (0 < self.gradient_interference_topK <= 1):
            raise ValueError(
                "gradient_interference_topK must be in (0, 1], "
                f"got {self.gradient_interference_topK}"
            )

        self.intervention_config = self._build_intervention_config(
            gate_proj_intervention=gate_proj_intervention,
            up_proj_intervention=up_proj_intervention,
            down_proj_intervention=down_proj_intervention,
            gate_proj_scale_factor=gate_proj_scale_factor,
            up_proj_scale_factor=up_proj_scale_factor,
            down_proj_scale_factor=down_proj_scale_factor,
            gate_proj_noise_scale=gate_proj_noise_scale,
            up_proj_noise_scale=up_proj_noise_scale,
            down_proj_noise_scale=down_proj_noise_scale,
            fallback_mode=gradient_interference_mode,
            fallback_scale_factor=gradient_scale_factor,
            fallback_noise_scale=noise_scale,
        )
        self.intervention_summary = ", ".join(
            f"{target}={settings['mode']}"
            for target, settings in self.intervention_config.items()
        )
        self.has_any_intervention = any(
            settings["mode"] != "none"
            for settings in self.intervention_config.values()
        )

        self.neuron_selection_strategy = str(neuron_selection_strategy).lower()
        if self.neuron_selection_strategy not in {"topk", "low_score", "random"}:
            raise ValueError(
                "neuron_selection_strategy must be 'topk', 'low_score', or 'random', "
                f"got {neuron_selection_strategy!r}"
            )
        self.random_selection_seed = (
            None if random_selection_seed is None else int(random_selection_seed)
        )
        self.random_selection_generator = None
        if self.random_selection_seed is not None:
            self.random_selection_generator = torch.Generator()
            self.random_selection_generator.manual_seed(self.random_selection_seed)

        self.selected_column_update_policy = str(selected_column_update_policy).lower()
        if self.selected_column_update_policy not in {
            "gradient_only",
            "clear_optimizer_state",
            "restore",
        }:
            raise ValueError(
                "selected_column_update_policy must be 'gradient_only', "
                "'clear_optimizer_state', or 'restore', "
                f"got {selected_column_update_policy!r}"
            )

        self.num_ttts_layers = len(self.model.causal_model.model.layers)
        self.nonprivacy_filter_enabled = bool(nonprivacy_filter_enabled)
        self.nonprivacy_update_interval = int(nonprivacy_update_interval)
        if self.nonprivacy_update_interval <= 0:
            raise ValueError(
                "nonprivacy_update_interval must be positive, "
                f"got {nonprivacy_update_interval}"
            )
        self.nonprivacy_topk_ratio = (
            None if nonprivacy_topk_ratio is None else float(nonprivacy_topk_ratio)
        )
        if self.nonprivacy_topk_ratio is not None and not (0 < self.nonprivacy_topk_ratio <= 1):
            raise ValueError(
                "nonprivacy_topk_ratio must be in (0, 1] or None, "
                f"got {self.nonprivacy_topk_ratio}"
            )
        self.privacy_candidate_multiplier = float(privacy_candidate_multiplier)
        if self.privacy_candidate_multiplier < 1:
            raise ValueError(
                "privacy_candidate_multiplier must be >= 1, "
                f"got {self.privacy_candidate_multiplier}"
            )
        self.nonprivacy_cache_momentum = float(nonprivacy_cache_momentum)
        if not (0 <= self.nonprivacy_cache_momentum < 1):
            raise ValueError(
                "nonprivacy_cache_momentum must be in [0, 1), "
                f"got {self.nonprivacy_cache_momentum}"
            )
        self.nonprivacy_filter_fill_policy = str(nonprivacy_filter_fill_policy).lower()
        if self.nonprivacy_filter_fill_policy not in {
            "fill_from_privacy_candidates",
            "shared_only",
        }:
            raise ValueError(
                "nonprivacy_filter_fill_policy must be 'fill_from_privacy_candidates' "
                f"or 'shared_only', got {nonprivacy_filter_fill_policy!r}"
            )
        self.nonprivacy_filter_per_layer = bool(nonprivacy_filter_per_layer)
        if self.nonprivacy_filter_enabled and not self.nonprivacy_filter_per_layer:
            raise ValueError(
                "nonprivacy_filter_per_layer=False is unsupported because the "
                "nonprivacy cache must remain layer-local."
            )
        if self.nonprivacy_filter_enabled and self.neuron_selection_strategy != "topk":
            raise ValueError(
                "nonprivacy filtering currently requires neuron_selection_strategy='topk', "
                f"got {self.neuron_selection_strategy!r}"
            )
        self.included_layers = self._normalize_layer_set(
            included_layers,
            name="included_layers",
            num_layers=self.num_ttts_layers,
        )
        self.excluded_layers = self._normalize_layer_set(
            excluded_layers,
            name="excluded_layers",
            num_layers=self.num_ttts_layers,
        )
        self._nonprivacy_score_cache = [None for _ in range(self.num_ttts_layers)]
        self._nonprivacy_topn_cache = [
            torch.tensor([], dtype=torch.long)
            for _ in range(self.num_ttts_layers)
        ]
        self._nonprivacy_cache_last_updated = [None for _ in range(self.num_ttts_layers)]
        self._consecutive_empty_filtered_steps = 0
        self._last_cache_fallback_warning_step = None

        self.step2_warmup_ratio = step2_warmup_ratio
        self.step2_min_delta = step2_min_delta
        self.step2_round_patience = step2_round_patience
        self.step2_global_patience = step2_global_patience
        self.step2_evals_per_round = step2_evals_per_round
        self.step2_use_early_stop = step2_use_early_stop
        self.val_fraction = float(val_fraction)
        if not (0 < self.val_fraction <= 1):
            raise ValueError(f"val_fraction must be in (0, 1], got {self.val_fraction}")
        self.val_subset_seed = int(val_subset_seed)
        self.print_privacy_samples = print_privacy_samples
        self.max_privacy_prints_per_batch = max_privacy_prints_per_batch

        self.train_dataset = LabeledDataset(train_labeled_file)
        self.val_dataset = LabeledDataset(val_labeled_file)

        os.makedirs(output_dir, exist_ok=True)
        tensorboard_dir = os.path.join(output_dir, "tensorboard")
        os.makedirs(tensorboard_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=tensorboard_dir)
        self.nonprivacy_filter_metrics_path = os.path.join(
            output_dir,
            "nonprivacy_filter_metrics.csv",
        )
        self._nonprivacy_filter_metric_fields = [
            "step",
            "layer",
            "filter_enabled_for_layer",
            "target_k",
            "privacy_candidate_k",
            "nonprivacy_cache_k",
            "removed_intersection_count",
            "removed_intersection_ratio",
            "final_selected_count",
            "cache_age",
            "whether_cache_updated",
            "privacy_topk_cache_overlap_count",
            "privacy_topk_cache_overlap_ratio",
            "mean_topk_cache_overlap_ratio",
            "fill_policy",
        ]
        if self.nonprivacy_filter_enabled:
            with open(
                self.nonprivacy_filter_metrics_path,
                "w",
                encoding="utf-8",
                newline="",
            ) as f:
                writer = csv.DictWriter(
                    f,
                    fieldnames=self._nonprivacy_filter_metric_fields,
                )
                writer.writeheader()

        print(f"TensorBoard logs: {tensorboard_dir}")
        print(f"  Run with: tensorboard --logdir {tensorboard_dir}")
        if self.nonprivacy_filter_enabled:
            print(f"Nonprivacy filter metrics CSV: {self.nonprivacy_filter_metrics_path}")
        if self.print_privacy_samples:
            print(
                "Privacy sample printing is enabled "
                f"(max per batch: {self.max_privacy_prints_per_batch})"
            )
        self._analyze_dataset()

    @staticmethod
    def _coalesce(value, fallback):
        return fallback if value is None else value

    @classmethod
    def _build_intervention_config(
        cls,
        gate_proj_intervention,
        up_proj_intervention,
        down_proj_intervention,
        gate_proj_scale_factor,
        up_proj_scale_factor,
        down_proj_scale_factor,
        gate_proj_noise_scale,
        up_proj_noise_scale,
        down_proj_noise_scale,
        fallback_mode,
        fallback_scale_factor,
        fallback_noise_scale,
    ):
        valid_modes = {"none", "zero", "scale", "noise"}
        targets = {
            "gate_proj": {
                "mode": cls._coalesce(gate_proj_intervention, fallback_mode),
                "scale_factor": cls._coalesce(gate_proj_scale_factor, fallback_scale_factor),
                "noise_scale": cls._coalesce(gate_proj_noise_scale, fallback_noise_scale),
            },
            "up_proj": {
                "mode": cls._coalesce(up_proj_intervention, fallback_mode),
                "scale_factor": cls._coalesce(up_proj_scale_factor, fallback_scale_factor),
                "noise_scale": cls._coalesce(up_proj_noise_scale, fallback_noise_scale),
            },
            "down_proj": {
                "mode": cls._coalesce(down_proj_intervention, fallback_mode),
                "scale_factor": cls._coalesce(down_proj_scale_factor, fallback_scale_factor),
                "noise_scale": cls._coalesce(down_proj_noise_scale, fallback_noise_scale),
            },
        }

        for target, settings in targets.items():
            settings["mode"] = str(settings["mode"]).lower()
            if settings["mode"] not in valid_modes:
                raise ValueError(
                    f"{target} intervention must be one of {sorted(valid_modes)}, "
                    f"got {settings['mode']!r}"
                )

            settings["scale_factor"] = float(settings["scale_factor"])
            if settings["scale_factor"] < 0:
                raise ValueError(
                    f"{target} scale_factor must be non-negative, "
                    f"got {settings['scale_factor']}"
                )

            settings["noise_scale"] = float(settings["noise_scale"])
            if settings["noise_scale"] < 0:
                raise ValueError(
                    f"{target} noise_scale must be non-negative, "
                    f"got {settings['noise_scale']}"
                )

        return targets

    @staticmethod
    def _normalize_layer_set(layers, name, num_layers):
        """Normalize optional layer selectors from config or CLI."""
        if layers is None:
            return None

        if isinstance(layers, str):
            text = layers.strip()
            if not text:
                return None
            parts = [
                part.strip()
                for part in text.replace(";", ",").split(",")
                if part.strip()
            ]
            values = []
            for part in parts:
                if "-" in part and not part.startswith("-"):
                    start_text, end_text = part.split("-", 1)
                    start = int(start_text)
                    end = int(end_text)
                    if end < start:
                        raise ValueError(f"{name} range {part!r} has end < start")
                    values.extend(range(start, end + 1))
                else:
                    values.append(int(part))
        else:
            values = [int(value) for value in layers]

        if not values:
            return None

        normalized = set(values)
        invalid = sorted(
            value
            for value in normalized
            if value < 0 or value >= num_layers
        )
        if invalid:
            raise ValueError(
                f"{name} contains invalid layer indices {invalid}; "
                f"valid range is [0, {num_layers - 1}]"
            )
        return normalized

    def _nonprivacy_topk_ratio_value(self):
        if self.nonprivacy_topk_ratio is None:
            return self.gradient_interference_topK
        return self.nonprivacy_topk_ratio

    @staticmethod
    def _topk_indices_from_scores(scores, top_k_ratio):
        if not torch.is_tensor(scores) or scores.numel() == 0:
            return torch.tensor([], dtype=torch.long)
        k = max(1, int(scores.shape[0] * top_k_ratio))
        k = min(k, scores.shape[0])
        indices = torch.topk(scores, k=k, largest=True).indices.detach().cpu().long()
        return torch.sort(indices).values

    def _target_k_for_layer(self, layer_idx):
        layer = self.model.causal_model.model.layers[layer_idx]
        intermediate_size = layer.mlp.down_proj.weight.shape[1]
        return max(1, int(intermediate_size * self.gradient_interference_topK))

    def _privacy_candidate_topk_ratio(self):
        if self.nonprivacy_filter_fill_policy == "shared_only":
            return self.gradient_interference_topK
        return min(
            1.0,
            self.gradient_interference_topK * self.privacy_candidate_multiplier,
        )

    def _validate_nonprivacy_cache_layers(self):
        cache_lengths = (
            len(self._nonprivacy_topn_cache),
            len(self._nonprivacy_score_cache),
            len(self._nonprivacy_cache_last_updated),
        )
        if any(length != self.num_ttts_layers for length in cache_lengths):
            raise RuntimeError(
                "Nonprivacy cache layer count does not match model layers: "
                f"cache_lengths={cache_lengths}, model_layers={self.num_ttts_layers}"
            )

    def _is_nonprivacy_filter_layer(self, layer_idx):
        if not self.nonprivacy_filter_enabled:
            return False
        if self.included_layers is not None and layer_idx not in self.included_layers:
            return False
        if self.excluded_layers is not None and layer_idx in self.excluded_layers:
            return False
        return True

    @staticmethod
    def _build_nonprivacy_mask(batch):
        token_labels = batch["token_labels"]
        valid_mask = (
            (batch["attention_mask"] > 0)
            & (batch["labels"] != -100)
            & (token_labels >= 0)
        )
        return ((token_labels != 1) & valid_mask).float()

    def _should_update_nonprivacy_cache(self, global_step):
        return (
            self.nonprivacy_filter_enabled
            and global_step % self.nonprivacy_update_interval == 0
        )

    def _cache_age(self, layer_idx, global_step):
        last_updated = self._nonprivacy_cache_last_updated[layer_idx]
        if last_updated is None:
            return -1
        return int(global_step - last_updated)

    def _warn_cache_fallback_once(self, global_step):
        if self._last_cache_fallback_warning_step == global_step:
            return
        self._last_cache_fallback_warning_step = global_step
        print(
            "  [TTTS-NEW warning] Nonprivacy cache is not initialized for one "
            "or more filtered layers; falling back to original privacy topK "
            f"at step {global_step}."
        )

    def _update_nonprivacy_cache(self, logits, batch, nonprivacy_mask, global_step):
        self._validate_nonprivacy_cache_layers()
        if nonprivacy_mask.sum().item() <= 0:
            print(
                "  [TTTS-NEW warning] Skipping nonprivacy cache update because "
                f"the nonprivacy token mask is empty at step {global_step}."
            )
            return False, set()

        topk_ratio = self._nonprivacy_topk_ratio_value()
        _, score_by_layer = self.model.compute_step2_neuron_trace(
            logits=logits,
            input_ids=batch["input_ids"],
            selected_mask=nonprivacy_mask,
            attention_mask=batch["attention_mask"],
            top_k_ratio=topk_ratio,
            selection_strategy="topk",
            sort_indices=False,
            return_scores=True,
        )

        if len(score_by_layer) != self.num_ttts_layers:
            raise RuntimeError(
                "Nonprivacy score layer count does not match model layers: "
                f"scores={len(score_by_layer)}, model_layers={self.num_ttts_layers}"
            )

        updated_layers = set()
        momentum = self.nonprivacy_cache_momentum
        for layer_idx, scores in enumerate(score_by_layer):
            if not torch.is_tensor(scores) or scores.numel() == 0:
                continue

            scores = scores.detach().cpu().float()
            previous_scores = self._nonprivacy_score_cache[layer_idx]
            if (
                momentum > 0
                and torch.is_tensor(previous_scores)
                and previous_scores.shape == scores.shape
            ):
                scores = previous_scores * momentum + scores * (1.0 - momentum)

            self._nonprivacy_score_cache[layer_idx] = scores
            self._nonprivacy_topn_cache[layer_idx] = self._topk_indices_from_scores(
                scores,
                topk_ratio,
            )
            self._nonprivacy_cache_last_updated[layer_idx] = int(global_step)
            updated_layers.add(layer_idx)

        if not updated_layers:
            print(
                "  [TTTS-NEW warning] Nonprivacy cache update produced no valid "
                f"layer scores at step {global_step}; keeping the previous cache."
            )
            return False, set()

        print(
            "  TTTS-NEW nonprivacy cache updated: "
            f"{len(updated_layers)}/{self.num_ttts_layers} layers, "
            f"topk_ratio={topk_ratio:.4f}, momentum={momentum:.2f}"
        )
        return True, updated_layers

    @staticmethod
    def _topk_from_ranked_candidates(ranked_candidates, target_k):
        if not torch.is_tensor(ranked_candidates) or ranked_candidates.numel() == 0:
            return torch.tensor([], dtype=torch.long)
        selected = ranked_candidates.detach().cpu().long()[:target_k]
        if selected.numel() == 0:
            return selected
        return torch.sort(torch.unique(selected)).values

    def _select_with_nonprivacy_filter(
        self,
        privacy_candidates_by_layer,
        global_step,
        cache_updated_layers,
    ):
        self._validate_nonprivacy_cache_layers()

        selected_by_layer = []
        metrics = []
        for layer_idx in range(self.num_ttts_layers):
            if layer_idx < len(privacy_candidates_by_layer):
                candidates = privacy_candidates_by_layer[layer_idx]
            else:
                candidates = torch.tensor([], dtype=torch.long)
            if not torch.is_tensor(candidates):
                candidates = torch.tensor(candidates, dtype=torch.long)
            candidates = candidates.detach().cpu().long()

            target_k = self._target_k_for_layer(layer_idx)
            candidate_k = int(candidates.numel())
            filter_enabled_for_layer = self._is_nonprivacy_filter_layer(layer_idx)
            cache = self._nonprivacy_topn_cache[layer_idx]
            cache_k = int(cache.numel()) if torch.is_tensor(cache) else 0
            cache_set = set(int(value) for value in cache.tolist()) if cache_k > 0 else set()
            privacy_topk = candidates[:target_k]
            privacy_topk_set = set(int(value) for value in privacy_topk.tolist())
            topk_overlap_count = len(privacy_topk_set & cache_set)

            removed_intersection_count = 0
            selected_values = []
            if not filter_enabled_for_layer or cache_k == 0:
                if filter_enabled_for_layer and cache_k == 0:
                    self._warn_cache_fallback_once(global_step)
                selected_tensor = self._topk_from_ranked_candidates(candidates, target_k)
            elif self.nonprivacy_filter_fill_policy == "shared_only":
                for neuron_idx in privacy_topk.tolist():
                    neuron_idx = int(neuron_idx)
                    if neuron_idx in cache_set and neuron_idx not in selected_values:
                        selected_values.append(neuron_idx)
                    if len(selected_values) == target_k:
                        break
                selected_tensor = torch.tensor(selected_values, dtype=torch.long)
                if selected_tensor.numel() > 0:
                    selected_tensor = torch.sort(selected_tensor).values
            else:
                candidate_values = [int(value) for value in candidates.tolist()]
                removed_intersection_count = len(set(candidate_values) & cache_set)
                selected_set = set()
                for neuron_idx in candidate_values:
                    if neuron_idx in cache_set:
                        continue
                    selected_values.append(neuron_idx)
                    selected_set.add(neuron_idx)
                    if len(selected_values) == target_k:
                        break

                if len(selected_values) < target_k:
                    for neuron_idx in candidate_values:
                        if neuron_idx in selected_set:
                            continue
                        selected_values.append(neuron_idx)
                        selected_set.add(neuron_idx)
                        if len(selected_values) == target_k:
                            break

                selected_tensor = torch.tensor(selected_values, dtype=torch.long)
                if selected_tensor.numel() > 0:
                    selected_tensor = torch.sort(selected_tensor).values

            selected_by_layer.append(selected_tensor)
            metrics.append(
                {
                    "step": int(global_step),
                    "layer": int(layer_idx),
                    "filter_enabled_for_layer": int(filter_enabled_for_layer),
                    "target_k": int(target_k),
                    "privacy_candidate_k": int(candidate_k),
                    "nonprivacy_cache_k": int(cache_k),
                    "removed_intersection_count": int(removed_intersection_count),
                    "removed_intersection_ratio": (
                        float(removed_intersection_count) / candidate_k
                        if candidate_k > 0 else 0.0
                    ),
                    "final_selected_count": int(selected_tensor.numel()),
                    "cache_age": int(self._cache_age(layer_idx, global_step)),
                    "whether_cache_updated": int(layer_idx in cache_updated_layers),
                    "privacy_topk_cache_overlap_count": int(topk_overlap_count),
                    "privacy_topk_cache_overlap_ratio": (
                        float(topk_overlap_count) / target_k if target_k > 0 else 0.0
                    ),
                    "mean_topk_cache_overlap_ratio": 0.0,
                    "fill_policy": self.nonprivacy_filter_fill_policy,
                }
            )

        active_metrics = [
            row for row in metrics if row["filter_enabled_for_layer"]
        ]
        if active_metrics:
            mean_overlap = sum(
                row["privacy_topk_cache_overlap_ratio"]
                for row in active_metrics
            ) / len(active_metrics)
        else:
            mean_overlap = 0.0
        for row in metrics:
            row["mean_topk_cache_overlap_ratio"] = mean_overlap

        total_selected = sum(int(indices.numel()) for indices in selected_by_layer)
        if total_selected <= 0:
            self._consecutive_empty_filtered_steps += 1
            if self._consecutive_empty_filtered_steps >= 3:
                print(
                    "  [TTTS-NEW warning] Filtered selection has been empty for "
                    f"{self._consecutive_empty_filtered_steps} consecutive steps."
                )
        else:
            self._consecutive_empty_filtered_steps = 0

        self._record_nonprivacy_filter_metrics(metrics, global_step)
        return selected_by_layer

    def _record_nonprivacy_filter_metrics(self, metrics, global_step):
        if not self.nonprivacy_filter_enabled or not metrics:
            return

        with open(
            self.nonprivacy_filter_metrics_path,
            "a",
            encoding="utf-8",
            newline="",
        ) as f:
            writer = csv.DictWriter(
                f,
                fieldnames=self._nonprivacy_filter_metric_fields,
            )
            writer.writerows(metrics)

        active_metrics = [
            row for row in metrics if row["filter_enabled_for_layer"]
        ]
        if not active_metrics:
            return

        mean_overlap = active_metrics[0]["mean_topk_cache_overlap_ratio"]
        mean_removed_ratio = sum(
            row["removed_intersection_ratio"] for row in active_metrics
        ) / len(active_metrics)
        mean_final_selected = sum(
            row["final_selected_count"] for row in active_metrics
        ) / len(active_metrics)

        self.writer.add_scalar(
            "TTTS/NonPrivacyFilter/MeanTopKCacheOverlapRatio",
            mean_overlap,
            global_step,
        )
        self.writer.add_scalar(
            "TTTS/NonPrivacyFilter/MeanRemovedIntersectionRatio",
            mean_removed_ratio,
            global_step,
        )
        self.writer.add_scalar(
            "TTTS/NonPrivacyFilter/MeanFinalSelectedCount",
            mean_final_selected,
            global_step,
        )
        for row in active_metrics:
            layer = row["layer"]
            self.writer.add_scalar(
                f"TTTS/NonPrivacyFilter/layer_{layer}/RemovedIntersectionRatio",
                row["removed_intersection_ratio"],
                global_step,
            )
            self.writer.add_scalar(
                f"TTTS/NonPrivacyFilter/layer_{layer}/FinalSelectedCount",
                row["final_selected_count"],
                global_step,
            )
            self.writer.add_scalar(
                f"TTTS/NonPrivacyFilter/layer_{layer}/CacheAge",
                row["cache_age"],
                global_step,
            )
            self.writer.add_scalar(
                f"TTTS/NonPrivacyFilter/layer_{layer}/TopKCacheOverlapRatio",
                row["privacy_topk_cache_overlap_ratio"],
                global_step,
            )

    @staticmethod
    def _extract_contiguous_spans(indices):
        if not indices:
            return []

        spans = []
        start = indices[0]
        end = indices[0]
        for idx in indices[1:]:
            if idx == end + 1:
                end = idx
            else:
                spans.append((start, end))
                start = idx
                end = idx
        spans.append((start, end))
        return spans

    def _decode_with_privacy_markers(self, token_ids, privacy_indices):
        """Decode one sequence and wrap privacy spans with [PRIV]...[/PRIV]."""
        privacy_set = set(privacy_indices)
        parts = []
        cursor = 0
        for start, end in self._extract_contiguous_spans(sorted(privacy_set)):
            if cursor < start:
                normal_text = self.tokenizer.decode(
                    token_ids[cursor:start],
                    skip_special_tokens=False,
                    clean_up_tokenization_spaces=False,
                )
                if normal_text:
                    parts.append(normal_text)

            priv_text = self.tokenizer.decode(
                token_ids[start : end + 1],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if priv_text:
                parts.append(f"[PRIV]{priv_text}[/PRIV]")
            cursor = end + 1

        if cursor < len(token_ids):
            tail_text = self.tokenizer.decode(
                token_ids[cursor:],
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
            if tail_text:
                parts.append(tail_text)

        return "".join(parts)

    def _log_privacy_samples(self, batch, phone_mask, batch_idx, global_step):
        """Print privacy-labeled samples in a human-readable format."""
        if not self.print_privacy_samples:
            return

        input_ids = batch["input_ids"].detach().cpu()
        attention_mask = batch["attention_mask"].detach().cpu()
        phone_mask_cpu = phone_mask.detach().cpu()

        printed = 0
        for sample_idx in range(input_ids.size(0)):
            valid_positions = attention_mask[sample_idx].nonzero(as_tuple=False).flatten().tolist()
            if not valid_positions:
                continue

            valid_set = set(valid_positions)
            privacy_positions = (
                (phone_mask_cpu[sample_idx] > 0.5).nonzero(as_tuple=False).flatten().tolist()
            )
            privacy_positions = [pos for pos in privacy_positions if pos in valid_set]
            if not privacy_positions:
                continue

            valid_token_ids = input_ids[sample_idx, valid_positions].tolist()
            position_to_valid_idx = {pos: i for i, pos in enumerate(valid_positions)}
            privacy_valid_indices = [position_to_valid_idx[pos] for pos in privacy_positions]

            marked_text = self._decode_with_privacy_markers(valid_token_ids, privacy_valid_indices)
            privacy_token_texts = self.tokenizer.convert_ids_to_tokens(
                [valid_token_ids[idx] for idx in privacy_valid_indices]
            )

            print(
                "[PrivacySample] "
                f"step={global_step} "
                f"batch={batch_idx} "
                f"sample={sample_idx} "
                f"privacy_token_count={len(privacy_valid_indices)} "
                f"privacy_tokens={privacy_token_texts}"
            )
            print(f"[PrivacySampleText] {marked_text}")

            printed += 1
            if (
                self.max_privacy_prints_per_batch is not None
                and printed >= self.max_privacy_prints_per_batch
            ):
                break

    def _analyze_dataset(self):
        """Print basic token statistics for the TTTS training dataset."""
        total_tokens = 0
        privacy_tokens = 0

        for item in self.train_dataset:
            labels = item["token_labels"]
            valid_mask = labels != -100
            total_tokens += valid_mask.sum().item()
            privacy_tokens += (labels == 1).sum().item()

        privacy_ratio = privacy_tokens / total_tokens if total_tokens > 0 else 0.0
        print("\nDataset statistics:")
        print(f"  Train samples: {len(self.train_dataset)}")
        print(f"  Val samples: {len(self.val_dataset)}")
        print(f"  Valid tokens: {total_tokens:,}")
        print(f"  Privacy tokens: {privacy_tokens:,}")
        print(f"  Privacy token ratio: {privacy_ratio:.4%}")

    def _create_dataloader(self, dataset, shuffle=True):
        """Create a dataloader that also builds standard causal-LM labels."""

        def collate_fn(batch):
            input_ids = torch.stack([item["input_ids"] for item in batch])
            attention_mask = torch.stack([item["attention_mask"] for item in batch])
            token_labels = torch.stack([item["token_labels"] for item in batch])

            labels = input_ids.clone()
            labels[attention_mask == 0] = -100

            return {
                "input_ids": input_ids,
                "attention_mask": attention_mask,
                "token_labels": token_labels,
                "labels": labels,
            }

        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            collate_fn=collate_fn,
        )

    def _disable_causal_gradient_checkpointing(self):
        if hasattr(self.model.causal_model, "gradient_checkpointing_disable"):
            self.model.causal_model.gradient_checkpointing_disable()
        self.model.causal_model.config.use_cache = True

    def _prepare_causal_model_for_trace(self):
        """
        Disable checkpointing so the hooked down_proj inputs stay connected.

        TTTS computes autograd gradients with respect to cached FFN intermediate
        activations. Gradient checkpointing would recompute these tensors during
        backward and can make the cached references unusable for this trace.
        """
        self._disable_causal_gradient_checkpointing()
        self.model.causal_model.config.use_cache = False

    def evaluate_causal_model(self, dataloader):
        """Return validation loss and perplexity for the causal LM."""
        was_training = self.model.training
        self.model.eval()
        val_loss_sum = 0.0
        val_token_count = 0
        val_batches = 0

        try:
            with torch.no_grad():
                for batch in tqdm(dataloader, desc="Validation", leave=False):
                    batch = {key: value.to(self.device) for key, value in batch.items()}
                    outputs = self.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],
                    )

                    if outputs.loss is None or torch.isnan(outputs.loss) or torch.isinf(outputs.loss):
                        continue

                    # HF causal LM loss is averaged over shifted valid labels.
                    # Weighting by token count avoids bias from short or final batches.
                    valid_tokens = (batch["labels"][:, 1:] != -100).sum().item()
                    if valid_tokens <= 0:
                        continue

                    val_loss_sum += outputs.loss.item() * valid_tokens
                    val_token_count += valid_tokens
                    val_batches += 1
        finally:
            if was_training:
                self.model.train()
            else:
                self.model.eval()

        avg_val_loss = val_loss_sum / val_token_count if val_token_count > 0 else float("inf")
        perplexity = torch.exp(torch.tensor(avg_val_loss)).item()
        return avg_val_loss, perplexity

    def _create_train_val_loaders(self):
        """Create train loader and a small validation subset for periodic checks."""
        if len(self.train_dataset) == 0:
            raise ValueError("train_dataset is empty")
        if len(self.val_dataset) == 0:
            raise ValueError("val_dataset is empty")

        train_loader = self._create_dataloader(self.train_dataset, shuffle=True)

        val_size = max(1, int(len(self.val_dataset) * self.val_fraction))
        generator = torch.Generator()
        generator.manual_seed(self.val_subset_seed)
        val_indices = torch.randperm(
            len(self.val_dataset),
            generator=generator,
        )[:val_size].tolist()
        val_subset = Subset(self.val_dataset, val_indices)
        val_loader = self._create_dataloader(val_subset, shuffle=False)

        print("\nTTTS data:")
        print(f"  LM train dataset: {len(self.train_dataset)}")
        print(f"  LM val dataset: {len(val_subset)}/{len(self.val_dataset)}")
        print(f"  LM val subset seed: {self.val_subset_seed}")
        print(f"  TTTS intervention active: {self.has_any_intervention}")
        if self.neuron_selection_strategy == "random":
            print(f"  Random localization seed: {self.random_selection_seed}")
        print("  Privacy mask source: batch token_labels")
        if self.nonprivacy_filter_enabled:
            included = (
                "all"
                if self.included_layers is None
                else sorted(self.included_layers)
            )
            excluded = (
                "none"
                if self.excluded_layers is None
                else sorted(self.excluded_layers)
            )
            print("  TTTS-NEW nonprivacy filtering: enabled")
            print(f"  Nonprivacy cache update interval: {self.nonprivacy_update_interval}")
            print(f"  Nonprivacy topK ratio: {self._nonprivacy_topk_ratio_value()}")
            print(f"  Privacy candidate multiplier: {self.privacy_candidate_multiplier}")
            print(f"  Nonprivacy cache momentum: {self.nonprivacy_cache_momentum}")
            print(f"  Nonprivacy fill policy: {self.nonprivacy_filter_fill_policy}")
            print(f"  Included layers: {included}")
            print(f"  Excluded layers: {excluded}")
        return train_loader, val_loader

    def _setup_optimizer(self, train_loader):
        optimizer = torch.optim.AdamW(
            self.model.causal_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            eps=self.eps,
        )

        steps_per_epoch = max(1, len(train_loader))
        total_training_steps = max(1, steps_per_epoch * self.num_epochs)
        warmup_reference_epochs = (
            self.num_epochs
            if self.warmup_reference_epochs is None
            else self.warmup_reference_epochs
        )
        warmup_reference_steps = max(1, int(steps_per_epoch * warmup_reference_epochs))
        warmup_steps = min(
            warmup_reference_steps,
            int(warmup_reference_steps * self.step2_warmup_ratio),
        )

        scheduler = get_constant_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
        )
        print("\nTTTS optimizer setup:")
        print("  Scheduler: constant with warmup")
        print(f"  Total training steps: {total_training_steps}")
        print(f"  Warmup reference epochs: {warmup_reference_epochs}")
        print(f"  Warmup reference steps: {warmup_reference_steps}")
        print(f"  Warmup steps: {warmup_steps}")
        return optimizer, scheduler

    def _random_neuron_trace(self):
        """Select a same-budget random FFN intermediate-channel set per layer."""
        neuron_indices_by_layer = []
        for layer in self.model.causal_model.model.layers:
            intermediate_size = layer.mlp.down_proj.weight.shape[1]
            k = max(1, int(intermediate_size * self.gradient_interference_topK))
            randperm_kwargs = {}
            if self.random_selection_generator is not None:
                randperm_kwargs["generator"] = self.random_selection_generator
            indices = torch.randperm(intermediate_size, **randperm_kwargs)[:k].long()
            neuron_indices_by_layer.append(torch.sort(indices).values)
        return neuron_indices_by_layer

    @staticmethod
    def _clear_optimizer_state_for_indices(optimizer, param, neuron_indices, axis):
        """Clear AdamW moment buffers for selected rows or columns."""
        if optimizer is None:
            return

        state = optimizer.state.get(param)
        if not state:
            return

        with torch.no_grad():
            for state_name in ("exp_avg", "exp_avg_sq", "max_exp_avg_sq"):
                state_tensor = state.get(state_name)
                if torch.is_tensor(state_tensor) and state_tensor.shape == param.shape:
                    if axis == 0:
                        state_tensor[neuron_indices, :] = 0
                    elif axis == 1:
                        state_tensor[:, neuron_indices] = 0
                    else:
                        raise ValueError(f"axis must be 0 or 1, got {axis}")

    @staticmethod
    def _save_selected_slice(param, neuron_indices, axis):
        if axis == 0:
            return param[neuron_indices, :].detach().clone()
        if axis == 1:
            return param[:, neuron_indices].detach().clone()
        raise ValueError(f"axis must be 0 or 1, got {axis}")

    @staticmethod
    def _restore_selected_slice(param, neuron_indices, axis, saved_values):
        if axis == 0:
            param[neuron_indices, :] = saved_values
        elif axis == 1:
            param[:, neuron_indices] = saved_values
        else:
            raise ValueError(f"axis must be 0 or 1, got {axis}")

    def _target_has_intervention(self, target_name):
        return self.intervention_config[target_name]["mode"] != "none"

    @staticmethod
    def _selected_grad_slice(grad, neuron_indices, axis):
        if axis == 0:
            return grad[neuron_indices, :]
        if axis == 1:
            return grad[:, neuron_indices]
        raise ValueError(f"axis must be 0 or 1, got {axis}")

    def _noise_for_slice(self, selected_grad, noise_scale):
        if self.noise_mode == "absolute":
            noise_std = selected_grad.new_tensor(noise_scale)
        else:
            reference = selected_grad.detach().float()
            noise_std = reference.std(unbiased=False).clamp_min(1e-12) * float(noise_scale)
            noise_std = noise_std.to(dtype=selected_grad.dtype, device=selected_grad.device)
        return torch.randn_like(selected_grad) * noise_std

    def _apply_gradient_interference_to_slice(self, target_name, grad, neuron_indices, axis):
        """Apply per-target none/zero/scale/noise to selected gradient rows or columns."""
        if grad is None:
            return False

        settings = self.intervention_config[target_name]
        mode = settings["mode"]
        if mode == "none":
            return False

        selected_grad = self._selected_grad_slice(grad, neuron_indices, axis)
        if mode == "zero":
            updated_grad = torch.zeros_like(selected_grad)
        elif mode == "scale":
            updated_grad = selected_grad * settings["scale_factor"]
        elif mode == "noise":
            updated_grad = selected_grad + self._noise_for_slice(
                selected_grad=selected_grad,
                noise_scale=settings["noise_scale"],
            )
        else:
            raise ValueError(f"Unsupported intervention mode for {target_name}: {mode!r}")

        if axis == 0:
            grad[neuron_indices, :] = updated_grad
        elif axis == 1:
            grad[:, neuron_indices] = updated_grad
        else:
            raise ValueError(f"axis must be 0 or 1, got {axis}")

        return True

    @staticmethod
    def _restore_selected_slices(restore_slices):
        """Restore selected MLP channel slices after optimizer.step()."""
        if not restore_slices:
            return

        with torch.no_grad():
            for param, neuron_indices, axis, saved_values in restore_slices:
                TTTSTrainer._restore_selected_slice(
                    param=param,
                    neuron_indices=neuron_indices,
                    axis=axis,
                    saved_values=saved_values,
                )

    def apply_gradient_interference(self, neuron_indices_by_layer, optimizer=None):
        """
        Apply TTTS intervention to selected FFN intermediate channels.

        For Qwen gated MLP, one channel maps to gate/up rows and a down column:
        gate_proj.weight[j, :], up_proj.weight[j, :], down_proj.weight[:, j].
        """
        total_interfered_neurons = 0
        total_interfered_slices = 0
        restore_slices = []

        for layer_idx, layer in enumerate(self.model.causal_model.model.layers):
            if layer_idx >= len(neuron_indices_by_layer):
                continue

            neuron_indices = neuron_indices_by_layer[layer_idx]
            if len(neuron_indices) == 0:
                continue

            gate_proj = layer.mlp.gate_proj
            up_proj = layer.mlp.up_proj
            down_proj = layer.mlp.down_proj

            intermediate_size = min(
                gate_proj.weight.shape[0],
                up_proj.weight.shape[0],
                down_proj.weight.shape[1],
            )
            neuron_indices = neuron_indices.detach().cpu().long()
            valid_mask = (neuron_indices >= 0) & (neuron_indices < intermediate_size)
            neuron_indices = neuron_indices[valid_mask]
            if len(neuron_indices) == 0:
                continue

            neuron_indices = torch.unique(neuron_indices).to(down_proj.weight.device)
            channel_targets = [
                ("gate_proj", gate_proj.weight, gate_proj.weight.grad, 0),
                ("up_proj", up_proj.weight, up_proj.weight.grad, 0),
                ("down_proj", down_proj.weight, down_proj.weight.grad, 1),
            ]
            active_channel_targets = [
                target
                for target in channel_targets
                if self._target_has_intervention(target[0])
            ]
            if not active_channel_targets:
                continue

            with torch.no_grad():
                if self.selected_column_update_policy == "restore":
                    for _, param, _, axis in active_channel_targets:
                        restore_slices.append(
                            (
                                param,
                                neuron_indices.detach().clone(),
                                axis,
                                self._save_selected_slice(param, neuron_indices, axis),
                            )
                        )

                interfered_this_layer = False
                for target_name, param, grad, axis in active_channel_targets:
                    del param
                    if self._apply_gradient_interference_to_slice(
                        target_name=target_name,
                        grad=grad,
                        neuron_indices=neuron_indices,
                        axis=axis,
                    ):
                        total_interfered_slices += 1
                        interfered_this_layer = True

                if self.selected_column_update_policy in {
                    "clear_optimizer_state",
                    "restore"
                }:
                    for _, param, _, axis in active_channel_targets:
                        self._clear_optimizer_state_for_indices(
                            optimizer=optimizer,
                            param=param,
                            neuron_indices=neuron_indices,
                            axis=axis,
                        )

                if interfered_this_layer:
                    total_interfered_neurons += len(neuron_indices)

        if total_interfered_neurons > 0:
            print(
                f"  TTTS {self.neuron_selection_strategy} ({self.intervention_summary}): "
                f"{total_interfered_neurons} FFN channels, "
                f"{total_interfered_slices} gradient slices, "
                f"noise_mode={self.noise_mode}, "
                f"update_policy={self.selected_column_update_policy}"
            )

        return restore_slices

    def _train_one_epoch(
        self,
        train_loader,
        val_loader,
        global_step,
        best_val_loss,
        global_patience_counter,
        optimizer,
        scheduler,
        epoch_idx,
    ):
        """Train one full pass over the TTTS training loader."""
        self._prepare_causal_model_for_trace()
        self.model.train()

        loss_total = 0.0
        valid_batches = 0
        injection_count = 0
        local_step = 0

        epoch_best_val_loss = float("inf")
        epoch_best_val_perplexity = float("inf")
        epoch_patience_counter = 0
        epoch_had_global_improvement = False
        validation_checks = 0

        eval_interval = max(1, len(train_loader) // self.step2_evals_per_round)
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(tqdm(train_loader, desc="TTTS Training")):
            batch = {key: value.to(self.device) for key, value in batch.items()}
            phone_mask = (batch["token_labels"] == 1).float()
            phone_mask = phone_mask * batch["attention_mask"].float()
            has_privacy_tokens = phone_mask.sum().item() > 0
            nonprivacy_mask = None
            has_nonprivacy_tokens = False
            should_update_nonprivacy_cache = False
            if self.nonprivacy_filter_enabled:
                nonprivacy_mask = self._build_nonprivacy_mask(batch)
                has_nonprivacy_tokens = nonprivacy_mask.sum().item() > 0
                should_update_nonprivacy_cache = self._should_update_nonprivacy_cache(
                    global_step
                )

            # Score-based localization needs hooks because it scores down_proj inputs.
            # Random control uses the same budget but skips attribution entirely.
            trace_requires_hooks = (
                self.has_any_intervention
                and (
                    (
                        has_privacy_tokens
                        and self.neuron_selection_strategy in {"topk", "low_score"}
                    )
                    or (
                        should_update_nonprivacy_cache
                        and has_nonprivacy_tokens
                    )
                )
            )
            if trace_requires_hooks:
                self.model.start_step2_neuron_trace()

            try:
                outputs = self.model.forward_step2(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                loss = outputs.loss

                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue

                neuron_trace = None
                cache_updated_layers = set()
                if has_privacy_tokens and self.has_any_intervention:
                    if self.print_privacy_samples:
                        self._log_privacy_samples(batch, phone_mask, batch_idx, global_step)

                    if (
                        self.nonprivacy_filter_enabled
                        and should_update_nonprivacy_cache
                        and nonprivacy_mask is not None
                    ):
                        _, cache_updated_layers = self._update_nonprivacy_cache(
                            logits=outputs.logits,
                            batch=batch,
                            nonprivacy_mask=nonprivacy_mask,
                            global_step=global_step,
                        )

                    if self.neuron_selection_strategy == "random":
                        neuron_trace = self._random_neuron_trace()
                    elif self.nonprivacy_filter_enabled:
                        # TTTS-NEW first asks for a larger privacy-ranked pool,
                        # then removes cached nonprivacy channels layer by layer.
                        privacy_candidates = self.model.compute_step2_neuron_trace(
                            logits=outputs.logits,
                            input_ids=batch["input_ids"],
                            selected_mask=phone_mask,
                            attention_mask=batch["attention_mask"],
                            top_k_ratio=self._privacy_candidate_topk_ratio(),
                            selection_strategy="topk",
                            sort_indices=False,
                        )
                        neuron_trace = self._select_with_nonprivacy_filter(
                            privacy_candidates,
                            global_step=global_step,
                            cache_updated_layers=cache_updated_layers,
                        )
                    else:
                        # Privacy objective: teacher-forced logits at annotated private-token positions.
                        neuron_trace = self.model.compute_step2_neuron_trace(
                            logits=outputs.logits,
                            input_ids=batch["input_ids"],
                            selected_mask=phone_mask,
                            attention_mask=batch["attention_mask"],
                            top_k_ratio=self.gradient_interference_topK,
                            selection_strategy=self.neuron_selection_strategy,
                        )
                elif (
                    self.has_any_intervention
                    and self.nonprivacy_filter_enabled
                    and should_update_nonprivacy_cache
                    and nonprivacy_mask is not None
                ):
                    self._update_nonprivacy_cache(
                        logits=outputs.logits,
                        batch=batch,
                        nonprivacy_mask=nonprivacy_mask,
                        global_step=global_step,
                    )

                loss.backward()
            finally:
                if trace_requires_hooks:
                    self.model.clear_step2_neuron_trace()

            # Clip first, then suppress selected MLP channel slices. This prevents
            # clipping from redistributing scale after TTTS modifies them.
            torch.nn.utils.clip_grad_norm_(
                self.model.causal_model.parameters(),
                self.max_grad_norm,
            )

            restore_slices = []
            if neuron_trace is not None:
                restore_slices = self.apply_gradient_interference(
                    neuron_trace,
                    optimizer=optimizer,
                )
                injection_count += 1

            optimizer.step()
            # `restore` makes selected channel slices strictly unchanged for this step,
            # covering current gradients, AdamW momentum, and weight decay.
            self._restore_selected_slices(restore_slices)
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            local_step += 1
            loss_total += loss.item()
            valid_batches += 1

            current_lr = scheduler.get_last_lr()[0]
            self.writer.add_scalar("TTTS/Train/Loss", loss.item(), global_step)
            self.writer.add_scalar("TTTS/Train/LearningRate", current_lr, global_step)
            self.writer.add_scalar(
                "TTTS/Train/Injection_Ratio",
                injection_count / (batch_idx + 1),
                global_step,
            )

            if local_step > 0 and local_step % eval_interval == 0:
                val_loss, val_perplexity = self.evaluate_causal_model(val_loader)
                validation_checks += 1
                train_loss_so_far = loss_total / valid_batches if valid_batches > 0 else float("inf")

                self.writer.add_scalar("TTTS/Val/Loss", val_loss, global_step)
                self.writer.add_scalar("TTTS/Val/Perplexity", val_perplexity, global_step)
                self.writer.add_scalar("TTTS/Train/Total/train_loss", train_loss_so_far, global_step)

                gap = val_loss - train_loss_so_far
                epoch_improved = val_loss < (epoch_best_val_loss - self.step2_min_delta)
                global_improved = val_loss < (best_val_loss - self.step2_min_delta)

                if epoch_improved:
                    epoch_best_val_loss = val_loss
                    epoch_best_val_perplexity = val_perplexity
                    epoch_patience_counter = 0
                elif self.step2_use_early_stop and gap > 0.1:
                    epoch_patience_counter += 1

                if global_improved:
                    epoch_had_global_improvement = True
                    global_patience_counter = 0

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    best_dir = os.path.join(self.output_dir, "best_model")
                    os.makedirs(best_dir, exist_ok=True)
                    self.model.causal_model.save_pretrained(best_dir)
                    self.tokenizer.save_pretrained(best_dir)
                    print("=" * 80)
                    print("best_val_loss:", best_val_loss)
                    print("best_model saved:", best_dir)

                print(
                    f"  Step {global_step}: "
                    f"val_loss={val_loss:.4f}, "
                    f"ppl={val_perplexity:.4f}, "
                    f"best_val_loss={best_val_loss:.4f}, "
                    f"epoch_improved={epoch_improved}, "
                    f"global_improved={global_improved}, "
                    f"epoch_patience={epoch_patience_counter}/{self.step2_round_patience}, "
                    f"gap={gap:.4f}"
                )

                if self.step2_use_early_stop and epoch_patience_counter >= self.step2_round_patience:
                    print(
                        f"  Epoch early stop triggered at epoch {epoch_idx + 1}: "
                        f"min_delta={self.step2_min_delta}, "
                        f"epoch_patience={self.step2_round_patience}, "
                        f"best_epoch_val_loss={epoch_best_val_loss:.4f}, "
                        f"best_epoch_ppl={epoch_best_val_perplexity:.4f}"
                    )
                    break

            if batch_idx % 10 == 0:
                current_lr = scheduler.get_last_lr()[0]
                injection_ratio = injection_count / (batch_idx + 1)
                print(
                    f"Batch {batch_idx}: "
                    f"loss={loss.item():.4f}, "
                    f"injection_ratio={injection_ratio:.2%}, "
                    f"lr={current_lr:.2e}"
                )

        # Global patience is counted per epoch with no sufficient global val improvement.
        # This avoids resetting global early stop just because each new epoch has a fresh local best.
        if (
            self.step2_use_early_stop
            and validation_checks > 0
            and not epoch_had_global_improvement
        ):
            global_patience_counter += 1

        avg_loss = loss_total / valid_batches if valid_batches > 0 else float("inf")
        injection_ratio = injection_count / valid_batches if valid_batches > 0 else 0.0

        self.writer.add_scalar("TTTS/Epoch/Avg_Loss", avg_loss, epoch_idx)
        self.writer.add_scalar("TTTS/Epoch/Injection_Ratio", injection_ratio, epoch_idx)

        return (
            global_step,
            global_patience_counter,
            best_val_loss,
            optimizer,
            scheduler,
            avg_loss,
        )

    def _save_epoch_checkpoint(self, epoch_idx, avg_loss):
        checkpoint_dir = os.path.join(self.output_dir, f"epoch_{epoch_idx + 1}")
        os.makedirs(checkpoint_dir, exist_ok=True)

        self.model.causal_model.save_pretrained(checkpoint_dir)
        self.tokenizer.save_pretrained(checkpoint_dir)

        log = {
            "epoch": epoch_idx + 1,
            "num_epochs": self.num_epochs,
            "warmup_reference_epochs": self.warmup_reference_epochs,
            "mask_source": "token_labels",
            "neuron_selection_strategy": self.neuron_selection_strategy,
            "random_selection_seed": self.random_selection_seed,
            "intervention_config": self.intervention_config,
            "noise_mode": self.noise_mode,
            "selected_column_update_policy": self.selected_column_update_policy,
            "nonprivacy_filter_enabled": self.nonprivacy_filter_enabled,
            "nonprivacy_update_interval": self.nonprivacy_update_interval,
            "nonprivacy_topk_ratio": self.nonprivacy_topk_ratio,
            "privacy_candidate_multiplier": self.privacy_candidate_multiplier,
            "nonprivacy_cache_momentum": self.nonprivacy_cache_momentum,
            "nonprivacy_filter_fill_policy": self.nonprivacy_filter_fill_policy,
            "nonprivacy_filter_per_layer": self.nonprivacy_filter_per_layer,
            "included_layers": (
                None if self.included_layers is None else sorted(self.included_layers)
            ),
            "excluded_layers": (
                None if self.excluded_layers is None else sorted(self.excluded_layers)
            ),
            "causal_loss": avg_loss,
        }
        with open(os.path.join(checkpoint_dir, "training_log.json"), "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)

    def train(self):
        """Run label-guided TTTS causal-LM training."""
        print("\n" + "=" * 80)
        print(f"Starting TTTS training ({self.num_epochs} epochs)")
        print("=" * 80)

        train_loader, val_loader = self._create_train_val_loaders()
        optimizer, scheduler = self._setup_optimizer(train_loader)

        global_step = 0
        global_patience_counter = 0
        best_val_loss = float("inf")

        for epoch_idx in range(self.num_epochs):
            print(f"\n{'=' * 80}")
            print(f"Epoch {epoch_idx + 1}/{self.num_epochs}")
            print("=" * 80)

            (
                global_step,
                global_patience_counter,
                best_val_loss,
                optimizer,
                scheduler,
                avg_loss,
            ) = self._train_one_epoch(
                train_loader=train_loader,
                val_loader=val_loader,
                global_step=global_step,
                best_val_loss=best_val_loss,
                global_patience_counter=global_patience_counter,
                optimizer=optimizer,
                scheduler=scheduler,
                epoch_idx=epoch_idx,
            )

            self._save_epoch_checkpoint(epoch_idx=epoch_idx, avg_loss=avg_loss)

            if global_patience_counter >= self.step2_global_patience:
                print(
                    f"\nGlobal early stop triggered after {self.step2_global_patience} "
                    f"epochs without sufficient validation improvement "
                    f"(min_delta={self.step2_min_delta})."
                )
                break

        final_dir = os.path.join(self.output_dir, "final_model")
        os.makedirs(final_dir, exist_ok=True)
        self.model.causal_model.save_pretrained(final_dir)
        self.tokenizer.save_pretrained(final_dir)
        self.writer.close()

        print(f"\nTraining complete. Final model saved to: {final_dir}")
