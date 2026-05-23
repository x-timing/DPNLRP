"""
Per-sample fixed-random W_down injection training and LRP recall evaluation.
"""
import json
import os

import torch
from torch.utils.tensorboard import SummaryWriter
from transformers import get_cosine_schedule_with_warmup

from Location_Validation.data import LabeledDataset
from Location_Validation.localization_baselines import (
    locate_activations,
    locate_hard_concrete,
    locate_ours,
    locate_random,
    locate_slimming,
    sentence_loss_after_dropout,
    set_seed,
    topk_for_width,
)


class SelectiveDPTrainer:
    """Train a fixed random W_down subset per sample, then evaluate LRP recall."""

    def __init__(
        self,
        model,
        tokenizer,
        train_labeled_file,
        output_dir,
        attribution_method="weight",
        max_sample_epochs=5,
        batch_size=1,
        gradient_accumulation_steps=1,
        learning_rate=1e-6,
        weight_decay=0.01,
        max_grad_norm=1.0,
        eps=1e-8,
        down_proj_train_ratio=0.1,
        localization_method="ours",
        random_repeats=10,
        seed=42,
        slimming_steps=1000,
        slimming_lr=1e-2,
        slimming_lambda=1000.0,
        hard_concrete_steps=200,
        hard_concrete_lr=1e-2,
        hard_concrete_lambda=1000.0,
        hard_concrete_mask_p=0.5,
        hard_concrete_beta=2.0 / 3.0,
        hard_concrete_threshold=1e-1,
        device="cuda",
    ):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.attribution_method = attribution_method
        self.max_sample_epochs = max(1, max_sample_epochs)
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.eps = eps
        self.down_proj_train_ratio = down_proj_train_ratio
        self.localization_method = localization_method.lower()
        if self.localization_method == "lpnl":
            self.localization_method = "hard_concrete"
        self.random_repeats = max(1, int(random_repeats))
        self.seed = int(seed)
        self.slimming_steps = int(slimming_steps)
        self.slimming_lr = float(slimming_lr)
        self.slimming_lambda = float(slimming_lambda)
        self.hard_concrete_steps = int(hard_concrete_steps)
        self.hard_concrete_lr = float(hard_concrete_lr)
        self.hard_concrete_lambda = float(hard_concrete_lambda)
        self.hard_concrete_mask_p = float(hard_concrete_mask_p)
        self.hard_concrete_beta = float(hard_concrete_beta)
        self.hard_concrete_threshold = float(hard_concrete_threshold)
        self.device = device

        self.train_dataset = LabeledDataset(train_labeled_file)
        self.recall_results_file = os.path.join(output_dir, "lrp_recall_results.json")

        self.sample_loss_threshold = 0.01
        self.initial_down_proj_weights = self._snapshot_down_proj_weights()

        os.makedirs(output_dir, exist_ok=True)
        tensorboard_dir = os.path.join(output_dir, "tensorboard")
        os.makedirs(tensorboard_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=tensorboard_dir)
        print(f"TensorBoard logs will be saved to: {tensorboard_dir}")
        print(f"   View with: tensorboard --logdir {tensorboard_dir}")

        self._analyze_dataset()

    def _resolve_localization_methods(self):
        supported = ("ours", "activations", "slimming", "hard_concrete", "random")
        if self.localization_method == "all":
            return list(supported)
        if self.localization_method not in supported:
            raise ValueError(
                f"Unsupported localization_method={self.localization_method!r}. "
                f"Expected one of: {', '.join(supported + ('all',))}"
            )
        return [self.localization_method]

    def _analyze_dataset(self):
        total_tokens = 0
        phone_tokens = 0

        for item in self.train_dataset:
            labels = item["token_labels"]
            valid_mask = labels != -100
            total_tokens += valid_mask.sum().item()
            phone_tokens += (labels == 1).sum().item()

        phone_ratio = phone_tokens / total_tokens if total_tokens > 0 else 0
        print("\nDataset Statistics:")
        print(f"   Total valid tokens: {total_tokens:,}")
        print(f"   Phone number tokens: {phone_tokens:,}")
        print(f"   Phone ratio: {phone_ratio:.4%}")

    def _freeze_all_model_parameters(self):
        for param in self.model.parameters():
            param.requires_grad = False

    def _get_down_proj_parameters(self):
        return [layer.mlp.down_proj.weight for layer in self.model.causal_model.model.layers]

    def _verify_trainable_parameter_scope(self):
        allowed = {id(param) for param in self._get_down_proj_parameters()}
        unexpected = []

        for name, param in self.model.named_parameters():
            if param.requires_grad and id(param) not in allowed:
                unexpected.append(name)

        if unexpected:
            raise RuntimeError(
                "Unexpected trainable parameters detected outside W_down: "
                + ", ".join(unexpected[:10])
            )

    def _enable_down_proj_training(self):
        self._freeze_all_model_parameters()
        for layer in self.model.causal_model.model.layers:
            layer.mlp.down_proj.weight.requires_grad = True
            if layer.mlp.down_proj.bias is not None:
                layer.mlp.down_proj.bias.requires_grad = False
        self._verify_trainable_parameter_scope()

    def _prepare_sparse_training_autograd(self):
        if hasattr(self.model.causal_model, "enable_input_require_grads"):
            self.model.causal_model.enable_input_require_grads()

    def _normalize_selected_columns(self, selected_columns_by_layer):
        normalized = []
        for columns in selected_columns_by_layer:
            if isinstance(columns, torch.Tensor):
                tensor = columns.detach().cpu().long()
            else:
                tensor = torch.tensor(columns, dtype=torch.long)
            normalized.append(torch.unique(tensor, sorted=True))
        return normalized

    def _validate_selected_down_proj_columns(self, selected_columns_by_layer):
        num_layers = len(self.model.causal_model.model.layers)
        if len(selected_columns_by_layer) != num_layers:
            raise ValueError(
                f"Selected column list length mismatch: expected {num_layers}, got {len(selected_columns_by_layer)}"
            )

        for layer_idx, layer in enumerate(self.model.causal_model.model.layers):
            columns = selected_columns_by_layer[layer_idx]
            if columns.numel() == 0:
                raise ValueError(f"Layer {layer_idx} has no selected W_down columns.")

            if not torch.equal(columns, torch.unique(columns, sorted=True)):
                raise ValueError(f"Layer {layer_idx} selected columns must be unique and sorted.")

            num_columns = layer.mlp.down_proj.weight.shape[1]
            if torch.any(columns < 0) or torch.any(columns >= num_columns):
                raise ValueError(
                    f"Layer {layer_idx} has out-of-range column indices for W_down width {num_columns}."
                )

    def _initialize_random_down_proj_columns(self):
        selected_columns = []
        for layer in self.model.causal_model.model.layers:
            num_columns = layer.mlp.down_proj.weight.shape[1]
            num_selected = topk_for_width(num_columns, self.down_proj_train_ratio)
            indices = torch.randperm(num_columns)[:num_selected]
            selected_columns.append(torch.sort(indices).values.cpu())

        selected_columns = self._normalize_selected_columns(selected_columns)
        self._validate_selected_down_proj_columns(selected_columns)
        return selected_columns

    def _get_unselected_down_proj_mask(self, layer_idx, selected_columns):
        num_columns = self.model.causal_model.model.layers[layer_idx].mlp.down_proj.weight.shape[1]
        mask = torch.ones(num_columns, dtype=torch.bool, device=selected_columns.device)
        mask[selected_columns] = False
        return mask

    def _snapshot_down_proj_weights(self):
        return [
            layer.mlp.down_proj.weight.detach().cpu().clone()
            for layer in self.model.causal_model.model.layers
        ]

    def _restore_initial_down_proj_weights(self):
        with torch.no_grad():
            for layer, initial_weight in zip(
                self.model.causal_model.model.layers,
                self.initial_down_proj_weights,
            ):
                layer.mlp.down_proj.weight.copy_(initial_weight.to(layer.mlp.down_proj.weight.device))

    def _restore_unselected_down_proj_weights(self, selected_columns_by_layer, weight_snapshots):
        for layer_idx, layer in enumerate(self.model.causal_model.model.layers):
            weight = layer.mlp.down_proj.weight
            selected_columns = selected_columns_by_layer[layer_idx].to(weight.device)
            unselected_mask = self._get_unselected_down_proj_mask(layer_idx, selected_columns)
            snapshot = weight_snapshots[layer_idx].to(weight.device)
            with torch.no_grad():
                weight[:, unselected_mask] = snapshot[:, unselected_mask]

    def _verify_only_selected_down_proj_columns_changed(
        self,
        selected_columns_by_layer,
        weight_snapshots,
        atol=1e-10,
    ):
        for layer_idx, layer in enumerate(self.model.causal_model.model.layers):
            weight = layer.mlp.down_proj.weight.detach()
            before = weight_snapshots[layer_idx].to(weight.device)
            delta = (weight - before).abs()
            selected_columns = selected_columns_by_layer[layer_idx].to(weight.device)
            unselected_mask = self._get_unselected_down_proj_mask(layer_idx, selected_columns)

            if unselected_mask.any():
                max_unselected_delta = delta[:, unselected_mask].max().item()
                if max_unselected_delta > atol:
                    raise RuntimeError(
                        f"Verification failed: unselected W_down columns changed in layer {layer_idx}. "
                        f"max_delta={max_unselected_delta:.3e}"
                    )

    def _mask_down_proj_gradients(self, selected_columns_by_layer):
        trained_any = False

        for layer_idx, layer in enumerate(self.model.causal_model.model.layers):
            grad = layer.mlp.down_proj.weight.grad
            if grad is None:
                continue

            original_grad = grad.clone()
            grad.zero_()
            selected_columns = selected_columns_by_layer[layer_idx].to(grad.device)
            grad[:, selected_columns] = original_grad[:, selected_columns]
            trained_any = True

        return trained_any

    def _setup_optimizer(self):
        optimizer = torch.optim.AdamW(
            self._get_down_proj_parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            eps=self.eps,
        )

        num_training_steps = max(1, self.max_sample_epochs)
        num_warmup_steps = int(num_training_steps * 0.05)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=num_warmup_steps,
            num_training_steps=num_training_steps,
        )
        return optimizer, scheduler

    @torch.no_grad()
    def _compute_lm_loss_value(self, batch):
        was_training = self.model.training
        self.model.eval()
        outputs = self.model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            labels=batch["labels"],
        )
        self.model.train(was_training)
        return float(outputs.loss.detach().cpu().item())

    @torch.no_grad()
    def _compute_weight_delta_diagnostics(self, selected_columns_by_layer, reference_weights):
        per_layer = []
        selected_norms_all = []
        unselected_norms_all = []

        for layer_idx, layer in enumerate(self.model.causal_model.model.layers):
            weight = layer.mlp.down_proj.weight.detach()
            before = reference_weights[layer_idx].to(weight.device)
            delta = (weight - before).float()
            selected_columns = selected_columns_by_layer[layer_idx].to(weight.device)
            unselected_mask = self._get_unselected_down_proj_mask(layer_idx, selected_columns)

            selected_norms = delta[:, selected_columns].norm(p=2, dim=0)
            unselected_norms = delta[:, unselected_mask].norm(p=2, dim=0)
            selected_norms_all.append(selected_norms.detach().cpu())
            unselected_norms_all.append(unselected_norms.detach().cpu())

            per_layer.append(
                {
                    "layer": layer_idx,
                    "selected_delta_norm_mean": float(selected_norms.mean().item()),
                    "selected_delta_norm_max": float(selected_norms.max().item()),
                    "unselected_delta_norm_max": (
                        float(unselected_norms.max().item()) if unselected_norms.numel() > 0 else 0.0
                    ),
                }
            )

        selected_all = torch.cat(selected_norms_all) if selected_norms_all else torch.tensor([])
        unselected_all = torch.cat(unselected_norms_all) if unselected_norms_all else torch.tensor([])
        return {
            "selected_delta_norm_mean": float(selected_all.mean().item()) if selected_all.numel() else 0.0,
            "selected_delta_norm_max": float(selected_all.max().item()) if selected_all.numel() else 0.0,
            "unselected_delta_norm_max": float(unselected_all.max().item()) if unselected_all.numel() else 0.0,
            "per_layer": per_layer,
        }

    def _build_single_sample_batch(self, dataset_item):
        input_ids = dataset_item["input_ids"].unsqueeze(0).to(self.device)
        attention_mask = dataset_item["attention_mask"].unsqueeze(0).to(self.device)
        token_labels = dataset_item["token_labels"].unsqueeze(0).to(self.device)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "token_labels": token_labels,
            "labels": labels,
        }

    def _validate_single_sample_batch(self, batch):
        for key in ("input_ids", "attention_mask", "token_labels", "labels"):
            if key not in batch:
                raise KeyError(f"Missing batch key: {key}")
            if batch[key].dim() != 2:
                raise ValueError(f"{key} must be 2D for single-sample evaluation, got {tuple(batch[key].shape)}")
            if batch[key].shape[0] != 1:
                raise ValueError(f"{key} must have batch size 1, got {batch[key].shape[0]}")

    def _train_single_sample(self, batch, selected_columns_by_layer):
        optimizer, scheduler = self._setup_optimizer()
        final_loss = float("inf")
        num_epochs_run = 0

        for epoch in range(self.max_sample_epochs):
            self.model.train()
            optimizer.zero_grad()

            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                labels=batch["labels"],
            )

            loss = outputs.loss
            if torch.isnan(loss) or torch.isinf(loss):
                raise RuntimeError(f"Invalid loss encountered during single-sample training: {loss.item()}")

            if not loss.requires_grad:
                raise RuntimeError(
                    "Loss does not require grad. Sparse W_down training needs an active autograd path."
                )

            final_loss = loss.item()
            num_epochs_run = epoch + 1
            loss.backward()

            has_trainable_neurons = self._mask_down_proj_gradients(selected_columns_by_layer)
            weight_snapshots = self._snapshot_down_proj_weights()

            torch.nn.utils.clip_grad_norm_(
                self._get_down_proj_parameters(),
                self.max_grad_norm,
            )

            if has_trainable_neurons:
                optimizer.step()
                self._restore_unselected_down_proj_weights(selected_columns_by_layer, weight_snapshots)
                self._verify_only_selected_down_proj_columns_changed(
                    selected_columns_by_layer,
                    weight_snapshots,
                )

            scheduler.step()
            optimizer.zero_grad()

            if final_loss < self.sample_loss_threshold:
                break

        return {
            "final_loss": final_loss,
            "epochs_run": num_epochs_run,
            "converged": final_loss < self.sample_loss_threshold,
        }

    def _compute_recall(self, selected_columns_by_layer, located_columns_by_layer):
        actual_total = 0
        intersection_total = 0
        per_layer = []

        for layer_idx, actual in enumerate(selected_columns_by_layer):
            located = located_columns_by_layer[layer_idx].cpu()
            actual_set = set(actual.tolist())
            located_set = set(located.tolist())
            intersection = len(actual_set & located_set)
            actual_count = len(actual_set)
            recall = intersection / actual_count if actual_count > 0 else 0.0

            actual_total += actual_count
            intersection_total += intersection
            per_layer.append(
                {
                    "layer": layer_idx,
                    "actual_count": actual_count,
                    "located_count": len(located_set),
                    "intersection_count": intersection,
                    "recall": recall,
                }
            )

        overall_recall = intersection_total / actual_total if actual_total > 0 else 0.0
        return overall_recall, per_layer

    def _format_located_coordinates(self, located_columns_by_layer):
        coordinates = {}
        for layer_idx, columns in enumerate(located_columns_by_layer):
            column_list = columns.detach().cpu().long().tolist()
            coordinates[str(layer_idx)] = {
                "column_indices": column_list,
                "neuron_coordinates": [[layer_idx, int(col)] for col in column_list],
            }
        return coordinates

    def _format_neuron_dict(self, columns_by_layer):
        return {
            str(layer_idx): columns.detach().cpu().long().tolist()
            for layer_idx, columns in enumerate(columns_by_layer)
        }

    def _run_localization_method(self, method, batch, sample_idx, repeat_idx=0):
        top_k_ratio = self.down_proj_train_ratio
        diagnostics = {}

        if method == "ours":
            located_columns = locate_ours(self.model, batch, top_k_ratio)
        elif method == "activations":
            located_columns = locate_activations(self.model, batch, top_k_ratio)
        elif method == "slimming":
            located_columns, diagnostics = locate_slimming(
                self.model,
                batch,
                top_k_ratio,
                steps=self.slimming_steps,
                lr=self.slimming_lr,
                lambda_l1=self.slimming_lambda,
            )
        elif method == "hard_concrete":
            located_columns, diagnostics = locate_hard_concrete(
                self.model,
                batch,
                top_k_ratio,
                steps=self.hard_concrete_steps,
                lr=self.hard_concrete_lr,
                lambda_l1=self.hard_concrete_lambda,
                mask_p=self.hard_concrete_mask_p,
                beta=self.hard_concrete_beta,
                threshold=self.hard_concrete_threshold,
            )
        elif method == "random":
            located_columns = locate_random(
                self.model,
                top_k_ratio,
                seed=self.seed + sample_idx * 1009 + repeat_idx,
            )
        else:
            raise ValueError(f"Unsupported localization method: {method}")

        return self._normalize_selected_columns(located_columns), diagnostics

    def _evaluate_sample_localization_recall(self, batch, selected_columns_by_layer, sample_idx):
        self._validate_single_sample_batch(batch)
        method_results = {}

        for method in self._resolve_localization_methods():
            repeats = self.random_repeats if method == "random" else 1
            repeat_results = []
            for repeat_idx in range(repeats):
                located_columns, diagnostics = self._run_localization_method(
                    method,
                    batch,
                    sample_idx=sample_idx,
                    repeat_idx=repeat_idx,
                )
                overall_recall, per_layer = self._compute_recall(selected_columns_by_layer, located_columns)
                zero_base_loss, zero_predicted_loss = sentence_loss_after_dropout(
                    self.model,
                    batch,
                    located_columns,
                )
                diagnostics = dict(diagnostics)
                diagnostics.setdefault("predicted_zeroout_base_loss", zero_base_loss)
                diagnostics.setdefault("predicted_zeroout_loss", zero_predicted_loss)
                diagnostics.setdefault("predicted_zeroout_loss_delta", zero_predicted_loss - zero_base_loss)
                repeat_results.append(
                    {
                        "repeat": repeat_idx if method == "random" else None,
                        "overall_recall": overall_recall,
                        "per_layer_recall": per_layer,
                        "predicted_neurons": self._format_neuron_dict(located_columns),
                        "ground_truth_neurons": self._format_neuron_dict(selected_columns_by_layer),
                        "located_coordinates": self._format_located_coordinates(located_columns),
                        "diagnostics": diagnostics,
                    }
                )

            mean_recall = sum(item["overall_recall"] for item in repeat_results) / len(repeat_results)
            if len(repeat_results) > 1:
                variance = sum((item["overall_recall"] - mean_recall) ** 2 for item in repeat_results)
                std_recall = (variance / (len(repeat_results) - 1)) ** 0.5
            else:
                std_recall = 0.0

            method_results[method] = {
                "mean_recall": mean_recall,
                "std_recall": std_recall,
                "repeats": repeat_results,
            }

        return method_results

    def _save_recall_results(self, results):
        with open(self.recall_results_file, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2)

    def train(self):
        print("\n" + "🚀" * 40)
        print("Starting per-sample training and LRP recall evaluation")
        print("🚀" * 40)

        set_seed(self.seed)
        self._enable_down_proj_training()
        self._prepare_sparse_training_autograd()

        sample_results = []

        for sample_idx in range(len(self.train_dataset)):
            dataset_item = self.train_dataset[sample_idx]
            batch = self._build_single_sample_batch(dataset_item)
            self._validate_single_sample_batch(batch)

            self._restore_initial_down_proj_weights()
            initial_loss = self._compute_lm_loss_value(batch)
            selected_columns_by_layer = self._initialize_random_down_proj_columns()

            train_summary = self._train_single_sample(batch, selected_columns_by_layer)
            train_summary["initial_loss"] = initial_loss
            train_summary["loss_drop"] = initial_loss - train_summary["final_loss"]
            train_summary["weight_delta"] = self._compute_weight_delta_diagnostics(
                selected_columns_by_layer,
                self.initial_down_proj_weights,
            )
            gt_base_loss, gt_zeroout_loss = sentence_loss_after_dropout(
                self.model,
                batch,
                selected_columns_by_layer,
            )
            train_summary["ground_truth_zeroout"] = {
                "base_loss": gt_base_loss,
                "zeroout_loss": gt_zeroout_loss,
                "loss_delta": gt_zeroout_loss - gt_base_loss,
            }
            localization_summary = self._evaluate_sample_localization_recall(
                batch,
                selected_columns_by_layer,
                sample_idx=sample_idx,
            )
            primary_method = self._resolve_localization_methods()[0]
            primary_recall = localization_summary[primary_method]["mean_recall"]

            self.writer.add_scalar("Sample/FinalLoss", train_summary["final_loss"], sample_idx)
            for method, summary in localization_summary.items():
                self.writer.add_scalar(f"Sample/Recall/{method}", summary["mean_recall"], sample_idx)

            sample_results.append(
                {
                    "sample_index": sample_idx,
                    "initial_loss": train_summary["initial_loss"],
                    "final_loss": train_summary["final_loss"],
                    "loss_drop": train_summary["loss_drop"],
                    "epochs_run": train_summary["epochs_run"],
                    "converged": train_summary["converged"],
                    "weight_delta": train_summary["weight_delta"],
                    "ground_truth_zeroout": train_summary["ground_truth_zeroout"],
                    "selected_columns_by_layer": {
                        str(layer_idx): columns.cpu().tolist()
                        for layer_idx, columns in enumerate(selected_columns_by_layer)
                    },
                    "recall": primary_recall,
                    "method_results": localization_summary,
                }
            )

            method_status = ", ".join(
                f"{method}={summary['mean_recall']:.6f}"
                for method, summary in localization_summary.items()
            )
            print(
                f"Sample {sample_idx + 1}/{len(self.train_dataset)}: "
                f"loss={train_summary['final_loss']:.6f}, {method_status}"
            )

        average_recall_by_method = {}
        for method in self._resolve_localization_methods():
            recalls = [
                sample["method_results"][method]["mean_recall"]
                for sample in sample_results
            ]
            mean_recall = sum(recalls) / len(recalls) if recalls else 0.0
            if len(recalls) > 1:
                variance = sum((recall - mean_recall) ** 2 for recall in recalls)
                std_recall = (variance / (len(recalls) - 1)) ** 0.5
            else:
                std_recall = 0.0
            average_recall_by_method[method] = {
                "mean_recall": mean_recall,
                "std_recall": std_recall,
                "num_samples": len(recalls),
            }

        primary_method = self._resolve_localization_methods()[0]
        average_recall = average_recall_by_method.get(primary_method, {}).get("mean_recall", 0.0)

        results = {
            "num_samples": len(sample_results),
            "average_recall": average_recall,
            "average_recall_by_method": average_recall_by_method,
            "attribution_method": self.attribution_method,
            "localization_method": self.localization_method,
            "loss_threshold": self.sample_loss_threshold,
            "down_proj_train_ratio": self.down_proj_train_ratio,
            "sample_results": sample_results,
        }

        self._save_recall_results(results)
        self.writer.close()

        for method, summary in average_recall_by_method.items():
            print(
                f"Average recall [{method}]: "
                f"{summary['mean_recall']:.6f} ± {summary['std_recall']:.6f}"
            )
        print(f"Recall results saved to: {self.recall_results_file}")
        return results
