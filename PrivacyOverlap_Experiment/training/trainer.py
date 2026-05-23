"""Training loop for privacy/nonprivacy overlap tracing."""

import json
import os

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm
from transformers import get_constant_schedule_with_warmup

from PrivacyOverlap_Experiment.data import LabeledDataset

try:
    from torch.utils.tensorboard import SummaryWriter
except ModuleNotFoundError:
    class SummaryWriter:
        """No-op fallback when the optional tensorboard package is unavailable."""

        def __init__(self, *args, **kwargs):
            log_dir = kwargs.get("log_dir")
            if log_dir is None and args:
                log_dir = args[0]
            print(
                "TensorBoard package is not installed; scalar logs will be skipped."
                + (f" Requested log_dir: {log_dir}" if log_dir else "")
            )

        def add_scalar(self, *args, **kwargs):
            return None

        def close(self):
            return None


class PrivacyOverlapTrainer:
    """Train a causal LM while tracing privacy vs nonprivacy FFN channels."""

    def __init__(
        self,
        model,
        tokenizer,
        train_labeled_file,
        val_labeled_file,
        output_dir,
        num_epochs=5,
        batch_size=4,
        learning_rate=2e-6,
        weight_decay=0.05,
        max_grad_norm=1.0,
        eps=1e-8,
        step2_warmup_ratio=0.05,
        step2_min_delta=0.01,
        step2_round_patience=2,
        step2_global_patience=1,
        step2_evals_per_round=16,
        step2_use_early_stop=True,
        val_fraction=0.05,
        val_subset_seed=42,
        print_privacy_samples=False,
        max_privacy_prints_per_batch=None,
        top_k_ratio=0.1,
        score_reduce="mean",
        match_nonprivacy_token_count=True,
        nonprivacy_sample_seed=1234,
        tracking_config=None,
        device="cuda",
    ):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.learning_rate = learning_rate
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.eps = eps
        self.device = device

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
        self.top_k_ratio = float(top_k_ratio)
        if not (0 < self.top_k_ratio <= 1):
            raise ValueError(f"top_k_ratio must be in (0, 1], got {self.top_k_ratio}")
        self.match_nonprivacy_token_count = bool(match_nonprivacy_token_count)
        self.nonprivacy_sample_seed = int(nonprivacy_sample_seed)
        self.tracking_config = tracking_config or {}
        self.score_reduce = self.tracking_config.get("score_reduce", score_reduce)
        if self.score_reduce not in {"mean", "sum"}:
            raise ValueError(f"score_reduce must be 'mean' or 'sum', got {self.score_reduce!r}")
        if not self.tracking_config.get("enabled", True):
            raise ValueError(
                "TRACKING_CONFIG['enabled'] must be True for PrivacyOverlap_Experiment; "
                "otherwise no privacy/nonprivacy overlap evidence is produced."
            )

        self.train_dataset = LabeledDataset(train_labeled_file)
        self.val_dataset = LabeledDataset(val_labeled_file)
        self._nonprivacy_rng = torch.Generator()
        self._nonprivacy_rng.manual_seed(self.nonprivacy_sample_seed)

        os.makedirs(output_dir, exist_ok=True)
        tensorboard_dir = os.path.join(output_dir, "tensorboard")
        os.makedirs(tensorboard_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=tensorboard_dir)

        from PrivacyOverlap_Experiment.tracking import PrivacyOverlapTraceRecorder

        self.trace_recorder = None
        if self.tracking_config.get("enabled", True):
            self.trace_recorder = PrivacyOverlapTraceRecorder(
                output_dir=output_dir,
                run_name=self.tracking_config.get(
                    "run_name",
                    os.path.basename(output_dir.rstrip(os.sep)),
                ),
                num_layers=len(self.model.causal_model.model.layers),
                top_k_ratio=self.top_k_ratio,
                score_reduce=self.score_reduce,
                privacy_type=self.tracking_config.get("privacy_type", "phone"),
                normalize_for_plot=self.tracking_config.get("normalize_for_plot", "per_layer"),
                plot_after_train=self.tracking_config.get("plot_after_train", True),
                plot_top_n_per_step=self.tracking_config.get("plot_top_n_per_step", 100),
                plot_score_transform=self.tracking_config.get("plot_score_transform", "log1p"),
                vmax_percentile=self.tracking_config.get("vmax_percentile", 99),
                marker_size=self.tracking_config.get("marker_size", 1.5),
                marker_alpha=self.tracking_config.get("marker_alpha", 0.75),
                privacy_cmap=self.tracking_config.get("privacy_cmap", "Reds"),
                nonprivacy_cmap=self.tracking_config.get("nonprivacy_cmap", "Blues"),
            )

        print(f"TensorBoard logs: {tensorboard_dir}")
        print(f"  Run with: tensorboard --logdir {tensorboard_dir}")
        if self.print_privacy_samples:
            print(
                "Privacy sample printing is enabled "
                f"(max per batch: {self.max_privacy_prints_per_batch})"
            )
        self.dataset_stats = self._analyze_dataset()
        if self.dataset_stats["privacy_tokens"] <= 0:
            raise ValueError("Training data contains no privacy tokens; overlap cannot be measured.")
        if self.dataset_stats["nonprivacy_tokens"] <= 0:
            raise ValueError("Training data contains no nonprivacy tokens; overlap cannot be measured.")

    def _analyze_dataset(self):
        total_tokens = 0
        privacy_tokens = 0
        nonprivacy_tokens = 0
        for item in self.train_dataset:
            labels = item["token_labels"]
            valid_mask = labels != -100
            total_tokens += valid_mask.sum().item()
            privacy_tokens += (labels == 1).sum().item()
            nonprivacy_tokens += (labels == 0).sum().item()

        print("\nDataset statistics:")
        print(f"  Train samples: {len(self.train_dataset)}")
        print(f"  Val samples: {len(self.val_dataset)}")
        print(f"  Valid tokens: {total_tokens:,}")
        print(f"  Privacy tokens: {privacy_tokens:,}")
        print(f"  Nonprivacy tokens: {nonprivacy_tokens:,}")
        if total_tokens > 0:
            print(f"  Privacy token ratio: {privacy_tokens / total_tokens:.4%}")
        return {
            "train_samples": len(self.train_dataset),
            "val_samples": len(self.val_dataset),
            "valid_tokens": int(total_tokens),
            "privacy_tokens": int(privacy_tokens),
            "nonprivacy_tokens": int(nonprivacy_tokens),
        }

    def _create_dataloader(self, dataset, shuffle=True):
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
        self._disable_causal_gradient_checkpointing()
        self.model.causal_model.config.use_cache = False

    def evaluate_causal_model(self, dataloader):
        was_training = self.model.training
        self.model.eval()
        val_loss_sum = 0.0
        val_token_count = 0
        try:
            with torch.no_grad():
                for batch in tqdm(dataloader, desc="Validation", leave=False):
                    batch = {k: v.to(self.device) for k, v in batch.items()}
                    outputs = self.model(
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                        labels=batch["labels"],
                    )
                    if outputs.loss is None or torch.isnan(outputs.loss) or torch.isinf(outputs.loss):
                        continue
                    valid_tokens = (batch["labels"][:, 1:] != -100).sum().item()
                    if valid_tokens <= 0:
                        continue
                    val_loss_sum += outputs.loss.item() * valid_tokens
                    val_token_count += valid_tokens
        finally:
            if was_training:
                self.model.train()
            else:
                self.model.eval()

        avg_val_loss = val_loss_sum / val_token_count if val_token_count > 0 else float("inf")
        perplexity = torch.exp(torch.tensor(avg_val_loss)).item()
        return avg_val_loss, perplexity

    def _create_train_val_loaders(self):
        if len(self.train_dataset) == 0:
            raise ValueError("train_dataset is empty")
        if len(self.val_dataset) == 0:
            raise ValueError("val_dataset is empty")

        train_loader = self._create_dataloader(self.train_dataset, shuffle=True)
        val_size = max(1, int(len(self.val_dataset) * self.val_fraction))
        generator = torch.Generator()
        generator.manual_seed(self.val_subset_seed)
        val_indices = torch.randperm(len(self.val_dataset), generator=generator)[:val_size].tolist()
        val_subset = Subset(self.val_dataset, val_indices)
        val_loader = self._create_dataloader(val_subset, shuffle=False)

        print("\nPrivacy overlap data:")
        print(f"  Train dataset: {len(self.train_dataset)}")
        print(f"  Val dataset: {len(val_subset)}/{len(self.val_dataset)}")
        print(f"  Val subset seed: {self.val_subset_seed}")
        print("  Privacy mask source: batch token_labels")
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
        warmup_steps = min(total_training_steps, int(total_training_steps * self.step2_warmup_ratio))
        scheduler = get_constant_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
        )
        print("\nOptimizer setup:")
        print("  Scheduler: constant with warmup")
        print(f"  Total training steps: {total_training_steps}")
        print(f"  Warmup steps: {warmup_steps}")
        return optimizer, scheduler

    def _build_mask(self, token_labels, attention_mask, target_label, match_count=None):
        mask = (token_labels == target_label).long() * attention_mask.long()
        if match_count is None or not self.match_nonprivacy_token_count:
            return mask.float()

        shifted_mask = mask[:, 1:]
        candidate_positions = (shifted_mask > 0).nonzero(as_tuple=False)
        if candidate_positions.numel() == 0:
            return mask.float()

        keep = min(match_count, candidate_positions.shape[0])
        if keep <= 0:
            return torch.zeros_like(mask, dtype=torch.float32)

        perm = torch.randperm(candidate_positions.shape[0], generator=self._nonprivacy_rng)[:keep]
        chosen = candidate_positions[perm]
        sampled = torch.zeros_like(shifted_mask, dtype=torch.float32)
        sampled[chosen[:, 0], chosen[:, 1]] = 1.0

        full_mask = torch.zeros_like(mask, dtype=torch.float32)
        full_mask[:, 1:] = sampled
        full_mask[:, 0] = 0.0
        return full_mask

    def _log_privacy_samples(self, batch, privacy_mask, batch_idx, global_step):
        if not self.print_privacy_samples:
            return

        input_ids = batch["input_ids"].detach().cpu()
        attention_mask = batch["attention_mask"].detach().cpu()
        privacy_mask_cpu = privacy_mask.detach().cpu()

        printed = 0
        for sample_idx in range(input_ids.size(0)):
            valid_positions = attention_mask[sample_idx].nonzero(as_tuple=False).flatten().tolist()
            if not valid_positions:
                continue

            privacy_positions = (
                (privacy_mask_cpu[sample_idx] > 0.5).nonzero(as_tuple=False).flatten().tolist()
            )
            privacy_positions = [pos for pos in privacy_positions if pos in valid_positions]
            if not privacy_positions:
                continue

            valid_token_ids = input_ids[sample_idx, valid_positions].tolist()
            position_to_valid_idx = {pos: i for i, pos in enumerate(valid_positions)}
            privacy_valid_indices = [position_to_valid_idx[pos] for pos in privacy_positions]
            marked = []
            for idx, token_id in enumerate(valid_token_ids):
                token = self.tokenizer.decode([token_id], skip_special_tokens=False, clean_up_tokenization_spaces=False)
                if idx in privacy_valid_indices:
                    marked.append(f"[PRIV]{token}[/PRIV]")
                else:
                    marked.append(token)

            print(
                "[PrivacySample] "
                f"step={global_step} batch={batch_idx} sample={sample_idx} "
                f"privacy_token_count={len(privacy_valid_indices)}"
            )
            print(f"[PrivacySampleText] {''.join(marked)}")
            printed += 1
            if self.max_privacy_prints_per_batch is not None and printed >= self.max_privacy_prints_per_batch:
                break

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
        self._prepare_causal_model_for_trace()
        self.model.train()

        loss_total = 0.0
        valid_batches = 0
        trace_batches = 0
        local_step = 0
        epoch_best_val_loss = float("inf")
        epoch_best_val_perplexity = float("inf")
        epoch_patience_counter = 0
        epoch_had_global_improvement = False
        validation_checks = 0

        eval_interval = max(1, len(train_loader) // self.step2_evals_per_round)
        optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(tqdm(train_loader, desc="PrivacyOverlap Training")):
            batch = {k: v.to(self.device) for k, v in batch.items()}
            privacy_mask = (batch["token_labels"] == 1).float() * batch["attention_mask"].float()
            nonprivacy_mask = self._build_mask(
                batch["token_labels"],
                batch["attention_mask"],
                target_label=0,
                match_count=int(privacy_mask[:, 1:].sum().item()) if self.match_nonprivacy_token_count else None,
            )
            nonprivacy_mask = nonprivacy_mask * batch["attention_mask"].float()

            has_privacy = privacy_mask.sum().item() > 0
            has_nonprivacy = nonprivacy_mask.sum().item() > 0
            if not has_privacy and not has_nonprivacy:
                continue

            self.model.start_neuron_trace()
            try:
                outputs = self.model.forward_trace(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                loss = outputs.loss
                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue

                if self.print_privacy_samples:
                    self._log_privacy_samples(batch, privacy_mask, batch_idx, global_step)

                privacy_topk_by_layer = []
                nonprivacy_topk_by_layer = []
                num_privacy_tokens = 0
                num_nonprivacy_tokens = 0

                if has_privacy:
                    privacy_topk_by_layer, num_privacy_tokens = self.model.compute_topk_neuron_scores(
                        logits=outputs.logits,
                        input_ids=batch["input_ids"],
                        selected_mask=privacy_mask,
                        attention_mask=batch["attention_mask"],
                        top_k_ratio=self.top_k_ratio,
                        score_reduce=self.score_reduce,
                    )

                if has_nonprivacy:
                    nonprivacy_topk_by_layer, num_nonprivacy_tokens = self.model.compute_topk_neuron_scores(
                        logits=outputs.logits,
                        input_ids=batch["input_ids"],
                        selected_mask=nonprivacy_mask,
                        attention_mask=batch["attention_mask"],
                        top_k_ratio=self.top_k_ratio,
                        score_reduce=self.score_reduce,
                    )

                if has_privacy and has_nonprivacy:
                    if self.trace_recorder is not None:
                        self.trace_recorder.record_pair(
                            optimizer_step=global_step + 1,
                            batch_idx=batch_idx,
                            privacy_topk_by_layer=privacy_topk_by_layer,
                            num_privacy_tokens=num_privacy_tokens,
                            nonprivacy_topk_by_layer=nonprivacy_topk_by_layer,
                            num_nonprivacy_tokens=num_nonprivacy_tokens,
                        )
                    trace_batches += 1

                loss.backward()
            finally:
                self.model.clear_neuron_trace()

            torch.nn.utils.clip_grad_norm_(
                self.model.causal_model.parameters(),
                self.max_grad_norm,
            )
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)

            global_step += 1
            local_step += 1
            loss_total += loss.item()
            valid_batches += 1

            current_lr = scheduler.get_last_lr()[0]
            self.writer.add_scalar("Overlap/Train/Loss", loss.item(), global_step)
            self.writer.add_scalar("Overlap/Train/LearningRate", current_lr, global_step)
            self.writer.add_scalar(
                "Overlap/Train/Trace_Ratio",
                trace_batches / max(1, valid_batches),
                global_step,
            )

            if local_step > 0 and local_step % eval_interval == 0:
                val_loss, val_perplexity = self.evaluate_causal_model(val_loader)
                validation_checks += 1
                train_loss_so_far = loss_total / valid_batches if valid_batches > 0 else float("inf")

                self.writer.add_scalar("Overlap/Val/Loss", val_loss, global_step)
                self.writer.add_scalar("Overlap/Val/Perplexity", val_perplexity, global_step)
                self.writer.add_scalar("Overlap/Train/Total/train_loss", train_loss_so_far, global_step)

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
                trace_ratio = trace_batches / max(1, valid_batches)
                print(
                    f"Batch {batch_idx}: "
                    f"loss={loss.item():.4f}, "
                    f"trace_ratio={trace_ratio:.2%}, "
                    f"lr={current_lr:.2e}"
                )

        if (
            self.step2_use_early_stop
            and validation_checks > 0
            and not epoch_had_global_improvement
        ):
            global_patience_counter += 1

        avg_loss = loss_total / valid_batches if valid_batches > 0 else float("inf")
        trace_ratio = trace_batches / valid_batches if valid_batches > 0 else 0.0
        self.writer.add_scalar("Overlap/Epoch/Avg_Loss", avg_loss, epoch_idx)
        self.writer.add_scalar("Overlap/Epoch/Trace_Ratio", trace_ratio, epoch_idx)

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
            "mask_source": "token_labels",
            "top_k_ratio": self.top_k_ratio,
            "score_reduce": self.score_reduce,
            "causal_loss": avg_loss,
        }
        with open(os.path.join(checkpoint_dir, "training_log.json"), "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)

    def train(self):
        print("\n" + "=" * 80)
        print(f"Starting privacy overlap training ({self.num_epochs} epochs)")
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

        if self.trace_recorder is not None and self.trace_recorder.trace_steps_written <= 0:
            self.writer.close()
            self.trace_recorder.close()
            raise RuntimeError(
                "No paired privacy/nonprivacy top-k trace records were written. "
                "Check that batches contain privacy tokens, nonprivacy candidates, "
                "and differentiable FFN activations."
            )

        final_dir = os.path.join(self.output_dir, "final_model")
        os.makedirs(final_dir, exist_ok=True)
        self.model.causal_model.save_pretrained(final_dir)
        self.tokenizer.save_pretrained(final_dir)
        self.writer.close()
        if self.trace_recorder is not None:
            self.trace_recorder.close()

        print(f"\nTraining complete. Final model saved to: {final_dir}")
