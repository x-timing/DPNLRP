"""
Training loop for OurMethod.

This trainer follows the two-step structure used in Classifier_Validation:
1. Train the privacy token classifier with validation-driven early stopping.
2. Train the causal LM while using privacy token labels to locate privacy
   neurons and interfere with the corresponding FFN W_down gradients.
"""
import json
import os

import torch
from torch.utils.data import Subset
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import get_constant_schedule_with_warmup, get_cosine_schedule_with_warmup

from OurMethod.data import LabeledDataset


class SelectiveDPTrainer:
    """Trainer for classifier-guided privacy-aware causal LM fine-tuning."""

    def __init__(
        self,
        model,
        tokenizer,
        classifier_train_labeled_file,
        classifier_val_labeled_file,
        train_labeled_file,
        val_labeled_file,
        output_dir,
        num_warmup_epochs=0,
        num_classifier_epochs=5,
        batch_size=4,
        gradient_accumulation_steps=4,
        learning_rate=8e-7,
        classifier_lr=5e-5,
        weight_decay=0.05,
        max_grad_norm=1.0,
        eps=1e-8,
        noise_scale=0.01,
        gradient_interference_mode="scale",
        gradient_interference_topK=0.15,
        gradient_scale_factor=0.1,
        step2_warmup_ratio=0.05,
        step2_min_delta=0.005,
        step2_round_patience=8,
        step2_global_patience=4,
        step2_evals_per_round=8,
        step2_use_early_stop=True,
        print_privacy_samples=False,
        max_privacy_prints_per_batch=None,
        device="cuda",
    ):
        self.model = model.to(device)
        self.tokenizer = tokenizer
        self.output_dir = output_dir
        self.num_warmup_epochs = num_warmup_epochs
        self.num_classifier_epochs = num_classifier_epochs
        self.batch_size = batch_size
        self.gradient_accumulation_steps = gradient_accumulation_steps
        self.learning_rate = learning_rate
        self.classifier_lr = classifier_lr
        self.weight_decay = weight_decay
        self.max_grad_norm = max_grad_norm
        self.eps = eps
        self.device = device

        # Privacy localization and gradient interference should form a strict
        # per-step loop, so Step 2 uses one update per traced batch.
        self.privacy_gradient_accumulation_steps = 1
        self.noise_scale = float(noise_scale)
        if self.noise_scale < 0:
            raise ValueError(f"noise_scale must be non-negative, got {self.noise_scale}")
        self.gradient_interference_mode = gradient_interference_mode
        self.gradient_interference_topK = gradient_interference_topK
        self.gradient_scale_factor = gradient_scale_factor
        self.step2_warmup_ratio = step2_warmup_ratio
        self.step2_min_delta = step2_min_delta
        self.step2_round_patience = step2_round_patience
        self.step2_global_patience = step2_global_patience
        self.step2_evals_per_round = step2_evals_per_round
        self.step2_use_early_stop = step2_use_early_stop
        self.print_privacy_samples = print_privacy_samples
        self.max_privacy_prints_per_batch = max_privacy_prints_per_batch

        self.classifier_train_dataset = LabeledDataset(classifier_train_labeled_file)
        self.classifier_val_dataset = LabeledDataset(classifier_val_labeled_file)
        self.train_dataset = LabeledDataset(train_labeled_file)
        self.val_dataset = LabeledDataset(val_labeled_file)

        os.makedirs(output_dir, exist_ok=True)
        tensorboard_dir = os.path.join(output_dir, "tensorboard")
        os.makedirs(tensorboard_dir, exist_ok=True)
        self.writer = SummaryWriter(log_dir=tensorboard_dir)

        print(f"TensorBoard logs: {tensorboard_dir}")
        print(f"  Run with: tensorboard --logdir {tensorboard_dir}")
        if self.print_privacy_samples:
            print(
                "Privacy sample printing is enabled "
                f"(max per batch: {self.max_privacy_prints_per_batch})"
        )
        self._analyze_dataset()
        if self.model.token_classifier is not None:
            self._analyze_classifier_dataset()
        else:
            print("\nToken classifier head disabled; skipping classifier dataset statistics.")

    @staticmethod
    def _extract_contiguous_spans(indices):
        """Convert a sorted index list to contiguous [start, end] spans."""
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

    def _log_privacy_samples(self, batch, phone_mask, batch_idx, causal_global_step):
        """Print privacy-detected samples in a human-readable format."""
        if not self.print_privacy_samples:
            return

        input_ids = batch["input_ids"].detach().cpu()
        attention_mask = batch["attention_mask"].detach().cpu()
        phone_mask_cpu = phone_mask.detach().cpu()

        printed = 0
        batch_size = input_ids.size(0)
        for sample_idx in range(batch_size):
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
                f"step={causal_global_step} "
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
        """Print basic token statistics for the LM training dataset."""
        total_tokens = 0
        phone_tokens = 0

        for item in self.train_dataset:
            labels = item["token_labels"]
            valid_mask = labels != -100
            total_tokens += valid_mask.sum().item()
            phone_tokens += (labels == 1).sum().item()

        phone_ratio = phone_tokens / total_tokens if total_tokens > 0 else 0.0
        print("\nDataset statistics:")
        print(f"  Train samples: {len(self.train_dataset)}")
        print(f"  Val samples: {len(self.val_dataset)}")
        print(f"  Valid tokens: {total_tokens:,}")
        print(f"  Privacy tokens: {phone_tokens:,}")
        print(f"  Privacy token ratio: {phone_ratio:.4%}")

    def _analyze_classifier_dataset(self):
        """Print basic token statistics for the dedicated classifier dataset."""
        total_tokens = 0
        phone_tokens = 0

        for item in self.classifier_train_dataset:
            labels = item["token_labels"]
            valid_mask = labels != -100
            total_tokens += valid_mask.sum().item()
            phone_tokens += (labels == 1).sum().item()

        phone_ratio = phone_tokens / total_tokens if total_tokens > 0 else 0.0
        print("\nClassifier dataset statistics:")
        print(f"  Classifier train samples: {len(self.classifier_train_dataset)}")
        print(f"  Classifier val samples: {len(self.classifier_val_dataset)}")
        print(f"  Valid tokens: {total_tokens:,}")
        print(f"  Privacy tokens: {phone_tokens:,}")
        print(f"  Privacy token ratio: {phone_ratio:.4%}")

    def _create_dataloader(self, dataset, shuffle=True):
        """Create a dataloader that also builds LM labels."""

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

    def _freeze_causal_model(self):
        for param in self.model.causal_model.parameters():
            param.requires_grad = False

    def _unfreeze_causal_model(self):
        for param in self.model.causal_model.parameters():
            param.requires_grad = True

    def _freeze_classifier(self):
        if self.model.token_classifier is None:
            return
        for param in self.model.token_classifier.parameters():
            param.requires_grad = False

    def _unfreeze_classifier(self):
        if self.model.token_classifier is None:
            raise RuntimeError("Token classifier head is disabled for this model instance.")
        for param in self.model.token_classifier.parameters():
            param.requires_grad = True

    def _disable_causal_gradient_checkpointing(self):
        """
        Disable gradient checkpointing when the causal model is frozen.

        In classifier-only Step 1, the causal model does not participate in
        gradient computation, so keeping checkpointing enabled only produces
        warnings and unnecessary overhead.
        """
        if hasattr(self.model.causal_model, "gradient_checkpointing_disable"):
            self.model.causal_model.gradient_checkpointing_disable()
        self.model.causal_model.config.use_cache = True

    def _enable_causal_gradient_checkpointing(self):
        """
        Re-enable gradient checkpointing for causal-LM training stages.
        """
        if hasattr(self.model.causal_model, "gradient_checkpointing_enable"):
            self.model.causal_model.gradient_checkpointing_enable()
        self.model.causal_model.config.use_cache = False

    def _prepare_causal_model_for_step2_trace(self):
        """
        Configure the causal model for Step 2 neuron tracing.

        The current Step 2 implementation computes neuron importance from the
        current training graph via ``torch.autograd.grad(objective, activation)``.
        This requires the hooked ``down_proj`` inputs to remain connected to the
        active autograd graph. With gradient checkpointing enabled, those forward
        intermediates are recomputed during backward rather than preserved in the
        way this tracing path expects, which makes the cached activations appear
        as non-differentiable tensors and breaks ``autograd.grad``.

        We therefore disable checkpointing for Step 2 tracing while still keeping
        the rest of the training logic unchanged.
        """
        self._disable_causal_gradient_checkpointing()
        self.model.causal_model.config.use_cache = False

    def evaluate_classifier(self, dataloader):
        """Evaluate token-level classifier accuracy."""
        self.model.eval()
        total_correct = 0
        total_tokens = 0
        total_phone_correct = 0
        total_phone_tokens = 0

        with torch.no_grad():
            for batch in dataloader:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    token_labels=batch["token_labels"],
                    use_classifier=True,
                )

                predictions = torch.argmax(outputs.logits, dim=-1)
                labels = batch["token_labels"]
                valid_mask = labels != -100
                correct = (predictions == labels) & valid_mask

                total_correct += correct.sum().item()
                total_tokens += valid_mask.sum().item()

                phone_mask = labels == 1
                phone_correct = (predictions == labels) & phone_mask
                total_phone_correct += phone_correct.sum().item()
                total_phone_tokens += phone_mask.sum().item()

        accuracy = total_correct / total_tokens if total_tokens > 0 else 0.0
        phone_accuracy = total_phone_correct / total_phone_tokens if total_phone_tokens > 0 else 0.0
        return {
            "accuracy": accuracy,
            "phone_accuracy": phone_accuracy,
            "total_tokens": total_tokens,
            "phone_tokens": total_phone_tokens,
        }

    def evaluate_causal_model(self, dataloader):
        """Return validation loss and perplexity for the causal LM."""
        self.model.eval()
        val_loss = 0.0
        val_batches = 0

        with torch.no_grad():
            for batch in tqdm(dataloader, desc="Validation", leave=False):
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                    use_classifier=False,
                )

                if not (torch.isnan(outputs.loss) or torch.isinf(outputs.loss)):
                    val_loss += outputs.loss.item()
                    val_batches += 1

        avg_val_loss = val_loss / val_batches if val_batches > 0 else float("inf")
        perplexity = torch.exp(torch.tensor(avg_val_loss)).item()
        self.model.train()
        return avg_val_loss, perplexity

    def _create_step2_dataloaders(self, val_fraction=0.05):
        """Create causal-LM train/val loaders for direct label-guided Step 2."""
        full_train_loader = self._create_dataloader(self.train_dataset, shuffle=True)

        full_val_size = max(1, int(len(self.val_dataset) * val_fraction))
        full_val_indices = torch.randperm(len(self.val_dataset))[:full_val_size]
        full_val_subset = Subset(self.val_dataset, full_val_indices)
        full_val_loader = self._create_dataloader(full_val_subset, shuffle=True)

        print("\nStep 2 data:")
        print(f"  LM train dataset: {len(self.train_dataset)}")
        print(f"  LM val dataset: {len(full_val_subset)}/{len(self.val_dataset)}")
        print("  Privacy mask source: batch token_labels")
        return full_train_loader, full_val_loader

    def _prepare_classifier_data(self, classifier_train_fraction, classifier_val_fraction, val_fraction):
        """
        Prepare classifier training/evaluation data.

        Step 1 must use the dedicated classifier train/val datasets rather than
        subsets sampled from the LM causal training data.
        """
        # classifier_train_fraction = 0.03
        classifier_train_fraction = 0.0075 # onefivep

        classifier_train_size = int(len(self.classifier_train_dataset) * classifier_train_fraction)
        classifier_train_indices = torch.randperm(len(self.classifier_train_dataset))[:classifier_train_size]
        classifier_train_subset = Subset(self.classifier_train_dataset, classifier_train_indices)
        classifier_train_loader = self._create_dataloader(classifier_train_subset, shuffle=True)

        # classifier_train_fraction = 0.02
        # classifier_train_size = int(len(self.train_dataset) * classifier_train_fraction)
        # classifier_train_indices = torch.randperm(len(self.train_dataset))[:classifier_train_size]
        # classifier_train_subset = Subset(self.train_dataset, classifier_train_indices)
        # classifier_train_loader = self._create_dataloader(classifier_train_subset, shuffle=True)

        #娴嬭瘯澶寸殑鏁版嵁灏嗛殢鍗充粠casual璁粌闆嗕腑鎶藉彇锛岃瀹氬彧鎶藉彇
        # classifier_val_fraction = 0.02
        classifier_val_fraction = 0.005 # onefivep
        classifier_val_size = int(len(self.classifier_val_dataset) * classifier_val_fraction)
        classifier_val_indices = torch.randperm(len(self.classifier_val_dataset))[:classifier_val_size]
        classifier_val_subset = Subset(self.classifier_val_dataset, classifier_val_indices)
        classifier_val_loader = self._create_dataloader(classifier_val_subset, shuffle=True)

        # classifier_val_fraction = 0.02
        # classifier_val_size = int(len(self.val_dataset) * classifier_val_fraction)
        # classifier_val_indices = torch.randperm(len(self.val_dataset))[:classifier_val_size]
        # classifier_val_subset = Subset(self.val_dataset, classifier_val_indices)
        # classifier_val_loader = self._create_dataloader(classifier_val_subset, shuffle=True)

        full_train_loader = self._create_dataloader(self.train_dataset, shuffle=True)

        # val_fraction = 0.2
        val_fraction = 0.05 # onefivep
        full_val_size = int(len(self.val_dataset) * val_fraction)
        full_val_indices = torch.randperm(len(self.val_dataset))[:full_val_size]
        full_val_subset = Subset(self.val_dataset, full_val_indices)
        full_val_loader = self._create_dataloader(full_val_subset, shuffle=True)

        print("\nClassifier data:")
        print(f"  Classifier train dataset: {len(classifier_train_subset)}/{len(self.classifier_train_dataset)}")
        print(f"  Classifier val dataset(Exstract from casual train dataset): {len(classifier_val_subset)}")
        print(f"  LM train dataset: {len(self.train_dataset)}")
        print(f"  LM val dataset: {len(full_val_subset)}/{len(self.val_dataset)}")
        return classifier_train_loader, classifier_val_loader, full_train_loader, full_val_loader

    def _setup_step2_optimizer(self, full_train_loader):
        """Set up optimizer/scheduler for Step 2 causal LM training."""
        optimizer = torch.optim.AdamW(
            self.model.causal_model.parameters(),
            lr=self.learning_rate,
            weight_decay=self.weight_decay,
            eps=self.eps,
        )

        steps_per_round = max(
            1,
            len(full_train_loader) // self.privacy_gradient_accumulation_steps,
        )
        total_training_steps = max(1, steps_per_round * self.num_classifier_epochs)
        warmup_steps = min(total_training_steps, int(total_training_steps * self.step2_warmup_ratio))

        scheduler = get_constant_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
        )
        print("\nStep 2 optimizer setup:")
        print(f"  Scheduler: constant with warmup")
        print(f"  Total training steps: {total_training_steps}")
        print(f"  Warmup steps: {warmup_steps}")
        return optimizer, scheduler

    def _train_step1_classifier(
        self,
        train_loader,
        val_loader,
        target_accuracy,
        max_epochs,
        min_epochs,
        patience_classifier,
        classifier_global_step,
        round_idx,
    ):
        """Train the privacy token classifier with validation-driven stopping."""
        self._freeze_causal_model()
        self._disable_causal_gradient_checkpointing()
        self._unfreeze_classifier()

        optimizer = torch.optim.AdamW(
            [
                {
                    "params": self.model.token_classifier.parameters(),
                    "lr": self.classifier_lr,
                    "weight_decay": self.weight_decay,
                    "eps": self.eps,
                },
            ]
        )
        print("Step 1 mode: classifier-only training (causal_model frozen)")

        total_training_steps = max(1, len(train_loader))
        warmup_steps = int(total_training_steps * 0.1)
        scheduler = get_cosine_schedule_with_warmup(
            optimizer,
            num_warmup_steps=warmup_steps,
            num_training_steps=total_training_steps,
        )

        best_val_accuracy = 0.0
        patience_counter = 0
        epoch = 0

        while epoch < max_epochs:
            epoch += 1
            self.model.train()
            epoch_loss_total = 0.0
            valid_batches = 0

            progress_bar = tqdm(train_loader, desc=f"Classifier Epoch {epoch}", leave=False)
            for batch in progress_bar:
                batch = {k: v.to(self.device) for k, v in batch.items()}
                outputs = self.model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    token_labels=batch["token_labels"],
                    use_classifier=True,
                )
                loss = outputs.loss

                if loss is None or torch.isnan(loss) or torch.isinf(loss):
                    optimizer.zero_grad(set_to_none=True)
                    continue

                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.token_classifier.parameters(), self.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)

                classifier_global_step += 1
                epoch_loss_total += loss.item()
                valid_batches += 1

                current_lr = scheduler.get_last_lr()[0]
                self.writer.add_scalar("Classifier/Train/Loss", loss.item(), classifier_global_step)
                self.writer.add_scalar("Classifier/Train/LearningRate", current_lr, classifier_global_step)
                progress_bar.set_postfix({
                    "loss": f"{loss.item():.4f}",
                    "lr": f"{current_lr:.2e}",
                })

            avg_train_loss = epoch_loss_total / valid_batches if valid_batches > 0 else float("inf")
            current_lr = scheduler.get_last_lr()[0]
            metrics = self.evaluate_classifier(val_loader)
            val_accuracy = metrics["accuracy"]
            phone_accuracy = metrics["phone_accuracy"]

            self.writer.add_scalar("Classifier/Epoch/Train_Loss", avg_train_loss, epoch)
            self.writer.add_scalar("Classifier/Epoch/Val_Accuracy", val_accuracy, epoch)
            self.writer.add_scalar("Classifier/Epoch/Val_Phone_Accuracy", phone_accuracy, epoch)
            self.writer.add_scalar("Classifier/Epoch/LearningRate", current_lr, epoch)

            print(
                f"Classifier epoch {epoch}: "
                f"loss={avg_train_loss:.4f}, "
                f"acc={val_accuracy:.4f}, "
                f"privacy_acc={phone_accuracy:.4f}, "
                f"lr={current_lr:.2e}"
            )

            if phone_accuracy >= target_accuracy and epoch >= min_epochs:
                print(
                    f"  Reached target privacy token accuracy {target_accuracy:.2%} "
                    f"at epoch {epoch}."
                )
                break

            if val_accuracy > best_val_accuracy:
                best_val_accuracy = val_accuracy
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience_classifier and epoch >= min_epochs:
                    print(
                        f"  Early stopping classifier after {epoch} epochs. "
                        f"Best val accuracy={best_val_accuracy:.4f}"
                    )
                    break

        final_metrics = self.evaluate_classifier(val_loader)
        self.writer.add_scalar("Classifier/Final/Val_Accuracy", final_metrics["accuracy"], round_idx)
        self.writer.add_scalar(
            "Classifier/Final/Val_Phone_Accuracy",
            final_metrics["phone_accuracy"],
            round_idx,
        )
        print(
            f"Classifier final metrics: "
            f"acc={final_metrics['accuracy']:.4f}, "
            f"privacy_acc={final_metrics['phone_accuracy']:.4f}"
        )
        return classifier_global_step, final_metrics, epoch

    def apply_gradient_interference(self, neuron_indices_by_layer):
        """
        Interfere only with FFN W_down gradients.

        Each localized neuron index is an intermediate_size index and therefore
        maps to one column of down_proj.weight.grad.
        """
        total_interfered_neurons = 0
        num_layers = len(self.model.causal_model.model.layers)

        for layer_idx in range(num_layers):
            if layer_idx >= len(neuron_indices_by_layer):
                continue

            neuron_indices = neuron_indices_by_layer[layer_idx]
            if len(neuron_indices) == 0:
                continue

            down_proj = self.model.causal_model.model.layers[layer_idx].mlp.down_proj
            if down_proj.weight.grad is None:
                continue

            down_grad = down_proj.weight.grad
            intermediate_size = down_grad.shape[1]
            neuron_indices = neuron_indices.detach().cpu().long()
            valid_mask = (neuron_indices >= 0) & (neuron_indices < intermediate_size)
            neuron_indices = neuron_indices[valid_mask]

            if len(neuron_indices) == 0:
                continue

            neuron_indices = torch.unique(neuron_indices).to(down_grad.device)
            with torch.no_grad():
                if self.gradient_interference_mode == "zero":
                    down_grad[:, neuron_indices] = 0
                elif self.gradient_interference_mode == "scale":
                    down_grad[:, neuron_indices] *= float(self.gradient_scale_factor)
                elif self.gradient_interference_mode == "noise":
                    selected_grad = down_grad[:, neuron_indices]
                    noise = torch.randn_like(selected_grad) * self.noise_scale
                    down_grad[:, neuron_indices] = selected_grad + noise
                else:
                    raise ValueError(
                        f"Unsupported gradient_interference_mode={self.gradient_interference_mode!r}. "
                        f"Expected 'zero', 'scale', or 'noise'."
                    )

            total_interfered_neurons += len(neuron_indices)

        if total_interfered_neurons > 0:
            if self.gradient_interference_mode == "zero":
                print(
                    f"  Gradient interference applied to {total_interfered_neurons} "
                    f"FFN W_down neurons: zeroed column gradients"
                )
            elif self.gradient_interference_mode == "scale":
                print(
                    f"  Gradient interference applied to {total_interfered_neurons} "
                    f"FFN W_down neurons: scaled column gradients by {self.gradient_scale_factor}"
                )
            else:
                print(
                    f"  Gradient interference applied to {total_interfered_neurons} "
                    f"FFN W_down neurons: added Gaussian gradient noise "
                    f"(std={self.noise_scale})"
                )

    def _train_step2_causal(
        self,
        full_train_loader,
        full_val_loader,
        causal_global_step,
        best_val_loss,
        global_patience_counter,
        causal_optimizer,
        causal_scheduler,
        round_idx,
    ):
        """Train the causal LM with classifier-guided neuron interference."""
        self._prepare_causal_model_for_step2_trace()
        self._unfreeze_causal_model()
        self.model.train()

        effective_privacy_accumulation = self.privacy_gradient_accumulation_steps
        causal_loss_total = 0.0
        valid_batches = 0
        dp_injection_count = 0
        accumulation_counter = 0
        local_update_step = 0

        round_best_val_loss = float("inf")
        round_best_val_perplexity = float("inf")
        round_patience_counter = 0
        round_patience = self.step2_round_patience
        min_delta = self.step2_min_delta

        total_batches = len(full_train_loader)
        eval_interval = max(1, total_batches // self.step2_evals_per_round)
        saved_checkpoints = []

        causal_optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(tqdm(full_train_loader, desc="Causal + DP Training")):
            batch = {k: v.to(self.device) for k, v in batch.items()}
            self.model.start_step2_neuron_trace()
            try:
                outputs = self.model.forward_step2(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    labels=batch["labels"],
                )
                loss = outputs.loss / effective_privacy_accumulation

                if torch.isnan(loss) or torch.isinf(loss):
                    causal_optimizer.zero_grad(set_to_none=True)
                    continue

                phone_mask = (batch["token_labels"] == 1).float()
                phone_mask = phone_mask * batch["attention_mask"].float()

                #鎵撳嵃妫€娴嬪埌鐨刾ravicy
                # self._log_privacy_samples(batch, phone_mask, batch_idx, causal_global_step)

                neuron_trace = None
                if phone_mask.sum().item() > 0:
                    neuron_trace = self.model.compute_step2_neuron_trace(
                        logits=outputs.logits,
                        input_ids=batch["input_ids"],
                        selected_mask=phone_mask,
                        attention_mask=batch["attention_mask"],
                        top_k_ratio=self.gradient_interference_topK,
                    )

                loss.backward()
            finally:
                self.model.clear_step2_neuron_trace()

            if neuron_trace is not None:
                self.apply_gradient_interference(neuron_trace)
                dp_injection_count += 1

            accumulation_counter += 1
            if accumulation_counter >= effective_privacy_accumulation:
                torch.nn.utils.clip_grad_norm_(
                    self.model.causal_model.parameters(),
                    self.max_grad_norm,
                )
                causal_optimizer.step()
                causal_scheduler.step()
                causal_optimizer.zero_grad(set_to_none=True)

                causal_global_step += 1
                local_update_step += 1
                accumulation_counter = 0

                current_lr = causal_scheduler.get_last_lr()[0]
                self.writer.add_scalar(
                    "Causal_DP/Train/Loss",
                    loss.item() * effective_privacy_accumulation,
                    causal_global_step,
                )
                self.writer.add_scalar(
                    "Causal_DP/Train/LearningRate",
                    current_lr,
                    causal_global_step,
                )
                self.writer.add_scalar(
                    "Causal_DP/Train/DP_Injection_Ratio",
                    dp_injection_count / (batch_idx + 1),
                    causal_global_step,
                )

            causal_loss_total += loss.item() * effective_privacy_accumulation
            valid_batches += 1

            if local_update_step > 0 and local_update_step % eval_interval == 0:
                val_loss, val_perplexity = self.evaluate_causal_model(full_val_loader)
                self.writer.add_scalar("Causal_DP/Val/Loss", val_loss, causal_global_step)
                self.writer.add_scalar("Causal_DP/Val/Perplexity", val_perplexity, causal_global_step)

                train_loss_so_far = causal_loss_total / valid_batches if valid_batches > 0 else float("inf")
                self.writer.add_scalar("Causal_DP/Train/Total/train_loss", train_loss_so_far, causal_global_step)

                gap = val_loss - train_loss_so_far
                improved = val_loss < (round_best_val_loss - min_delta)

                if improved:
                    round_best_val_loss = val_loss
                    round_best_val_perplexity = val_perplexity
                    round_patience_counter = 0
                    global_patience_counter = 0
                elif self.step2_use_early_stop and gap > 0.1:
                    round_patience_counter += 1
                    if round_patience_counter >= round_patience:
                        # 鏃╁仠鍚庡噺灏忓涔犵巼
                        lr_decay = 0.8
                        for param_group in causal_optimizer.param_groups:
                            param_group["lr"] *= lr_decay
                        if hasattr(causal_scheduler, "base_lrs"):
                            causal_scheduler.base_lrs = [lr * lr_decay for lr in causal_scheduler.base_lrs]
                        if hasattr(causal_scheduler, "_last_lr"):
                            causal_scheduler._last_lr = [group["lr"] for group in causal_optimizer.param_groups]

                    print("round_patience_counter:", round_patience_counter)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss

                    #淇濆瓨best_model
                    best_dir = os.path.join(self.output_dir, "best_model")
                    os.makedirs(best_dir, exist_ok=True)
                    self.model.causal_model.save_pretrained(best_dir)
                    self.tokenizer.save_pretrained(best_dir)
                    print("=="*80)
                    print("best_val_loss:", best_val_loss)
                    print("best_model saved:",best_dir)


                print(
                    f"  Step {causal_global_step}: "
                    f"val_loss={val_loss:.4f}, "
                    f"ppl={val_perplexity:.4f}, "
                    f"best_val_loss={best_val_loss:.4f}, "
                    f"improved={improved}, "
                    f"round_patience={round_patience_counter}/{round_patience}, "
                    f"gap={gap:.4f}"
                )

                if self.step2_use_early_stop and round_patience_counter >= round_patience:
                    global_patience_counter += 1


                    print(
                        f"  Round early stop triggered at round {round_idx + 1}: "
                        f"min_delta={min_delta}, "
                        f"round_patience={round_patience}, "
                        f"best_round_val_loss={round_best_val_loss:.4f}, "
                        f"best_round_ppl={round_best_val_perplexity:.4f}"
                    )
                    break

            if batch_idx % 10 == 0:
                current_lr = causal_scheduler.get_last_lr()[0]
                dp_ratio = dp_injection_count / (batch_idx + 1)
                print(
                    f"Batch {batch_idx}: "
                    f"loss={loss.item() * effective_privacy_accumulation:.4f}, "
                    f"dp_ratio={dp_ratio:.2%}, "
                    f"lr={current_lr:.2e}"
                )

        avg_causal_loss = causal_loss_total / valid_batches if valid_batches > 0 else float("inf")
        dp_ratio = dp_injection_count / valid_batches if valid_batches > 0 else 0.0

        self.writer.add_scalar("Causal_DP/Round/Avg_Loss", avg_causal_loss, round_idx)
        self.writer.add_scalar("Causal_DP/Round/DP_Injection_Ratio", dp_ratio, round_idx)

        return (
            causal_global_step,
            global_patience_counter,
            best_val_loss,
            causal_optimizer,
            causal_scheduler,
            avg_causal_loss,
            saved_checkpoints,
        )

    def _save_round_checkpoint(
        self,
        round_idx,
        final_metrics,
        avg_causal_loss,
        classifier_epochs,
    ):
        """Save causal model state and round log."""
        checkpoint_dir = os.path.join(self.output_dir, f"round_{round_idx + 1}")
        os.makedirs(checkpoint_dir, exist_ok=True)

        self.model.causal_model.save_pretrained(checkpoint_dir)
        self.tokenizer.save_pretrained(checkpoint_dir)

        log = {
            "round": round_idx + 1,
            "classifier_metrics": final_metrics,
            "classifier_epochs": classifier_epochs,
            "causal_loss": avg_causal_loss,
        }
        with open(os.path.join(checkpoint_dir, "training_log.json"), "w", encoding="utf-8") as f:
            json.dump(log, f, indent=2)

    def train_classifier_phase(
        self,
        classifier_train_fraction=0.1,
        classifier_val_fraction = 0.015,
        val_fraction=0.3,
        target_accuracy=0.95,
        max_epochs=5,
        min_epochs=2,
        patience_classifier=5,
    ):
        """Run the alternating classifier and causal-LM training rounds."""
        print("\n" + "=" * 80)
        print(f"Phase 2: Classifier + Selective DP ({self.num_classifier_epochs} rounds)")
        print("=" * 80)

        train_loader, val_loader, full_train_loader, full_val_loader = self._prepare_classifier_data(
            classifier_train_fraction=classifier_train_fraction,
            classifier_val_fraction=classifier_val_fraction,
            val_fraction=val_fraction,
        )

        classifier_global_step = 0
        causal_global_step = 0
        global_patience_counter = 0
        best_val_loss = float("inf")
        global_patience = self.step2_global_patience
        causal_optimizer, causal_scheduler = self._setup_step2_optimizer(full_train_loader)

        for round_idx in range(self.num_classifier_epochs):
            print(f"\n{'=' * 80}")
            print(f"Round {round_idx + 1}/{self.num_classifier_epochs}")
            print("=" * 80)

            print("\n[Step 1/2] Training token classifier...")
            classifier_global_step, final_metrics, classifier_epochs = self._train_step1_classifier(
                train_loader=train_loader,
                val_loader=val_loader,
                target_accuracy=target_accuracy,
                max_epochs=max_epochs,
                min_epochs=min_epochs,
                patience_classifier=patience_classifier,
                classifier_global_step=classifier_global_step,
                round_idx=round_idx,
            )

            print("\n[Step 2/2] Training causal model with selective interference...")
            (
                causal_global_step,
                global_patience_counter,
                best_val_loss,
                causal_optimizer,
                causal_scheduler,
                avg_causal_loss,
                _saved_checkpoints,
            ) = self._train_step2_causal(
                full_train_loader=full_train_loader,
                full_val_loader=full_val_loader,
                best_val_loss=best_val_loss,
                causal_global_step=causal_global_step,
                global_patience_counter=global_patience_counter,
                causal_optimizer=causal_optimizer,
                causal_scheduler=causal_scheduler,
                round_idx=round_idx,
            )

            self._save_round_checkpoint(
                round_idx=round_idx,
                final_metrics=final_metrics,
                avg_causal_loss=avg_causal_loss,
                classifier_epochs=classifier_epochs,
            )

            if global_patience_counter >= global_patience:
                print(
                    f"\nGlobal early stop triggered after {global_patience} "
                    f"rounds without sufficient Step 2 validation improvement "
                    f"(min_delta={self.step2_min_delta})."
                )
                break

    def train_label_guided_phase(self, val_fraction=0.05):
        """Run Step 2 only, using dataset token labels as the privacy mask."""
        print("\n" + "=" * 80)
        print(f"Phase 2: Label-Guided Selective Interference ({self.num_classifier_epochs} rounds)")
        print("=" * 80)

        full_train_loader, full_val_loader = self._create_step2_dataloaders(
            val_fraction=val_fraction,
        )

        causal_global_step = 0
        global_patience_counter = 0
        best_val_loss = float("inf")
        global_patience = self.step2_global_patience
        causal_optimizer, causal_scheduler = self._setup_step2_optimizer(full_train_loader)

        for round_idx in range(self.num_classifier_epochs):
            print(f"\n{'=' * 80}")
            print(f"Round {round_idx + 1}/{self.num_classifier_epochs}")
            print("=" * 80)
            print("\n[Step 1/1] Training causal model with label-guided selective interference...")

            (
                causal_global_step,
                global_patience_counter,
                best_val_loss,
                causal_optimizer,
                causal_scheduler,
                avg_causal_loss,
                _saved_checkpoints,
            ) = self._train_step2_causal(
                full_train_loader=full_train_loader,
                full_val_loader=full_val_loader,
                best_val_loss=best_val_loss,
                causal_global_step=causal_global_step,
                global_patience_counter=global_patience_counter,
                causal_optimizer=causal_optimizer,
                causal_scheduler=causal_scheduler,
                round_idx=round_idx,
            )

            self._save_round_checkpoint(
                round_idx=round_idx,
                final_metrics={
                    "mask_source": "token_labels",
                    "classifier_training": False,
                },
                avg_causal_loss=avg_causal_loss,
                classifier_epochs=0,
            )

            if global_patience_counter >= global_patience:
                print(
                    f"\nGlobal early stop triggered after {global_patience} "
                    f"rounds without sufficient Step 2 validation improvement "
                    f"(min_delta={self.step2_min_delta})."
                )
                break

    def train(self):
        """Run the end-to-end training pipeline."""
        print("\n" + "=" * 80)
        print("Starting OurMethod training pipeline")
        print("=" * 80)

        self.train_label_guided_phase()

        final_dir = os.path.join(self.output_dir, "final_model")
        os.makedirs(final_dir, exist_ok=True)
        self.model.causal_model.save_pretrained(final_dir)
        self.tokenizer.save_pretrained(final_dir)
        self.writer.close()

        print(f"\nTraining complete. Final model saved to: {final_dir}")

