"""
Official-style Opacus training entry point with LoRA adapters.

This package is intentionally separate from DPTraining so full-parameter DP-SGD
and DP-LoRA experiments can be run and compared independently.
"""

from __future__ import annotations

import argparse
import json
import math
import os
from contextlib import nullcontext
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
from transformers import AutoModelForCausalLM, AutoTokenizer

try:
    from opacus import PrivacyEngine
    from opacus.utils.batch_memory_manager import BatchMemoryManager
except ImportError as exc:  # pragma: no cover - external dependency
    PrivacyEngine = None
    BatchMemoryManager = None
    _OPACUS_IMPORT_ERROR = exc
else:
    _OPACUS_IMPORT_ERROR = None

try:
    from peft import LoraConfig, TaskType, get_peft_model
except ImportError as exc:  # pragma: no cover - external dependency
    LoraConfig = None
    TaskType = None
    get_peft_model = None
    _PEFT_IMPORT_ERROR = exc
else:
    _PEFT_IMPORT_ERROR = None


PROJECT_DIR = Path(__file__).resolve().parents[1]
DEFAULT_DATA_DIR = PROJECT_DIR / "data" / "Enron_Dataset" / "data_one_twentieth" / "dataset"
DEFAULT_MODEL_DIR = PROJECT_DIR / "modelscope_cache" / "Qwen" / "Qwen2.5-0.5B"
DEFAULT_OUTPUT_DIR = PROJECT_DIR / "Trainedmodels" / "Qwen2.5-0.5B-DP-LoRA"


class JsonlCausalLMDataset(Dataset):
    def __init__(self, jsonl_path: Path):
        self.jsonl_path = Path(jsonl_path)
        if not self.jsonl_path.exists():
            raise FileNotFoundError(f"Missing dataset file: {self.jsonl_path}")
        self.samples: List[Dict[str, List[int]]] = []
        with self.jsonl_path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    self.samples.append(json.loads(line))

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        item = self.samples[idx]
        input_ids = torch.tensor(item["input_ids"], dtype=torch.long)
        attention_mask = torch.tensor(item["attention_mask"], dtype=torch.long)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        return input_ids, attention_mask, labels


def collate_batch(batch):
    input_ids = torch.stack([sample[0] for sample in batch])
    attention_mask = torch.stack([sample[1] for sample in batch])
    labels = torch.stack([sample[2] for sample in batch])
    return input_ids, attention_mask, labels


def is_empty_batch(batch) -> bool:
    if not batch:
        return True
    first = batch[0]
    return not isinstance(first, torch.Tensor) or first.size(0) == 0


def maybe_sample_eval_dataset(dataset: Dataset, max_eval_samples: Optional[int], seed: int) -> Dataset:
    if max_eval_samples is None or max_eval_samples <= 0 or max_eval_samples >= len(dataset):
        return dataset
    generator = torch.Generator()
    generator.manual_seed(seed)
    indices = torch.randperm(len(dataset), generator=generator)[:max_eval_samples].tolist()
    return Subset(dataset, indices)


def unwrap_model(model):
    if hasattr(model, "_module"):
        return model._module
    if hasattr(model, "module"):
        return model.module
    return model


def causal_lm_stats(logits: torch.Tensor, labels: torch.Tensor) -> Tuple[float, int, int]:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()
    valid_mask = shift_labels != -100
    tokens = int(valid_mask.sum().item())
    if tokens == 0:
        return 0.0, 0, 0
    loss_sum = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        ignore_index=-100,
        reduction="sum",
    ).item()
    predictions = shift_logits.argmax(dim=-1)
    correct = int(((predictions == shift_labels) & valid_mask).sum().item())
    return float(loss_sum), correct, tokens


def get_epsilon_or_none(privacy_engine, delta: float, global_step: int) -> Optional[float]:
    if global_step <= 0:
        return 0.0
    try:
        epsilon = float(privacy_engine.get_epsilon(delta=delta))
    except Exception as exc:
        print(f"Warning: could not compute epsilon at step {global_step}: {exc}")
        return None
    if not math.isfinite(epsilon):
        print(f"Warning: non-finite epsilon at step {global_step}: {epsilon}")
        return None
    return epsilon


@torch.no_grad()
def evaluate(model, data_loader, device):
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_tokens = 0
    for batch in tqdm(data_loader, desc="Validation", leave=False):
        input_ids, attention_mask, _ = (tensor.to(device) for tensor in batch)
        labels = input_ids.clone()
        labels[attention_mask == 0] = -100
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )
        loss_sum, correct, tokens = causal_lm_stats(outputs.logits, labels)
        total_loss += loss_sum
        total_correct += correct
        total_tokens += tokens
    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(avg_loss) if avg_loss < 50 else float("inf")
    acc = total_correct / max(1, total_tokens)
    model.train()
    return avg_loss, ppl, acc


def save_checkpoint(model, tokenizer, output_dir: Path, name: str, extra: Dict):
    checkpoint_dir = output_dir / name
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    base_model = unwrap_model(model)
    base_model.save_pretrained(checkpoint_dir)
    tokenizer.save_pretrained(checkpoint_dir)
    with (checkpoint_dir / "training_log.json").open("w", encoding="utf-8") as handle:
        json.dump(extra, handle, indent=2, ensure_ascii=False)
    return checkpoint_dir


def build_lr_scheduler(optimizer, total_training_steps: int, warmup_steps: int, scheduler_name: str):
    if scheduler_name == "none":
        return None
    if scheduler_name != "cosine":
        raise ValueError(f"Unsupported scheduler: {scheduler_name}")

    total_training_steps = max(1, total_training_steps)
    warmup_steps = max(0, min(warmup_steps, total_training_steps - 1))

    def lr_lambda(current_step: int) -> float:
        if warmup_steps > 0 and current_step < warmup_steps:
            return float(current_step) / float(max(1, warmup_steps))
        progress = float(current_step - warmup_steps) / float(max(1, total_training_steps - warmup_steps))
        return max(0.0, 0.5 * (1.0 + math.cos(math.pi * progress)))

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def make_private_compat(
    privacy_engine,
    *,
    module,
    optimizer,
    data_loader,
    noise_multiplier=None,
    target_epsilon=None,
    target_delta=None,
    epochs=None,
    max_grad_norm=None,
    poisson_sampling=True,
):
    common_kwargs = dict(
        module=module,
        optimizer=optimizer,
        data_loader=data_loader,
        max_grad_norm=max_grad_norm,
        poisson_sampling=poisson_sampling,
        wrap_model=False,
        rand_on_empty=True,
    )
    try:
        if target_epsilon is None:
            return privacy_engine.make_private(
                noise_multiplier=noise_multiplier,
                **common_kwargs,
            )
        return privacy_engine.make_private_with_epsilon(
            target_epsilon=target_epsilon,
            target_delta=target_delta,
            epochs=epochs,
            **common_kwargs,
        )
    except TypeError as exc:
        if "rand_on_empty" not in str(exc):
            raise
        print("Warning: installed Opacus does not support rand_on_empty; retrying without it.")
        common_kwargs.pop("rand_on_empty", None)
        if target_epsilon is None:
            return privacy_engine.make_private(
                noise_multiplier=noise_multiplier,
                **common_kwargs,
            )
        return privacy_engine.make_private_with_epsilon(
            target_epsilon=target_epsilon,
            target_delta=target_delta,
            epochs=epochs,
            **common_kwargs,
        )


def comma_list(value: str) -> List[str]:
    return [item.strip() for item in value.split(",") if item.strip()]


def count_parameters(model) -> Tuple[int, int]:
    total = sum(parameter.numel() for parameter in model.parameters())
    trainable = sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad)
    return total, trainable


def optimizer_step_was_skipped(optimizer) -> bool:
    if hasattr(optimizer, "_is_last_step_skipped"):
        value = optimizer._is_last_step_skipped
        return bool(value() if callable(value) else value)
    if hasattr(optimizer, "step_was_skipped"):
        value = optimizer.step_was_skipped
        return bool(value() if callable(value) else value)
    return False


def parse_args():
    parser = argparse.ArgumentParser(description="Official-style Opacus LoRA fine-tuning script")
    parser.add_argument("--data_dir", type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument("--model_dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--output_dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--train_file", type=str, default="train_labeled.jsonl")
    parser.add_argument("--val_file", type=str, default="valid_labeled.jsonl")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--max_physical_batch_size", type=int, default=1)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--adam_eps", type=float, default=1e-8)
    parser.add_argument("--scheduler", type=str, choices=["cosine", "none"], default="cosine")
    parser.add_argument("--warmup_ratio", type=float, default=0.03)
    parser.add_argument("--warmup_steps", type=int, default=None)
    parser.add_argument("--noise_multiplier", type=float, default=0.6)
    parser.add_argument("--max_grad_norm", type=float, default=2.0)
    parser.add_argument("--target_epsilon", type=float, default=None)
    parser.add_argument("--delta", type=float, default=1e-5)
    parser.add_argument("--accountant", type=str, default="rdp")
    parser.add_argument("--poisson_sampling", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--max_eval_samples", type=int, default=5000)
    parser.add_argument("--eval_seed", type=int, default=42)
    parser.add_argument("--eval_every_steps", type=int, default=1000)
    parser.add_argument("--epsilon_every_steps", type=int, default=100)
    parser.add_argument("--lora_r", type=int, default=8)
    parser.add_argument("--lora_alpha", type=int, default=16)
    parser.add_argument("--lora_dropout", type=float, default=0.05)
    parser.add_argument(
        "--lora_target_modules",
        type=comma_list,
        default=comma_list("q_proj,k_proj,v_proj,o_proj,gate_proj,up_proj,down_proj"),
    )
    parser.add_argument("--gradient_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main():
    if PrivacyEngine is None:
        raise ImportError(
            "Opacus is required but not installed.\n"
            f"Original import error: {_OPACUS_IMPORT_ERROR}"
        )
    if LoraConfig is None:
        raise ImportError(
            "peft is required for DPTraining_LoRA but not installed.\n"
            f"Original import error: {_PEFT_IMPORT_ERROR}"
        )

    args = parse_args()
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    os.environ["HF_DATASETS_OFFLINE"] = "1"
    os.environ["TOKENIZERS_PARALLELISM"] = "false"

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    train_path = args.data_dir / args.train_file
    val_path = args.data_dir / args.val_file
    if not train_path.exists():
        raise FileNotFoundError(f"Train file not found: {train_path}")
    if not val_path.exists():
        raise FileNotFoundError(f"Validation file not found: {val_path}")
    if not args.model_dir.exists():
        raise FileNotFoundError(f"Model directory not found: {args.model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(
        args.model_dir,
        local_files_only=True,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        args.model_dir,
        local_files_only=True,
        trust_remote_code=True,
    )
    model.config.use_cache = False

    if args.gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    if args.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()

    lora_config = LoraConfig(
        task_type=TaskType.CAUSAL_LM,
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=args.lora_target_modules,
        bias="none",
    )
    model = get_peft_model(model, lora_config)
    if args.gradient_checkpointing and hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    model.to(device)
    model.train()

    total_params, trainable_params = count_parameters(model)
    print(f"Trainable parameters: {trainable_params:,} / {total_params:,} ({trainable_params / total_params:.4%})")
    if hasattr(model, "print_trainable_parameters"):
        model.print_trainable_parameters()

    train_dataset = JsonlCausalLMDataset(train_path)
    val_dataset = JsonlCausalLMDataset(val_path)
    eval_dataset = maybe_sample_eval_dataset(
        dataset=val_dataset,
        max_eval_samples=args.max_eval_samples,
        seed=args.eval_seed,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_batch,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    val_loader = DataLoader(
        eval_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_batch,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )

    optimizer = torch.optim.AdamW(
        [parameter for parameter in model.parameters() if parameter.requires_grad],
        lr=args.lr,
        weight_decay=args.weight_decay,
        eps=args.adam_eps,
    )

    privacy_engine = PrivacyEngine(accountant=args.accountant)
    privacy_hooks = None
    if args.target_epsilon is None:
        privacy_hooks, optimizer, train_loader = make_private_compat(
            privacy_engine,
            module=model,
            optimizer=optimizer,
            data_loader=train_loader,
            noise_multiplier=args.noise_multiplier,
            max_grad_norm=args.max_grad_norm,
            poisson_sampling=args.poisson_sampling,
        )
        solved_noise = args.noise_multiplier
    else:
        privacy_hooks, optimizer, train_loader = make_private_compat(
            privacy_engine,
            module=model,
            optimizer=optimizer,
            data_loader=train_loader,
            target_epsilon=args.target_epsilon,
            target_delta=args.delta,
            epochs=args.epochs,
            max_grad_norm=args.max_grad_norm,
            poisson_sampling=args.poisson_sampling,
        )
        solved_noise = float(getattr(optimizer, "noise_multiplier", args.noise_multiplier))

    total_training_steps = max(1, len(train_loader) * args.epochs)
    steps_per_epoch = len(train_loader)
    mid_epoch_evals_per_epoch = (
        steps_per_epoch // args.eval_every_steps
        if args.eval_every_steps > 0
        else 0
    )
    warmup_steps = (
        int(total_training_steps * args.warmup_ratio)
        if args.warmup_steps is None
        else args.warmup_steps
    )
    warmup_steps = max(0, min(warmup_steps, total_training_steps - 1))
    scheduler = build_lr_scheduler(
        optimizer=optimizer,
        total_training_steps=total_training_steps,
        warmup_steps=warmup_steps,
        scheduler_name=args.scheduler,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=args.output_dir / "tensorboard")
    print(f"TensorBoard logs: {args.output_dir / 'tensorboard'}")
    print(f"Train samples: {len(train_dataset)}")
    print(f"Val samples: {len(val_dataset)}")
    print(f"Eval samples: {len(eval_dataset)}")
    print(f"Eval seed: {args.eval_seed}")
    print(f"Learning rate: {args.lr}")
    print(f"Scheduler: {args.scheduler}")
    print(f"Logical steps per epoch: {steps_per_epoch}")
    print(f"Total training steps: {total_training_steps}")
    print(f"Warmup steps: {warmup_steps}")
    print(f"Eval every steps: {args.eval_every_steps}")
    print(f"Planned mid-epoch evals per epoch: {mid_epoch_evals_per_epoch}")
    if args.eval_every_steps > 0 and mid_epoch_evals_per_epoch == 0:
        print(
            "Warning: eval_every_steps is larger than logical steps per epoch; "
            "TensorBoard validation metrics will update only at startup and epoch end."
        )
    print(f"Noise multiplier: {solved_noise}")
    print(f"Max grad norm: {args.max_grad_norm}")
    print(f"Delta: {args.delta}")
    print(f"LoRA r: {args.lora_r}")
    print(f"LoRA alpha: {args.lora_alpha}")
    print(f"LoRA dropout: {args.lora_dropout}")
    print(f"LoRA target modules: {','.join(args.lora_target_modules)}")
    print(f"Gradient checkpointing: {args.gradient_checkpointing}")
    print(f"Max physical batch size: {args.max_physical_batch_size}")

    global_step = 0
    best_val_loss = float("inf")
    history = []

    try:
        init_val_loss, init_val_ppl, init_val_acc = evaluate(model, val_loader, device)
        writer.add_scalar("DP_LoRA/Val/Loss", init_val_loss, global_step)
        writer.add_scalar("DP_LoRA/Val/Perplexity", init_val_ppl, global_step)
        writer.add_scalar("DP_LoRA/Val/Accuracy", init_val_acc, global_step)
        epsilon = get_epsilon_or_none(privacy_engine, args.delta, global_step)
        if epsilon is not None:
            writer.add_scalar("DP_LoRA/Privacy/Epsilon", epsilon, global_step)
        best_val_loss = init_val_loss
        epsilon_text = "unknown" if epsilon is None else f"{epsilon:.4f}"
        print(
            f"Initial validation: loss={init_val_loss:.4f}, ppl={init_val_ppl:.4f}, "
            f"acc={init_val_acc:.4f}, epsilon={epsilon_text}"
        )

        for epoch in range(args.epochs):
            model.train()
            running_loss = 0.0
            running_correct = 0
            running_tokens = 0
            if args.max_physical_batch_size > 0:
                batch_context = BatchMemoryManager(
                    data_loader=train_loader,
                    max_physical_batch_size=args.max_physical_batch_size,
                    optimizer=optimizer,
                )
            else:
                batch_context = nullcontext(train_loader)

            with batch_context as memory_safe_train_loader:
                pbar = tqdm(memory_safe_train_loader, desc=f"DP-LoRA Epoch {epoch + 1}", leave=False)
                for batch in pbar:
                    if is_empty_batch(batch):
                        continue
                    input_ids, attention_mask, _ = (tensor.to(device) for tensor in batch)
                    labels = input_ids.clone()
                    labels[attention_mask == 0] = -100
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                    )
                    loss_sum, correct, tokens = causal_lm_stats(outputs.logits.detach(), labels)
                    if tokens == 0:
                        loss = outputs.logits.sum() * 0.0
                    else:
                        shift_logits = outputs.logits[:, :-1, :].contiguous()
                        shift_labels = labels[:, 1:].contiguous()
                        loss = F.cross_entropy(
                            shift_logits.view(-1, shift_logits.size(-1)),
                            shift_labels.view(-1),
                            ignore_index=-100,
                        )
                    if not torch.isfinite(loss):
                        optimizer.zero_grad(set_to_none=True)
                        continue

                    loss.backward()
                    optimizer.step()
                    step_was_skipped = optimizer_step_was_skipped(optimizer)
                    if scheduler is not None and not step_was_skipped:
                        scheduler.step()
                    optimizer.zero_grad(set_to_none=True)

                    running_loss += loss_sum
                    running_correct += correct
                    running_tokens += tokens

                    train_loss = running_loss / max(1, running_tokens)
                    train_acc = running_correct / max(1, running_tokens)
                    if step_was_skipped:
                        pbar.set_postfix(loss=f"{train_loss:.4f}", acc=f"{train_acc:.4f}", eps="...")
                        continue

                    global_step += 1
                    should_check_epsilon = (
                        args.epsilon_every_steps > 0
                        and global_step % args.epsilon_every_steps == 0
                    )
                    epsilon = (
                        get_epsilon_or_none(privacy_engine, args.delta, global_step)
                        if should_check_epsilon
                        else None
                    )

                    writer.add_scalar("DP_LoRA/Train/Loss", train_loss, global_step)
                    writer.add_scalar("DP_LoRA/Train/Accuracy", train_acc, global_step)
                    writer.add_scalar("DP_LoRA/Train/LearningRate", optimizer.param_groups[0]["lr"], global_step)
                    if epsilon is not None:
                        writer.add_scalar("DP_LoRA/Privacy/Epsilon", epsilon, global_step)
                    epsilon_text = "..." if epsilon is None else f"{epsilon:.2f}"
                    pbar.set_postfix(loss=f"{train_loss:.4f}", acc=f"{train_acc:.4f}", eps=epsilon_text)

                    if args.eval_every_steps > 0 and global_step % args.eval_every_steps == 0:
                        val_loss, val_ppl, val_acc = evaluate(model, val_loader, device)
                        writer.add_scalar("DP_LoRA/Val/Loss", val_loss, global_step)
                        writer.add_scalar("DP_LoRA/Val/Perplexity", val_ppl, global_step)
                        writer.add_scalar("DP_LoRA/Val/Accuracy", val_acc, global_step)
                        if epsilon is None:
                            epsilon = get_epsilon_or_none(privacy_engine, args.delta, global_step)
                        if epsilon is not None:
                            writer.add_scalar("DP_LoRA/Privacy/Epsilon", epsilon, global_step)
                        epsilon_text = "unknown" if epsilon is None else f"{epsilon:.4f}"
                        print(
                            f"Step {global_step}: val_loss={val_loss:.4f}, val_ppl={val_ppl:.4f}, "
                            f"val_acc={val_acc:.4f}, epsilon={epsilon_text}"
                        )

            epoch_loss = running_loss / max(1, running_tokens)
            epoch_acc = running_correct / max(1, running_tokens)
            epsilon = get_epsilon_or_none(privacy_engine, args.delta, global_step)
            val_loss, val_ppl, val_acc = evaluate(model, val_loader, device)

            writer.add_scalar("DP_LoRA/Epoch/Avg_Loss", epoch_loss, epoch + 1)
            writer.add_scalar("DP_LoRA/Epoch/Avg_Accuracy", epoch_acc, epoch + 1)
            if epsilon is not None:
                writer.add_scalar("DP_LoRA/Epoch/Epsilon", epsilon, epoch + 1)
            writer.add_scalar("DP_LoRA/Val/Loss", val_loss, global_step)
            writer.add_scalar("DP_LoRA/Val/Perplexity", val_ppl, global_step)
            writer.add_scalar("DP_LoRA/Val/Accuracy", val_acc, global_step)

            epsilon_text = "unknown" if epsilon is None else f"{epsilon:.4f}"
            print(
                f"Epoch {epoch + 1}/{args.epochs}: train_loss={epoch_loss:.4f}, "
                f"train_acc={epoch_acc:.4f}, val_loss={val_loss:.4f}, "
                f"val_ppl={val_ppl:.4f}, val_acc={val_acc:.4f}, epsilon={epsilon_text}"
            )

            history.append(
                {
                    "epoch": epoch + 1,
                    "global_step": global_step,
                    "train_loss": epoch_loss,
                    "train_accuracy": epoch_acc,
                    "val_loss": val_loss,
                    "val_perplexity": val_ppl,
                    "val_accuracy": val_acc,
                    "epsilon": epsilon,
                    "delta": args.delta,
                    "noise_multiplier": solved_noise,
                    "trainable_parameters": trainable_params,
                    "total_parameters": total_params,
                }
            )

            save_checkpoint(
                model,
                tokenizer,
                args.output_dir,
                f"round_{epoch + 1}",
                history[-1],
            )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                save_checkpoint(
                    model,
                    tokenizer,
                    args.output_dir,
                    "best_model",
                    history[-1],
                )

            writer.flush()

        final_log = {
            "train_file": str(train_path),
            "val_file": str(val_path),
            "val_samples": len(val_dataset),
            "eval_samples": len(eval_dataset),
            "max_eval_samples": args.max_eval_samples,
            "eval_seed": args.eval_seed,
            "model_dir": str(args.model_dir),
            "epochs": args.epochs,
            "batch_size": args.batch_size,
            "max_physical_batch_size": args.max_physical_batch_size,
            "lr": args.lr,
            "weight_decay": args.weight_decay,
            "adam_eps": args.adam_eps,
            "scheduler": args.scheduler,
            "warmup_ratio": args.warmup_ratio,
            "warmup_steps": warmup_steps,
            "steps_per_epoch": steps_per_epoch,
            "total_training_steps": total_training_steps,
            "eval_every_steps": args.eval_every_steps,
            "planned_mid_epoch_evals_per_epoch": mid_epoch_evals_per_epoch,
            "noise_multiplier": solved_noise,
            "max_grad_norm": args.max_grad_norm,
            "delta": args.delta,
            "target_epsilon": args.target_epsilon,
            "accountant": args.accountant,
            "poisson_sampling": args.poisson_sampling,
            "lora_r": args.lora_r,
            "lora_alpha": args.lora_alpha,
            "lora_dropout": args.lora_dropout,
            "lora_target_modules": args.lora_target_modules,
            "gradient_checkpointing": args.gradient_checkpointing,
            "trainable_parameters": trainable_params,
            "total_parameters": total_params,
            "history": history,
        }
        save_checkpoint(model, tokenizer, args.output_dir, "final_model", final_log)
        with (args.output_dir / "training_summary.json").open("w", encoding="utf-8") as handle:
            json.dump(final_log, handle, indent=2, ensure_ascii=False)
        print(f"\nTraining complete. Final LoRA adapter saved to: {args.output_dir / 'final_model'}")
    finally:
        if privacy_hooks is not None and hasattr(privacy_hooks, "cleanup"):
            privacy_hooks.cleanup()
        writer.close()


if __name__ == "__main__":
    main()
