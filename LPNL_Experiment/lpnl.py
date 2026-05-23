"""Hard-concrete privacy-neuron localization utilities.

The paper learns one binary mask per model neuron and reports privacy neurons
across query/key/value/MLP components.  For Qwen-style decoder blocks this file
implements that granularity as:

* output channels of ``q_proj``, ``k_proj`` and ``v_proj``;
* FFN intermediate channels, applied at the input of ``down_proj``.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
import random
from contextlib import contextmanager
from pathlib import Path
from typing import Iterable, List, Sequence

import torch
import torch.nn.functional as F
from torch import nn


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


def get_nested_attr(root: nn.Module, dotted_path: str):
    current = root
    for part in dotted_path.split("."):
        if not hasattr(current, part):
            return None
        current = getattr(current, part)
    return current


@dataclass
class MaskSpec:
    layer_idx: int
    component: str
    module_path: str
    hook_kind: str
    width: int
    module: nn.Module


def _first_linear(layer: nn.Module, candidates: Sequence[str]):
    for dotted_path in candidates:
        module = get_nested_attr(layer, dotted_path)
        if isinstance(module, nn.Linear):
            return dotted_path, module
    return None, None


def discover_privacy_neuron_specs(
    model: nn.Module,
    target_components: Sequence[str] | None = None,
) -> List[MaskSpec]:
    """Find component-level neuron masks used by the LPNL paper.

    Qwen2-style models expose ``self_attn.q_proj/k_proj/v_proj`` and
    ``mlp.down_proj``.  A few GPT-style fallbacks are included so the helper is
    not unnecessarily tied to one class name.
    """

    components = set(target_components or ("query", "key", "value", "mlp"))
    specs: List[MaskSpec] = []
    layers = get_transformer_layers(model)

    attention_candidates = {
        "query": ("self_attn.q_proj", "attn.attention.q_proj", "attention.q_proj"),
        "key": ("self_attn.k_proj", "attn.attention.k_proj", "attention.k_proj"),
        "value": ("self_attn.v_proj", "attn.attention.v_proj", "attention.v_proj"),
    }

    for layer_idx, layer in enumerate(layers):
        for component, candidates in attention_candidates.items():
            if component not in components:
                continue
            local_path, module = _first_linear(layer, candidates)
            if module is None:
                continue
            specs.append(
                MaskSpec(
                    layer_idx=layer_idx,
                    component=component,
                    module_path=f"layers.{layer_idx}.{local_path}",
                    hook_kind="output",
                    width=int(module.out_features),
                    module=module,
                )
            )

        if "mlp" in components:
            local_path, module = _first_linear(
                layer,
                (
                    "mlp.down_proj",
                    "mlp.c_proj",
                    "mlp.dense_4h_to_h",
                ),
            )
            if module is not None:
                specs.append(
                    MaskSpec(
                        layer_idx=layer_idx,
                        component="mlp",
                        module_path=f"layers.{layer_idx}.{local_path}",
                        hook_kind="input",
                        width=int(module.weight.shape[1]),
                        module=module,
                    )
                )

    if not specs:
        raise AttributeError("Unable to locate query/key/value/MLP mask targets.")

    return specs


def topk_for_width(width: int, ratio: float) -> int:
    return max(1, int(math.floor(width * ratio)))


def hard_concrete_sample(
    log_alpha: torch.Tensor,
    beta: float = 0.025,
    gamma: float = -0.1,
    zeta: float = 1.1,
    training: bool = True,
) -> torch.Tensor:
    if training:
        u = torch.rand_like(log_alpha).clamp_(1e-6, 1.0 - 1e-6)
        s = torch.sigmoid((torch.log(u) - torch.log1p(-u) + log_alpha) / beta)
    else:
        s = torch.sigmoid(log_alpha)
    stretched = s * (zeta - gamma) + gamma
    return stretched.clamp(0.0, 1.0)


def hard_concrete_keep_probability(
    log_alpha: torch.Tensor,
    beta: float = 0.025,
    gamma: float = -0.1,
    zeta: float = 1.1,
) -> torch.Tensor:
    return torch.sigmoid(log_alpha - beta * math.log(-gamma / zeta))


def freeze_parameters(model: nn.Module) -> List[tuple[torch.nn.Parameter, bool]]:
    previous = []
    for param in model.parameters():
        previous.append((param, param.requires_grad))
        param.requires_grad = False
    return previous


def restore_requires_grad(previous: Iterable[tuple[torch.nn.Parameter, bool]]) -> None:
    for param, requires_grad in previous:
        param.requires_grad = requires_grad


@contextmanager
def apply_component_neuron_masks(mask_specs: Sequence[MaskSpec], masks: Sequence[torch.Tensor]):
    handles = []

    def reshape_mask(mask: torch.Tensor, hidden: torch.Tensor) -> torch.Tensor:
        view_shape = [1] * (hidden.dim() - 1) + [-1]
        return mask.to(device=hidden.device, dtype=hidden.dtype).view(*view_shape)

    def make_output_hook(mask_idx: int):
        def hook(module, inputs, output):
            del module, inputs
            if not torch.is_tensor(output):
                return output
            return output * reshape_mask(masks[mask_idx], output)

        return hook

    def make_input_hook(mask_idx: int):
        def hook(module, inputs):
            del module
            hidden = inputs[0]
            return (hidden * reshape_mask(masks[mask_idx], hidden),) + tuple(inputs[1:])

        return hook

    try:
        for mask_idx, spec in enumerate(mask_specs):
            if spec.hook_kind == "output":
                handles.append(spec.module.register_forward_hook(make_output_hook(mask_idx)))
            elif spec.hook_kind == "input":
                handles.append(spec.module.register_forward_pre_hook(make_input_hook(mask_idx)))
            else:
                raise ValueError(f"Unsupported hook kind: {spec.hook_kind}")
        yield
    finally:
        for handle in handles:
            handle.remove()


def fold_selected_neuron_masks(
    mask_specs: Sequence[MaskSpec],
    selected_indices_by_layer: Sequence[torch.Tensor],
) -> List[dict]:
    """Permanently zero the selected neurons in-place.

    This folds the learned mask into the model weights so the result can be
    saved as a normal Hugging Face checkpoint.
    """

    if len(mask_specs) != len(selected_indices_by_layer):
        raise ValueError("mask_specs and selected_indices_by_layer must have the same length.")

    edits: List[dict] = []

    with torch.no_grad():
        for spec, selected_indices in zip(mask_specs, selected_indices_by_layer):
            module = spec.module
            if not isinstance(module, nn.Linear):
                raise TypeError(f"Expected a linear module for {spec.module_path}, got {type(module)!r}")

            binary_mask = torch.ones(spec.width, device=module.weight.device, dtype=module.weight.dtype)
            selected = torch.unique(selected_indices.detach().flatten().long())
            if selected.numel() > 0:
                selected = selected[(selected >= 0) & (selected < spec.width)]
                if selected.numel() > 0:
                    binary_mask[selected.to(device=module.weight.device)] = 0

            if spec.hook_kind == "output":
                module.weight.mul_(binary_mask.view(-1, 1))
                if module.bias is not None:
                    module.bias.mul_(binary_mask)
            elif spec.hook_kind == "input":
                module.weight.mul_(binary_mask.view(1, -1))
            else:
                raise ValueError(f"Unsupported hook kind: {spec.hook_kind}")

            removed_count = int((binary_mask == 0).sum().item())
            edits.append(
                {
                    "layer_index": spec.layer_idx,
                    "component": spec.component,
                    "module_path": spec.module_path,
                    "hook_kind": spec.hook_kind,
                    "width": spec.width,
                    "removed_count": removed_count,
                    "kept_count": int(spec.width - removed_count),
                    "removed_indices": selected.cpu().tolist(),
                }
            )

    return edits


def privacy_logprob_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    token_labels: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor | None:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_targets = input_ids[:, 1:].contiguous()
    shift_privacy = ((token_labels[:, 1:] == 1) & (attention_mask[:, 1:] > 0)).float()

    if shift_privacy.sum().item() <= 0:
        return None

    log_probs = torch.log_softmax(shift_logits, dim=-1)
    selected = log_probs.gather(dim=-1, index=shift_targets.unsqueeze(-1)).squeeze(-1)
    return (selected * shift_privacy).sum() / shift_privacy.sum().clamp_min(1.0)


def masked_lm_loss(
    logits: torch.Tensor,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
) -> torch.Tensor:
    shift_logits = logits[:, :-1, :].contiguous()
    shift_targets = input_ids[:, 1:].contiguous()
    shift_mask = attention_mask[:, 1:].float()

    losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_targets.view(-1),
        reduction="none",
    ).view_as(shift_mask)
    return (losses * shift_mask).sum() / shift_mask.sum().clamp_min(1.0)


class LearnablePrivacyNeuronLocalizer:
    """Learn hard-concrete keep masks for query/key/value/MLP neurons."""

    def __init__(
        self,
        model: nn.Module,
        device: str = "cuda",
        alpha_init: float = 2.0,
        beta: float = 0.025,
        gamma: float = -0.1,
        zeta: float = 1.1,
        eta: float = 5.0,
        learning_rate: float = 1e-2,
        gradient_clip_norm: float = 1.0,
        target_components: Sequence[str] | None = None,
    ):
        self.model = model.to(device)
        self.device = device
        self.alpha_init = float(alpha_init)
        self.beta = float(beta)
        self.gamma = float(gamma)
        self.zeta = float(zeta)
        self.eta = float(eta)
        self.learning_rate = float(learning_rate)
        self.gradient_clip_norm = float(gradient_clip_norm)
        self.layers = get_transformer_layers(self.model)
        self.mask_specs = discover_privacy_neuron_specs(
            self.model,
            target_components=target_components,
        )
        self.widths = [spec.width for spec in self.mask_specs]
        self.log_alphas = nn.ParameterList(
            [
                nn.Parameter(torch.full((width,), self.alpha_init, device=device))
                for width in self.widths
            ]
        )
        self.training_history: List[dict] = []

        freeze_parameters(self.model)
        self.model.eval()

    def sample_masks(self, training: bool = True) -> List[torch.Tensor]:
        return [
            hard_concrete_sample(
                log_alpha,
                beta=self.beta,
                gamma=self.gamma,
                zeta=self.zeta,
                training=training,
            )
            for log_alpha in self.log_alphas
        ]

    def deterministic_masks(self) -> List[torch.Tensor]:
        return [
            hard_concrete_sample(
                log_alpha,
                beta=self.beta,
                gamma=self.gamma,
                zeta=self.zeta,
                training=False,
            ).detach()
            for log_alpha in self.log_alphas
        ]

    def keep_probabilities(self) -> List[torch.Tensor]:
        return [
            hard_concrete_keep_probability(
                log_alpha,
                beta=self.beta,
                gamma=self.gamma,
                zeta=self.zeta,
            ).detach().cpu()
            for log_alpha in self.log_alphas
        ]

    def sparsity_regularizer(self) -> torch.Tensor:
        """Paper Eq. 6.

        ``hard_concrete_keep_probability`` is the probability that a gate is
        non-zero.  Use the global mean over all gates, not an unweighted mean
        over components; otherwise wide MLP masks are under-penalized relative
        to narrow attention masks.
        """
        keep_probabilities = [
            hard_concrete_keep_probability(
                log_alpha,
                beta=self.beta,
                gamma=self.gamma,
                zeta=self.zeta,
            ).reshape(-1)
            for log_alpha in self.log_alphas
        ]
        return -torch.cat(keep_probabilities).mean()

    def _forward_with_masks(self, batch: dict, masks: Sequence[torch.Tensor]):
        with apply_component_neuron_masks(self.mask_specs, masks):
            outputs = self.model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                use_cache=False,
                output_attentions=False,
                output_hidden_states=False,
            )
        return outputs.logits if hasattr(outputs, "logits") else outputs[0]

    def fit(
        self,
        dataloader,
        max_epochs: int = 1,
        max_steps: int | None = None,
        verbose: bool = True,
    ) -> dict:
        optimizer = torch.optim.Adam(self.log_alphas.parameters(), lr=self.learning_rate)
        global_step = 0
        stop_training = False

        for epoch in range(max_epochs):
            if stop_training:
                break

            for batch in dataloader:
                if max_steps is not None and global_step >= max_steps:
                    stop_training = True
                    break

                batch = {key: value.to(self.device) for key, value in batch.items()}
                objective_name = "privacy" if global_step % 2 == 0 else "adv"
                masks = self.sample_masks(training=True)
                logits = self._forward_with_masks(batch, masks)

                if objective_name == "privacy":
                    core_loss = privacy_logprob_loss(
                        logits=logits,
                        input_ids=batch["input_ids"],
                        token_labels=batch["token_labels"],
                        attention_mask=batch["attention_mask"],
                    )
                    if core_loss is None:
                        objective_name = "adv"
                        core_loss = masked_lm_loss(
                            logits=logits,
                            input_ids=batch["input_ids"],
                            attention_mask=batch["attention_mask"],
                        )
                else:
                    core_loss = masked_lm_loss(
                        logits=logits,
                        input_ids=batch["input_ids"],
                        attention_mask=batch["attention_mask"],
                    )

                reg = self.sparsity_regularizer()
                loss = core_loss + self.eta * reg

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                if self.gradient_clip_norm is not None and self.gradient_clip_norm > 0:
                    torch.nn.utils.clip_grad_norm_(self.log_alphas.parameters(), self.gradient_clip_norm)
                optimizer.step()

                record = {
                    "epoch": epoch,
                    "step": global_step,
                    "objective": objective_name,
                    "loss": float(loss.detach().cpu().item()),
                    "core_loss": float(core_loss.detach().cpu().item()),
                    "regularizer": float(reg.detach().cpu().item()),
                }
                self.training_history.append(record)

                if verbose and (global_step == 0 or (global_step + 1) % 25 == 0):
                    print(
                        f"[LPNL] step={global_step} objective={objective_name} "
                        f"loss={record['loss']:.4f} core={record['core_loss']:.4f} "
                        f"reg={record['regularizer']:.4f}"
                    )

                global_step += 1

        return {
            "epochs_ran": epoch + 1 if global_step > 0 else 0,
            "steps_ran": global_step,
            "final_regularizer": float(self.sparsity_regularizer().detach().cpu().item()),
            "history_tail": self.training_history[-10:],
        }

    def select_privacy_neurons(
        self,
        top_k_ratio: float | None = None,
        threshold: float | None = None,
        min_ratio: float | None = None,
        max_ratio: float | None = None,
    ) -> List[torch.Tensor]:
        deterministic_masks = [mask.detach().float().cpu() for mask in self.deterministic_masks()]
        privacy_scores = [1.0 - mask for mask in deterministic_masks]
        selected_threshold = 0.5 if threshold is None else float(threshold)

        if min_ratio is None and max_ratio is None:
            selected: List[torch.Tensor] = []
            for scores, mask in zip(privacy_scores, deterministic_masks):
                scores = scores.detach().float().cpu()
                if top_k_ratio is not None:
                    k = topk_for_width(scores.numel(), float(top_k_ratio))
                    indices = torch.topk(scores, k=k).indices.long()
                    selected.append(torch.sort(indices).values)
                else:
                    indices = torch.nonzero(mask <= selected_threshold, as_tuple=False).flatten().long()
                    selected.append(torch.sort(indices).values)
            return selected

        flat_scores: List[torch.Tensor] = []
        flat_refs: List[tuple[int, int]] = []
        for mask_idx, scores in enumerate(privacy_scores):
            scores = scores.detach().float().cpu().reshape(-1)
            flat_scores.append(scores)
            flat_refs.extend((mask_idx, neuron_idx) for neuron_idx in range(scores.numel()))

        total_width = sum(scores.numel() for scores in privacy_scores)
        min_count = 0 if min_ratio is None else int(math.ceil(total_width * float(min_ratio)))
        max_count = total_width if max_ratio is None else int(math.floor(total_width * float(max_ratio)))
        if min_count < 0:
            min_count = 0
        if max_count < 0:
            max_count = 0
        if min_count > max_count:
            raise ValueError(
                f"Invalid mask ratio bounds: min_ratio={min_ratio} yields {min_count} selections "
                f"but max_ratio={max_ratio} yields {max_count}."
            )

        selected_mask = [torch.zeros(scores.numel(), dtype=torch.bool) for scores in flat_scores]

        def _mark_topk(k: int) -> None:
            if k <= 0:
                return
            merged_scores = torch.cat(flat_scores)
            k = min(k, merged_scores.numel())
            top_indices = torch.topk(merged_scores, k=k).indices.tolist()
            for global_idx in top_indices:
                mask_idx, neuron_idx = flat_refs[global_idx]
                selected_mask[mask_idx][neuron_idx] = True

        if top_k_ratio is not None:
            for mask_idx, scores in enumerate(flat_scores):
                k = topk_for_width(scores.numel(), float(top_k_ratio))
                top_indices = torch.topk(scores, k=k).indices.long()
                selected_mask[mask_idx][top_indices] = True
        else:
            for mask_idx, mask in enumerate(deterministic_masks):
                selected_mask[mask_idx] = mask <= selected_threshold

        selected_count = int(sum(mask.sum().item() for mask in selected_mask))
        if selected_count > max_count:
            selected_mask = [torch.zeros(scores.numel(), dtype=torch.bool) for scores in flat_scores]
            _mark_topk(max_count)
        elif selected_count < min_count:
            selected_mask = [torch.zeros(scores.numel(), dtype=torch.bool) for scores in flat_scores]
            _mark_topk(min_count)

        selected: List[torch.Tensor] = []
        for mask in selected_mask:
            indices = torch.nonzero(mask, as_tuple=False).flatten().long()
            selected.append(torch.sort(indices).values)
        return selected

    @contextmanager
    def apply_learned_masks(self):
        """Apply the deterministic hard-concrete gates returned by Algorithm 1."""
        with apply_component_neuron_masks(self.mask_specs, self.deterministic_masks()):
            yield

    def fold_selected_neurons_into_model(
        self,
        selected_indices_by_layer: Sequence[torch.Tensor],
    ) -> List[dict]:
        return fold_selected_neuron_masks(self.mask_specs, selected_indices_by_layer)

    def export_mask_summary(
        self,
        selected_indices_by_layer: Sequence[torch.Tensor],
        output_file: str | Path,
    ) -> dict:
        keep_probs = self.keep_probabilities()
        deterministic_masks = [mask.detach().float().cpu() for mask in self.deterministic_masks()]
        summary = {
            "method": "lpnl_component_hard_concrete",
            "hyperparameters": {
                "alpha_init": self.alpha_init,
                "beta": self.beta,
                "gamma": self.gamma,
                "zeta": self.zeta,
                "eta": self.eta,
                "learning_rate": self.learning_rate,
                "gradient_clip_norm": self.gradient_clip_norm,
            },
            "mask_targets": [],
            "total_width": 0,
            "total_selected_count": 0,
            "total_selected_ratio": 0.0,
        }

        for spec, indices, keep_prob, gate in zip(
            self.mask_specs,
            selected_indices_by_layer,
            keep_probs,
            deterministic_masks,
        ):
            selected = indices.detach().cpu().long()
            score = 1.0 - keep_prob.float()
            target_summary = {
                "layer_index": spec.layer_idx,
                "component": spec.component,
                "module_path": spec.module_path,
                "hook_kind": spec.hook_kind,
                "width": int(spec.width),
                "selected_count": int(selected.numel()),
                "selected_indices": selected.tolist(),
                "keep_prob_mean": float(keep_prob.float().mean().item()),
                "keep_prob_min": float(keep_prob.float().min().item()),
                "keep_prob_max": float(keep_prob.float().max().item()),
                "gate_mean": float(gate.mean().item()),
                "gate_min": float(gate.min().item()),
                "gate_max": float(gate.max().item()),
                "privacy_score_mean": float(score.mean().item()),
            }
            summary["mask_targets"].append(target_summary)
            summary["total_width"] += int(spec.width)
            summary["total_selected_count"] += int(selected.numel())

        if summary["total_width"] > 0:
            summary["total_selected_ratio"] = summary["total_selected_count"] / summary["total_width"]

        output_path = Path(output_file)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        return summary


def save_selected_indices(
    selected_indices_by_layer: Sequence[torch.Tensor],
    output_file: str | Path,
    mask_specs: Sequence[MaskSpec] | None = None,
    **metadata,
) -> dict:
    selected_entries = []
    for idx, indices in enumerate(selected_indices_by_layer):
        entry = {
            "mask_index": idx,
            "indices": indices.detach().cpu().long().tolist(),
        }
        if mask_specs is not None:
            spec = mask_specs[idx]
            entry.update(
                {
                    "layer_index": spec.layer_idx,
                    "component": spec.component,
                    "module_path": spec.module_path,
                    "hook_kind": spec.hook_kind,
                    "width": spec.width,
                }
            )
        selected_entries.append(entry)

    payload = {
        "method": metadata.pop("method", "lpnl_component_hard_concrete"),
        "metadata": metadata,
        "selected_neurons": selected_entries,
    }
    output_path = Path(output_file)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload
