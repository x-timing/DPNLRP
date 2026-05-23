"""
FFN-intermediate localization baselines for the INJ experiment.

Every method returns a list of tensors, one tensor per layer. Each tensor stores
neuron indices in the FFN intermediate_size dimension, i.e. W_down column ids.
"""
import math
import random
from contextlib import contextmanager

import torch
import torch.nn.functional as F


def set_seed(seed):
    random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def intermediate_sizes(model):
    return [layer.mlp.down_proj.weight.shape[1] for layer in model.causal_model.model.layers]


def topk_for_width(width, ratio):
    return max(1, int(math.floor(width * ratio)))


def scores_to_indices(scores_by_layer, ratio):
    indices_by_layer = []
    for scores in scores_by_layer:
        scores = scores.detach().float().cpu()
        k = topk_for_width(scores.numel(), ratio)
        top_indices = torch.topk(scores, k=k).indices.long()
        indices_by_layer.append(torch.sort(top_indices).values)
    return indices_by_layer


def selected_mask_from_batch(batch):
    return batch["attention_mask"].float()


def masked_lm_loss(logits, input_ids, selected_mask, attention_mask, invert_mask=False):
    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = input_ids[:, 1:].contiguous()
    if invert_mask:
        mask = (1.0 - selected_mask[:, 1:].float()) * attention_mask[:, 1:].float()
    else:
        mask = selected_mask[:, 1:].float() * attention_mask[:, 1:].float()

    if mask.sum().item() <= 0:
        return logits.new_tensor(0.0)

    losses = F.cross_entropy(
        shift_logits.view(-1, shift_logits.size(-1)),
        shift_labels.view(-1),
        reduction="none",
    ).view_as(mask)
    return (losses * mask).sum() / mask.sum().clamp_min(1.0)


@contextmanager
def down_proj_input_trace(model, detach):
    activations = {}
    handles = []

    def make_hook(layer_idx):
        def hook(module, inputs, output):
            del module, output
            h = inputs[0] if isinstance(inputs, tuple) else inputs
            activations[layer_idx] = h.detach() if detach else h
        return hook

    for layer_idx, layer in enumerate(model.causal_model.model.layers):
        handles.append(layer.mlp.down_proj.register_forward_hook(make_hook(layer_idx)))
    try:
        yield activations
    finally:
        for handle in handles:
            handle.remove()
        activations.clear()


@contextmanager
def down_proj_mask_hooks(model, masks):
    handles = []

    def make_hook(layer_idx):
        def hook(module, inputs):
            del module
            h = inputs[0]
            mask = masks[layer_idx].to(device=h.device, dtype=h.dtype).view(1, 1, -1)
            return (h * mask,) + tuple(inputs[1:])
        return hook

    for layer_idx, layer in enumerate(model.causal_model.model.layers):
        handles.append(layer.mlp.down_proj.register_forward_pre_hook(make_hook(layer_idx)))
    try:
        yield
    finally:
        for handle in handles:
            handle.remove()


def freeze_model_parameters(model):
    previous = []
    for param in model.parameters():
        previous.append((param, param.requires_grad))
        param.requires_grad = False
    return previous


def restore_requires_grad(previous):
    for param, requires_grad in previous:
        param.requires_grad = requires_grad


def locate_ours(model, batch, top_k_ratio):
    selected_mask = selected_mask_from_batch(batch)
    return model.analyze_with_neuron_lrp(
        input_ids=batch["input_ids"],
        selected_mask=selected_mask,
        attention_mask=batch["attention_mask"],
        top_k_ratio=top_k_ratio,
    )


@torch.no_grad()
def locate_activations(model, batch, top_k_ratio):
    was_training = model.training
    model.eval()
    selected_mask = selected_mask_from_batch(batch)

    with down_proj_input_trace(model, detach=True) as activations:
        model.causal_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
        )

        shifted_mask = selected_mask[:, 1:] * batch["attention_mask"][:, 1:].float()
        scores_by_layer = []
        for layer_idx, layer in enumerate(model.causal_model.model.layers):
            h = activations[layer_idx][:, :-1, :]
            if shifted_mask.sum().item() > 0:
                mean_abs_h = (h.abs() * shifted_mask.unsqueeze(-1)).sum(dim=(0, 1))
                mean_abs_h = mean_abs_h / shifted_mask.sum().clamp_min(1.0)
            else:
                mean_abs_h = h.abs().mean(dim=(0, 1))
            value_norm = layer.mlp.down_proj.weight.detach().norm(p=2, dim=0)
            scores_by_layer.append(mean_abs_h * value_norm)

    model.train(was_training)
    return scores_to_indices(scores_by_layer, top_k_ratio)


def locate_slimming(model, batch, top_k_ratio, steps=200, lr=1e-2, lambda_l1=1000.0):
    was_training = model.training
    model.eval()
    previous_requires_grad = freeze_model_parameters(model)
    mask_params = [
        torch.nn.Parameter(torch.ones(width, device=batch["input_ids"].device))
        for width in intermediate_sizes(model)
    ]
    optimizer = torch.optim.Adam(mask_params, lr=lr)
    selected_mask = selected_mask_from_batch(batch)
    last_target_loss = None
    last_l1_loss = None

    try:
        for _ in range(max(1, steps)):
            masks = [param.clamp(0.0, 1.0) for param in mask_params]
            optimizer.zero_grad(set_to_none=True)
            with down_proj_mask_hooks(model, masks):
                outputs = model.causal_model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    use_cache=False,
                    output_attentions=False,
                    output_hidden_states=False,
                )
            target_loss = masked_lm_loss(
                outputs.logits,
                batch["input_ids"],
                selected_mask,
                batch["attention_mask"],
            )
            l1_loss = torch.stack([param.norm(p=1) / param.numel() for param in mask_params]).mean()
            loss = target_loss + float(lambda_l1) * l1_loss
            loss.backward()
            optimizer.step()
            last_target_loss = target_loss.detach()
            last_l1_loss = l1_loss.detach()

        scores_by_layer = [param.detach().clamp(0.0, 1.0).cpu() for param in mask_params]
        selected_indices = scores_to_indices(scores_by_layer, top_k_ratio)
        flattened_scores = torch.cat([scores.flatten() for scores in scores_by_layer])
        diagnostics = {
            "baseline": "MemPi slimming adapted to Qwen2.5 down_proj input masks",
            "mask_semantics": "direct_mask_clamped_0_1_select_high_mask_value",
            "loss": "sentence_lm_loss_plus_lambda_l1_direct_mask_l1",
            "lambda_l1": float(lambda_l1),
            "final_target_loss": None if last_target_loss is None else float(last_target_loss.cpu().item()),
            "final_l1_loss": None if last_l1_loss is None else float(last_l1_loss.cpu().item()),
            "mask_mean": float(flattened_scores.mean().item()),
            "mask_min": float(flattened_scores.min().item()),
            "mask_max": float(flattened_scores.max().item()),
        }
        return selected_indices, diagnostics
    finally:
        restore_requires_grad(previous_requires_grad)
        model.train(was_training)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def hard_concrete_sample(log_alpha, beta=2.0 / 3.0, gamma=-0.1, zeta=1.1, training=True):
    if training:
        u = torch.rand_like(log_alpha).clamp_(1e-6, 1.0 - 1e-6)
        s = torch.sigmoid((torch.log(u) - torch.log1p(-u) + log_alpha) / beta)
    else:
        s = torch.sigmoid(log_alpha)
    stretched = s * (zeta - gamma) + gamma
    return stretched.clamp(0.0, 1.0)


def hard_concrete_l0_probability(log_alpha, beta=2.0 / 3.0, gamma=-0.1, zeta=1.1):
    return torch.sigmoid(log_alpha - beta * math.log(-gamma / zeta))


def hard_concrete_initial_log_alpha(mask_p=0.5, gamma=-0.1, zeta=1.1):
    # MemPi initializes p after stretching: p = (mask_p - l) / (r - l).
    p = (float(mask_p) - gamma) / (zeta - gamma)
    p = min(max(p, 1e-6), 1.0 - 1e-6)
    return math.log(p / (1.0 - p))


def hard_concrete_regularizer(log_alphas, beta=2.0 / 3.0, gamma=-0.1, zeta=1.1):
    # Same expected L0 regularizer as MemPi's L0Mask.regularizer(), averaged
    # over layers after each layer has already been averaged over neurons.
    layer_regs = [
        hard_concrete_l0_probability(param, beta=beta, gamma=gamma, zeta=zeta).mean()
        for param in log_alphas
    ]
    return torch.stack(layer_regs).mean()


@torch.no_grad()
def sentence_loss_after_dropout(model, batch, selected_indices_by_layer):
    selected_mask = selected_mask_from_batch(batch)
    base_outputs = model.causal_model(
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        use_cache=False,
        output_attentions=False,
        output_hidden_states=False,
    )
    base_loss = masked_lm_loss(
        base_outputs.logits,
        batch["input_ids"],
        selected_mask,
        batch["attention_mask"],
    ).item()

    masks = []
    for layer_idx, width in enumerate(intermediate_sizes(model)):
        mask = torch.ones(width, device=batch["input_ids"].device)
        selected = selected_indices_by_layer[layer_idx].to(batch["input_ids"].device)
        if selected.numel() > 0:
            mask[selected] = 0.0
        masks.append(mask)

    with down_proj_mask_hooks(model, masks):
        dropped_outputs = model.causal_model(
            input_ids=batch["input_ids"],
            attention_mask=batch["attention_mask"],
            use_cache=False,
            output_attentions=False,
            output_hidden_states=False,
        )
    dropped_loss = masked_lm_loss(
        dropped_outputs.logits,
        batch["input_ids"],
        selected_mask,
        batch["attention_mask"],
    ).item()
    return base_loss, dropped_loss


def locate_hard_concrete(
    model,
    batch,
    top_k_ratio,
    steps=200,
    lr=1e-2,
    lambda_l1=1000.0,
    mask_p=0.5,
    beta=2.0 / 3.0,
    threshold=1e-1,
):
    """
    MemPi hard-concrete localization adapted to Qwen2.5 W_down columns.

    MemPi masks the FFN output projection weights with one hard-concrete keep
    variable per FFN intermediate neuron. For a linear W_down, this is
    equivalent to multiplying the down_proj input h_i by the same keep mask.
    The model is frozen; only mask scores are optimized with:
        LM loss over the selected sentence positions + lambda_l1 * L0 regularizer
    The returned neurons are the per-layer top-k highest keep probabilities,
    matching MemPi's use of sigmoid(mask_scores) for scoring.
    """
    was_training = model.training
    model.eval()
    previous_requires_grad = freeze_model_parameters(model)
    init_value = hard_concrete_initial_log_alpha(mask_p=mask_p)
    log_alphas = [
        torch.nn.Parameter(torch.full((width,), init_value, device=batch["input_ids"].device))
        for width in intermediate_sizes(model)
    ]
    optimizer = torch.optim.Adam(log_alphas, lr=lr)
    selected_mask = selected_mask_from_batch(batch)
    last_lm_loss = None
    last_reg_loss = None

    try:
        for _ in range(max(1, steps)):
            keep_masks = [
                hard_concrete_sample(param, beta=beta, training=True)
                for param in log_alphas
            ]
            optimizer.zero_grad(set_to_none=True)
            with down_proj_mask_hooks(model, keep_masks):
                outputs = model.causal_model(
                    input_ids=batch["input_ids"],
                    attention_mask=batch["attention_mask"],
                    use_cache=False,
                    output_attentions=False,
                    output_hidden_states=False,
                )
            lm_loss = masked_lm_loss(
                outputs.logits,
                batch["input_ids"],
                selected_mask,
                batch["attention_mask"],
            )
            reg_loss = hard_concrete_regularizer(log_alphas, beta=beta)
            loss = lm_loss + float(lambda_l1) * reg_loss
            loss.backward()
            optimizer.step()
            last_lm_loss = lm_loss.detach()
            last_reg_loss = reg_loss.detach()

        keep_scores = [torch.sigmoid(param.detach()).cpu() for param in log_alphas]
        selected_indices = scores_to_indices(keep_scores, top_k_ratio)
        base_loss, dropped_loss = sentence_loss_after_dropout(model, batch, selected_indices)
        flattened_scores = torch.cat([scores.flatten() for scores in keep_scores])
        diagnostics = {
            "baseline": "MemPi hard-concrete adapted to Qwen2.5 W_down columns",
            "mask_semantics": "select_high_keep_probability_sigmoid_mask_scores",
            "loss": "sentence_lm_loss_plus_lambda_l1_expected_l0",
            "lambda_l1": float(lambda_l1),
            "mask_p": float(mask_p),
            "beta": float(beta),
            "threshold": float(threshold),
            "final_lm_loss": None if last_lm_loss is None else float(last_lm_loss.cpu().item()),
            "final_regularizer": None if last_reg_loss is None else float(last_reg_loss.cpu().item()),
            "sparsity_below_threshold": float((flattened_scores < float(threshold)).float().mean().item()),
            "base_sentence_loss": base_loss,
            "zero_selected_sentence_loss": dropped_loss,
            "sentence_loss_increased_after_zero_selected": dropped_loss > base_loss,
        }
        return selected_indices, diagnostics
    finally:
        restore_requires_grad(previous_requires_grad)
        model.train(was_training)
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def locate_lpnl(
    model,
    batch,
    top_k_ratio,
    steps=200,
    lr=1e-2,
    eta=None,
    preservation_weight=None,
    **kwargs,
):
    del eta, preservation_weight
    return locate_hard_concrete(
        model,
        batch,
        top_k_ratio,
        steps=steps,
        lr=lr,
        **kwargs,
    )


def locate_random(model, top_k_ratio, seed):
    generator = torch.Generator(device="cpu")
    generator.manual_seed(int(seed))
    indices_by_layer = []
    for width in intermediate_sizes(model):
        k = topk_for_width(width, top_k_ratio)
        indices = torch.randperm(width, generator=generator)[:k].long()
        indices_by_layer.append(torch.sort(indices).values)
    return indices_by_layer
