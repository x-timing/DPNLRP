# DP-LoRA Opacus Training

This directory is a separate DP-LoRA experiment entry point. It does not modify
or import the full-parameter `DPTraining` training loop.

It loads the same Qwen2.5-0.5B base model and Enron one-twentieth dataset, then:

1. freezes the base model,
2. injects LoRA adapters with PEFT,
3. wraps the trainable adapter parameters with Opacus DP-SGD,
4. optionally uses `BatchMemoryManager` to lower physical batch memory.

Run from the repository root:

```bash
python -m DPTraining_LoRA.main
```

Required packages on the server:

```bash
pip install peft opacus
```

Recommended PPL-first run:

```bash
python -m DPTraining_LoRA.main \
  --noise_multiplier 0.6 \
  --max_grad_norm 2.0 \
  --batch_size 4 \
  --max_physical_batch_size 1 \
  --epochs 5 \
  --lr 5e-5 \
  --max_eval_samples 5000 \
  --eval_seed 42
```

If memory is still high, keep the logical batch and reduce only the physical
batch:

```bash
python -m DPTraining_LoRA.main \
  --batch_size 4 \
  --max_physical_batch_size 1
```

Useful LoRA controls:

```bash
python -m DPTraining_LoRA.main --lora_r 4 --lora_alpha 8
python -m DPTraining_LoRA.main --lora_target_modules q_proj,v_proj,o_proj
python -m DPTraining_LoRA.main --no-gradient_checkpointing
python -m DPTraining_LoRA.main --max_eval_samples 5000 --eval_seed 42
```

Default paths:

```text
data/Enron_Dataset/data_one_twentieth/dataset/train_labeled.jsonl
data/Enron_Dataset/data_one_twentieth/dataset/valid_labeled.jsonl
modelscope_cache/Qwen/Qwen2.5-0.5B
```

Outputs are written to:

```text
Trainedmodels/Qwen2.5-0.5B-DP-LoRA/
```

TensorBoard logs:

```bash
tensorboard --logdir Trainedmodels/Qwen2.5-0.5B-DP-LoRA/tensorboard
```

Notes:

- This is a DP-LoRA experiment, not full-parameter DP-SGD. Compare it as a
  separate method.
- `BatchMemoryManager` reduces physical batch memory but keeps the logical
  batch size used by DP accounting.
- `--max_eval_samples` defaults to `5000` and uses a fixed validation subset.
  Set `--max_eval_samples 0` to evaluate on the full validation set.
- The saved checkpoints are LoRA adapter checkpoints. For generation, load the
  base model and then load the adapter.
