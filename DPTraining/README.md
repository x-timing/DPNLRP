# Official-Style Opacus Training

This directory now contains a minimal Opacus training entry point. It loads the
Qwen2.5-0.5B causal LM, reads the Enron one-twentieth labeled JSONL files, and
uses the official Opacus pattern:

```python
privacy_engine = PrivacyEngine(...)
privacy_hooks, optimizer, train_loader = privacy_engine.make_private(
    module=model,
    optimizer=optimizer,
    data_loader=train_loader,
    noise_multiplier=1.1,
    max_grad_norm=1.0,
    wrap_model=False,
)
```

Run from the repository root:

```bash
python -m DPTraining.main
```

Default paths:

```text
data/Enron_Dataset/data_one_twentieth/dataset/train_labeled.jsonl
data/Enron_Dataset/data_one_twentieth/dataset/valid_labeled.jsonl
modelscope_cache/Qwen/Qwen2.5-0.5B
```

Default privacy/training settings:

```text
epochs=5
batch_size=4
lr=3e-6
scheduler=cosine
warmup_ratio=0.03
max_eval_samples=5000
noise_multiplier=1.1
max_grad_norm=1.0
delta=1e-5
accountant=rdp
poisson_sampling=True
```

Outputs are written to:

```text
Trainedmodels/Qwen2.5-0.5B-OpacusOfficial/
```

TensorBoard logs:

```bash
tensorboard --logdir Trainedmodels/Qwen2.5-0.5B-OpacusOfficial/tensorboard
```

Useful overrides:

```bash
python -m DPTraining.main --batch_size 2 --noise_multiplier 1.5
python -m DPTraining.main --target_epsilon 5.0 --delta 1e-5
python -m DPTraining.main --no-poisson_sampling
python -m DPTraining.main --lr 5e-6 --scheduler cosine
python -m DPTraining.main --scheduler none --lr 5e-6
python -m DPTraining.main --max_eval_samples 5000 --eval_seed 42
```

Notes:

- With `poisson_sampling=True`, Opacus can emit empty batches. This script skips them before the model forward pass so Qwen does not crash on batch size 0.
- If the installed Opacus version does not support `rand_on_empty`, the script retries without that keyword automatically.
- `--max_eval_samples` defaults to `5000` and uses a fixed random subset of the validation set for faster repeated evaluation. Use the same `--eval_seed` when comparing runs. Set `--max_eval_samples 0` to evaluate on the full validation set.
