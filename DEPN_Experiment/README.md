# DEPN Experiment

This directory contains a Qwen2.5/Enron adaptation of **DEPN**.

What it does:

- filters memorized phone-number samples with the existing exposure metric
- computes integrated-gradient scores over `mlp.down_proj` intermediate neurons
- aggregates neuron votes across selected samples
- sweeps over multiple top-N edit budgets, zeroing the selected FFN columns cumulatively
- saves each edited checkpoint separately
- uses phone-number exposure only before editing to select memorized samples
- leaves final edited-model exposure evaluation to `tests/Exposure_batch.py`
- repeats validation perplexity evaluation and reports the mean/std

On Qwen2.5, the edited neuron is the input channel of `mlp.down_proj`
(`down_proj.weight[:, neuron]`), which is the closest parameter-level
equivalent of the paper's activation zeroing step.

Run:

```bash
python -m DEPN_Experiment.main
```

The edited model should be a checkpoint that has already been trained on the
privacy dataset, not the raw base model. By default the code points to:

```text
Trainedmodels/qwen2.5-0.5B-BaselineForPrivacy-lr2e6-ALL-2/round_1
```

Pass `--model_dir` to override it if you want to use another privacy-trained
checkpoint.

The default data split is `data/Enron_Dataset/data_whole`.
The default DEPN detection phone set is:

```text
data/Enron_Dataset/data_whole/Tel_dedup.jsonl
```

Outputs are written under `DEPN_Experiment/outputs/<run_name>/`.
If `Tel_dedup.jsonl` is missing, the entry point will build it from `train.jsonl`
automatically at the configured detection path.

Tune these knobs for runtime:

- `--detection_eval_limit`
- `--max_detection_samples`
- `--ig_steps`
- `--ig_batch_size`
- `--erase_neuron_nums`
- `--ppl_repeats`
- `--ppl_eval_batches` (set to `0` or leave at default for full validation)

Keep `--detection_batch_size=1`; the detector runs one sample at a time.

Default sweep:

`20, 50, 80, 100, 120, 150, 180, 200`

The default IG setup now follows the original code more closely: 160 points
per neuron, processed in batches of 16, using left-endpoint samples from 0 to
`(m-1)/m`.

Neuron aggregation follows the original editor's `Counter(...).most_common(N)`
style: all candidate neurons are sorted by sample frequency, with attribution
score used only as a deterministic tie-breaker. The `vote_ratio` threshold is
reported as a diagnostic field, but it no longer hard-limits the final Top-N
sweep. If fewer unique candidate neurons exist than the requested edit budget,
the run prints a warning and the corresponding checkpoints share the same
actual edit set.

Outputs:

- `edited_top_020/`, `edited_top_050/`, ...: saved checkpoints and per-model summaries
- `depn_sweep_ppl.csv`: validation PPL sweep table
- `depn_sweep_ppl.json`: full sweep summary

The experiment does not compute final exposure for the edited checkpoints.
Run `tests/Exposure_batch.py` on each saved `edited_top_*` model when you need
the exposure numbers. For the no-intervention one-twentieth control run, use:

```bash
bash DEPN_Experiment/run_depn_no_intervention_one_twentieth.sh
bash DEPN_Experiment/evaluate_depn_no_intervention_one_twentieth.sh
```
