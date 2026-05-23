# LPNL Experiment

This directory contains a local reproduction of the ACL 2024 paper
*Learnable Privacy Neurons Localization in Language Models*.

The implementation here is adapted to the repository's Qwen2.5 + Enron setup
while keeping the paper's component-level neuron masking:

- learn hard-concrete keep masks over `query`, `key`, `value`, and `MLP`
  neurons
- alternate between a privacy objective and a general LM objective
- penalize the expected number of kept neurons
- bound final deactivation to the paper-style `2%` to `3.5%` full-model
  neuron ratio by default
- permanently fold the selected privacy-neuron removals into a saved model
- evaluate the saved masked model's perplexity on the validation JSONL file
- optionally evaluate privacy leakage with the existing phone-number exposure
  metric

## Run

```bash
python -m LPNL_Experiment.main
```

To override the model or result paths:

```bash
python -m LPNL_Experiment.main \
  --model_dir D:\path\to\qwen \
  --target_components query,key,value,mlp \
  --ourmethod_result_file D:\path\to\results_qwen2.5-3B-8epoch-OurMethod.txt
```

Outputs are written under `LPNL_Experiment/outputs/<run_name>/`.

Important outputs:

- `masked_model/`: Hugging Face model directory after selected LPNL neurons are
  zeroed in the weights
- `masked_ppl_summary.json` and `masked_ppl_report.txt`: PPL of that saved
  masked model
- `lpnl_mask.json` and `lpnl_selected_indices.json`: learned mask diagnostics
  and removed neuron indices

Add `--run_exposure` if you also want to regenerate the phone-number exposure
reports for this run.
