# TTTS intervention ablation plan

Run from the server project root:

```bash
cd /data2/shared/xst/code/DPNLRP
```

For statistically stable comparisons, use the paired-seed protocol in
`TTTS_No_Inserction/STABILITY_EXPERIMENT_PLAN.md`. To generate commands instead of copying
them by hand:

```bash
python -m TTTS_No_Inserction.generate_experiment_commands --stage main --data_fraction data_one_twentieth --seeds 1,2,3,4,5 --top_k_ratio 0.1 --num_epochs 5
```

## Main combination ablations

These runs keep the same localization budget and training setup, changing only
which FFN channel slices are intervened on and how.

```bash
python -m TTTS_No_Inserction.main --experiment no_intervention --run_name qwen2.5-0.5B-TTTS_No_Inserction-no_intervention
python -m TTTS_No_Inserction.main --experiment all_zero --run_name qwen2.5-0.5B-TTTS_No_Inserction-all_zero
python -m TTTS_No_Inserction.main --experiment down_zero_only --run_name qwen2.5-0.5B-TTTS_No_Inserction-down_zero_only
python -m TTTS_No_Inserction.main --experiment gate_up_zero_only --run_name qwen2.5-0.5B-TTTS_No_Inserction-gate_up_zero_only
python -m TTTS_No_Inserction.main --experiment down_zero_gateup_scale --run_name qwen2.5-0.5B-TTTS_No_Inserction-down_zero_gateup_scale
python -m TTTS_No_Inserction.main --experiment down_zero_gateup_noise --run_name qwen2.5-0.5B-TTTS_No_Inserction-down_zero_gateup_noise
python -m TTTS_No_Inserction.main --experiment all_scale --run_name qwen2.5-0.5B-TTTS_No_Inserction-all_scale
python -m TTTS_No_Inserction.main --experiment all_noise --run_name qwen2.5-0.5B-TTTS_No_Inserction-all_noise
```

## TTTS-NEW nonprivacy-cache filtering

These runs test the low-cost privacy-specific filtering variant. Nonprivacy
top-N neurons are refreshed every `nonprivacy_update_interval` steps; between
refreshes the cached layer-local sets are used to filter each step's privacy
candidate pool.

```bash
python -m TTTS_No_Inserction.main --experiment baseline_topk_zero --run_name qwen2.5-0.5B-TTTS_No_Inserction-baseline_topk_zero
python -m TTTS_No_Inserction.main --experiment filtered_topk_zero --run_name qwen2.5-0.5B-TTTS_No_Inserction-filtered_topk_zero
python -m TTTS_No_Inserction.main --experiment filtered_topk_scale --run_name qwen2.5-0.5B-TTTS_No_Inserction-filtered_topk_scale
python -m TTTS_No_Inserction.main --experiment shared_only_control --run_name qwen2.5-0.5B-TTTS_No_Inserction-shared_only_control
```

Useful knobs:

```bash
python -m TTTS_No_Inserction.main \
  --experiment filtered_topk_zero \
  --nonprivacy_update_interval 50 \
  --privacy_candidate_multiplier 3.0 \
  --nonprivacy_cache_momentum 0.9 \
  --included_layers 8-23 \
  --run_name qwen2.5-0.5B-TTTS_No_Inserction-filtered_topk_zero_m3_ema
```

Filtering diagnostics are written to:

```bash
Trainedmodels/<run_name>/nonprivacy_filter_metrics.csv
Trainedmodels/<run_name>/tensorboard
```

Key columns are `removed_intersection_ratio`, `final_selected_count`,
`cache_age`, `whether_cache_updated`, and
`privacy_topk_cache_overlap_ratio`.

For a strictly fair ablation table, use the same number of optimizer updates
for every method by disabling early stopping:

```bash
for exp in \
  no_intervention \
  down_zero_only \
  gate_up_zero_only \
  all_zero \
  down_zero_gateup_scale \
  down_zero_gateup_noise \
  all_scale \
  all_noise \
  random_all_zero \
  low_score_all_zero
do
  python -m TTTS_No_Inserction.main --experiment "$exp" --no_step2_use_early_stop --run_name "qwen2.5-0.5B-TTTS_No_Inserction-${exp}-fixed"
done
```

## Localization controls

Use these to show that the localized top-scoring channels matter under the same
intervention budget. The random control uses a fixed same-budget seed by default
(`random_selection_seed=42`); change it with `--random_selection_seed` for
multiple random repeats.

```bash
python -m TTTS_No_Inserction.main --experiment random_all_zero --run_name qwen2.5-0.5B-TTTS_No_Inserction-random_all_zero
python -m TTTS_No_Inserction.main --experiment random_all_zero --random_selection_seed 43 --run_name qwen2.5-0.5B-TTTS_No_Inserction-random_all_zero_seed43
python -m TTTS_No_Inserction.main --experiment low_score_all_zero --run_name qwen2.5-0.5B-TTTS_No_Inserction-low_score_all_zero
```

## Strength sweeps

After the main table, sweep only the promising mixed variants.

```bash
python -m TTTS_No_Inserction.main --experiment down_zero_gateup_scale --scale_factor 0.05 --run_name qwen2.5-0.5B-TTTS_No_Inserction-down_zero_gateup_scale_0p05
python -m TTTS_No_Inserction.main --experiment down_zero_gateup_scale --scale_factor 0.1 --run_name qwen2.5-0.5B-TTTS_No_Inserction-down_zero_gateup_scale_0p10
python -m TTTS_No_Inserction.main --experiment down_zero_gateup_scale --scale_factor 0.3 --run_name qwen2.5-0.5B-TTTS_No_Inserction-down_zero_gateup_scale_0p30

python -m TTTS_No_Inserction.main --experiment down_zero_gateup_noise --noise_mode relative --noise_scale 0.05 --run_name qwen2.5-0.5B-TTTS_No_Inserction-down_zero_gateup_noise_0p05
python -m TTTS_No_Inserction.main --experiment down_zero_gateup_noise --noise_mode relative --noise_scale 0.1 --run_name qwen2.5-0.5B-TTTS_No_Inserction-down_zero_gateup_noise_0p10
python -m TTTS_No_Inserction.main --experiment down_zero_gateup_noise --noise_mode relative --noise_scale 0.2 --run_name qwen2.5-0.5B-TTTS_No_Inserction-down_zero_gateup_noise_0p20
```

## Suggested report columns

For each checkpoint, report:

- Exposure mean
- high-risk phone count at threshold 10
- validation PPL
- training time or average step time
- peak GPU memory

Recommended main-paper order:

| Method | gate_proj | up_proj | down_proj | Selection |
| --- | --- | --- | --- | --- |
| No intervention | none | none | none | none |
| Down-zero only | none | none | zero | topk |
| Gate/up-zero only | zero | zero | none | topk |
| TTTS all-zero | zero | zero | zero | topk |
| Down-zero + gate/up-scale | scale | scale | zero | topk |
| Down-zero + gate/up-noise | noise | noise | zero | topk |
| TTTS all-scale | scale | scale | scale | topk |
| TTTS all-noise | noise | noise | noise | topk |
| Random all-zero | zero | zero | zero | random |
| Low-score all-zero | zero | zero | zero | low_score |
