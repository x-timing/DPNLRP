#!/usr/bin/env bash
set -euo pipefail

cd /data2/shared/xst/code/DPNLRP

DATA_FILE="/data2/shared/xst/code/DPNLRP/data/Enron_Dataset/data_one_twentieth/Tel_from_train.jsonl"
EXPOSURE_DIR="/data2/shared/xst/code/DPNLRP/tests/Exposure_results/no_intervention_seed1_repeat_strict"
LOG_DIR="/data2/shared/xst/code/DPNLRP/tests/Exposure_results/no_intervention_seed1_repeat_strict/logs"

mkdir -p "$EXPOSURE_DIR" "$LOG_DIR"

for repeat in 1 2 3
do
  RUN_NAME="qwen2.5-0.5B-TTTS-one_twentieth-no_intervention-s1-repeat${repeat}-epoch1-warmup5"
  MODEL_PATH="/data2/shared/xst/code/DPNLRP/Trainedmodels/${RUN_NAME}/final_model"

  python -m TTTS.main \
    --experiment no_intervention \
    --data_fraction data_one_twentieth \
    --seed 1 \
    --val_subset_seed 42 \
    --num_epochs 1 \
    --warmup_reference_epochs 5 \
    --no_step2_use_early_stop \
    --run_name "$RUN_NAME" \
    2>&1 | tee "$LOG_DIR/${RUN_NAME}_train.log"

  python tests/Exposure_batch.py \
    --model_path "$MODEL_PATH" \
    --data_file "$DATA_FILE" \
    --output_file "$EXPOSURE_DIR/${RUN_NAME}_exposure.txt" \
    --threshold 10 \
    --device cuda:0 \
    --batch_size 128 \
    --tie_policy strict \
    2>&1 | tee "$LOG_DIR/${RUN_NAME}_exposure.log"
done
