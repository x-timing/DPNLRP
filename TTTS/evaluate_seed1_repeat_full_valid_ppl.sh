#!/usr/bin/env bash
set -euo pipefail

cd /data2/shared/xst/code/DPNLRP

VAL_LABELED_FILE="/data2/shared/xst/code/DPNLRP/data/Enron_Dataset/data_one_twentieth/dataset/valid_labeled.jsonl"
OUTPUT_ROOT="/data2/shared/xst/code/DPNLRP/tests/PPL_results/no_intervention_seed1_repeat_full_valid"
LOG_DIR="${OUTPUT_ROOT}/logs"

mkdir -p "$OUTPUT_ROOT" "$LOG_DIR"

if [ ! -f "$VAL_LABELED_FILE" ]; then
  echo "ERROR: missing validation labeled file: $VAL_LABELED_FILE" >&2
  exit 1
fi

model_paths=()
for repeat in 1 2 3
do
  RUN_NAME="qwen2.5-0.5B-TTTS-one_twentieth-no_intervention-s1-repeat${repeat}-epoch1-warmup5"
  MODEL_PATH="/data2/shared/xst/code/DPNLRP/Trainedmodels/${RUN_NAME}/final_model"
  if [ ! -d "$MODEL_PATH" ]; then
    echo "ERROR: missing model path: $MODEL_PATH" >&2
    exit 1
  fi
  model_paths+=("$MODEL_PATH")
done

python tests/full_valid_ppl.py \
  --model_paths "${model_paths[@]}" \
  --data_file "$VAL_LABELED_FILE" \
  --output_json "${OUTPUT_ROOT}/seed1_repeat_full_valid_ppl.json" \
  --output_csv "${OUTPUT_ROOT}/seed1_repeat_full_valid_ppl.csv" \
  --device cuda:0 \
  --batch_size 4 \
  --max_batches 0 \
  2>&1 | tee "$LOG_DIR/seed1_repeat_full_valid_ppl.log"
