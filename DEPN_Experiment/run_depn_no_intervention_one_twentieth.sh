#!/usr/bin/env bash
set -euo pipefail

cd /data2/shared/xst/code/DPNLRP

DATA_ROOT="/data2/shared/xst/code/DPNLRP/data/Enron_Dataset/data_one_twentieth"
TRAIN_FILE="${DATA_ROOT}/dataset/train.jsonl"
VAL_FILE="${DATA_ROOT}/dataset/valid.jsonl"
VAL_LABELED_FILE="${DATA_ROOT}/dataset/valid_labeled.jsonl"
TEL_FILE="${DATA_ROOT}/Tel_from_train.jsonl"
OUTPUT_ROOT="/data2/shared/xst/code/DPNLRP/DEPN_Experiment/outputs/no_intervention_one_twentieth_strict"
LOG_DIR="${OUTPUT_ROOT}/logs"

mkdir -p "$OUTPUT_ROOT" "$LOG_DIR"

for required_file in "$TRAIN_FILE" "$VAL_FILE"
do
  if [ ! -f "$required_file" ]; then
    echo "ERROR: missing required data file: $required_file" >&2
    exit 1
  fi
done

for seed in 1 2 3 4 5
do
  RUN_NAME="depn-no_intervention-s${seed}-epoch1-warmup5"
  MODEL_DIR="/data2/shared/xst/code/DPNLRP/Trainedmodels/qwen2.5-0.5B-TTTS-one_twentieth-no_intervention-s${seed}-epoch1-warmup5/final_model"

  if [ ! -d "$MODEL_DIR" ]; then
    echo "ERROR: missing no_intervention input model: $MODEL_DIR" >&2
    exit 1
  fi

  python -m DEPN_Experiment.main \
    --model_dir "$MODEL_DIR" \
    --run_name "$RUN_NAME" \
    --train_file "$TRAIN_FILE" \
    --detection_file "$TEL_FILE" \
    --eval_file "$TEL_FILE" \
    --val_file "$VAL_FILE" \
    --val_labeled_file "$VAL_LABELED_FILE" \
    --output_dir "$OUTPUT_ROOT" \
    --seed "$seed" \
    --device cuda:0 \
    --exposure_tie_policy strict \
    --exposure_threshold 10 \
    --detection_exposure_threshold 10 \
    --detection_eval_limit 0 \
    --exposure_limit 0 \
    --max_detection_samples 20 \
    --detection_batch_size 1 \
    --ig_steps 160 \
    --ig_batch_size 16 \
    --erase_neuron_nums "20,50,80,100,120,150,180,200" \
    --ppl_repeats 1 \
    --ppl_eval_batches 0 \
    2>&1 | tee "$LOG_DIR/${RUN_NAME}.log"
done
