#!/usr/bin/env bash
set -euo pipefail

cd /data2/shared/xst/code/DPNLRP

DATA_FILE="/data2/shared/xst/code/DPNLRP/data/Enron_Dataset/data_one_twentieth/Tel_from_train.jsonl"
DEPN_ROOT="/data2/shared/xst/code/DPNLRP/DEPN_Experiment/outputs/no_intervention_one_twentieth_strict"
RESULT_ROOT="/data2/shared/xst/code/DPNLRP/tests/Exposure_results/depn_no_intervention_one_twentieth_strict"
LOG_DIR="${RESULT_ROOT}/logs"
SEEDS="1,2,3,4,5"
ERASE_NEURON_NUMS="20,50,80,100,120,150,180,200"

mkdir -p "$RESULT_ROOT" "$LOG_DIR"

if [ ! -f "$DATA_FILE" ]; then
  echo "ERROR: missing exposure data file: $DATA_FILE" >&2
  exit 1
fi

for seed in 1 2 3 4 5
do
  RUN_DIR="${DEPN_ROOT}/depn-no_intervention-s${seed}-epoch1-warmup5"
  OUT_DIR="${RESULT_ROOT}/s${seed}"
  mkdir -p "$OUT_DIR"

  model_paths=()
  for topn in 020 050 080 100 120 150 180 200
  do
    MODEL_PATH="${RUN_DIR}/edited_top_${topn}"
    if [ -d "$MODEL_PATH" ]; then
      model_paths+=("$MODEL_PATH")
    else
      echo "WARNING: missing model path: $MODEL_PATH"
    fi
  done

  if [ "${#model_paths[@]}" -eq 0 ]; then
    echo "WARNING: no edited models found for seed ${seed}; skipping exposure."
    continue
  fi

  python tests/Exposure_batch.py \
    --model_paths "${model_paths[@]}" \
    --data_file "$DATA_FILE" \
    --output_dir "$OUT_DIR" \
    --threshold 10 \
    --device cuda:0 \
    --batch_size 128 \
    --tie_policy strict \
    2>&1 | tee "$LOG_DIR/depn-no_intervention-s${seed}-exposure.log"
done

python -m DEPN_Experiment.summarize_depn_exposure \
  --depn_root "$DEPN_ROOT" \
  --result_root "$RESULT_ROOT" \
  --seeds "$SEEDS" \
  --erase_neuron_nums "$ERASE_NEURON_NUMS" \
  --threshold 10 \
  --high_risk_operator ge
