#!/usr/bin/env bash
# Usage: bash train/run_train.sh <s|m|tiny|nano> <batch>
# Trains from the 2-class COCO init, checkpoints in $DATA_DIR/runs,
# copies the YOLOX log to training/logs/ and writes one summary file
# training/logs/<exp>.summary.txt (last val AP lines + exit code).
set -u
size=$1; batch=$2
exp=football_yolox_${size}
TR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the training/ folder
DATA_DIR=${DATA_DIR:-$HOME/football_cv_data}  # datasets, checkpoints, YOLOX source (not in the repo)
source ~/miniforge3/etc/profile.d/conda.sh && conda activate football-cv-train
mkdir -p $DATA_DIR/runs "$TR/logs"
cd $DATA_DIR/runs
start=$(date +%s)
python $DATA_DIR/yolox_src/tools/train.py -f "$TR/yolox_exps/${exp}.py" -d 1 -b "$batch" --fp16 \
    -c $DATA_DIR/weights/yolox_${size}_2cls_init.pth > "$TR/logs/${exp}.stdout.log" 2>&1
rc=$?
cp "YOLOX_outputs/${exp}/train_log.txt" "$TR/logs/${exp}.train_log.txt" 2>/dev/null
{
  echo "exp=${exp} batch=${batch} exit=${rc} minutes=$(( ($(date +%s) - start) / 60 ))"
  grep -E "Average Precision  \(AP\) @\[ IoU=0.50(:0.95)? .*all.*maxDets=100" "YOLOX_outputs/${exp}/train_log.txt" | tail -4
  tail -3 "$TR/logs/${exp}.stdout.log"
} > "$TR/logs/${exp}.summary.txt"
