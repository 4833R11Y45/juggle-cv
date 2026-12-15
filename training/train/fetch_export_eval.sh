#!/usr/bin/env bash
# Usage: bash train/fetch_export_eval.sh <tag e.g. _box1> <ckpt: best|latest> <size> [<size> ...]
# Downloads checkpoints + logs from the Modal volume, exports ONNX (fp32, opset 17,
# simplified, numerically checked), runs the domain and public evaluations.
set -u
tag=$1; which=$2; shift 2
TR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the training/ folder
DATA_DIR=${DATA_DIR:-$HOME/football_cv_data}  # datasets, checkpoints, YOLOX source (not in the repo)
source "$TR/modal_train/env.sh" || exit 1
mkdir -p $DATA_DIR/ckpt "$TR/export" "$TR/logs"
for size in "$@"; do
  exp=football_yolox_${size}; run=runs/${exp}${tag}
  ck=$DATA_DIR/ckpt/${exp}${tag}_${which}.pth
  modal volume get --force juggle-train "$run/YOLOX_outputs/$exp/${which}_ckpt.pth" "$ck" >/dev/null 2>&1
  modal volume get --force juggle-train "$run/YOLOX_outputs/$exp/train_log.txt" "$TR/logs/${exp}${tag}.train_log.txt" >/dev/null 2>&1
  modal volume get --force juggle-train "$run/summary.json" "$TR/logs/${exp}${tag}.summary.json" >/dev/null 2>&1
  insz=640; [ "$size" = tiny ] || [ "$size" = nano ] && insz=416
  name=${exp}${tag}_${which}_${insz}
  python "$TR/tools/export_onnx.py" --exp "$TR/yolox_exps/${exp}.py" --ckpt "$ck" --size $insz --out "$TR/export/$name" \
      > "$TR/logs/export_${name}.log" 2>&1
  conda activate football-cv
  python "$TR/domain_eval/evaluate.py" --model "$TR/export/$name.onnx" --classes person=0,ball=1 --name "$name" \
      > "$TR/logs/domain_${name}.log" 2>&1
  python "$TR/tools/evaluate_public.py" --model "$TR/export/$name.onnx" --classes person=0,ball=1 --name "$name" \
      > "$TR/logs/public_${name}.log" 2>&1
  conda activate football-cv-train
  echo "done $name"
done
