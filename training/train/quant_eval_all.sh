#!/usr/bin/env bash
# Export 320 variants, quantise (fp16, int8, int8 float head) and run domain eval for each.
set -u
TR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"  # the training/ folder
DATA_DIR=${DATA_DIR:-$HOME/football_cv_data}  # datasets, checkpoints, YOLOX source (not in the repo)
E=$TR/export
source ~/miniforge3/etc/profile.d/conda.sh; conda activate football-cv-train
for s in tiny nano; do
  python $TR/tools/export_onnx.py --exp $TR/yolox_exps/football_yolox_${s}.py --ckpt $DATA_DIR/ckpt/football_yolox_${s}_box1_latest.pth \
     --size 320 --out $E/football_yolox_${s}_box1_latest_320 > $TR/logs/export_football_yolox_${s}_box1_latest_320.log 2>&1
done
bases="football_yolox_s_box1_latest_640 football_yolox_tiny_box1_latest_416 football_yolox_nano_box1_latest_416 football_yolox_tiny_box1_latest_320 football_yolox_nano_box1_latest_320"
for b in $bases; do
  python $TR/tools/quantize.py --model $E/$b.onnx --fp16 --int8 > $TR/logs/quant_$b.log 2>&1
  python $TR/tools/quantize.py --model $E/$b.onnx --int8 --exclude-head > $TR/logs/quant_${b}_fphead.log 2>&1
done
conda activate football-cv
for b in $bases; do
  for v in "" _fp16 _int8 _int8_fphead; do
    [ -z "$v" ] && [[ $b == *_416 || $b == *_640 ]] && continue
    python $TR/domain_eval/evaluate.py --model $E/$b$v.onnx --classes person=0,ball=1 --name $b$v > $TR/logs/domain_$b$v.log 2>&1
    echo "eval $b$v rc=$?"
  done
done
echo ALLDONE
