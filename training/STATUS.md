# Status: complete (2026-12-15)

- Deliverables: `export/` (ONNX, ORT, SHA256SUMS, MODEL_CARD.md, attribution list) and `PHONE_BENCHMARK.md`.
- Recommended profiles:
  - **accurate:** `football_yolox_s_box2_latest_640_fp16.onnx`
  - **mobile:** `football_yolox_tiny_box2_latest_416_int8.onnx` with RTMPose-s fp32
- Modal spend: **$5.64** in total, from `modal billing report`, app juggle-train. No apps are left running. The volume `juggle-train` holds the dataset, runs and checkpoints.
- Reproduce:
  - `data/prepare_openimages.py`
  - `data/download_images.py`
  - `data/pseudo_persons.py`
  - `data/closeups_and_refine.py`
  - Modal: `modal_train/juggle_modal.py` (`prepare`, `prepare2`, `launch --tag _box2 --ds yolox_ds2 --sizes s,tiny --epochs 15,15`)
  - `train/fetch_export_eval.sh _box2 latest s tiny`
  - `train/quant_eval_box2.sh`
- Evaluation: domain labels are in `domain_eval/domain_eval_labels.json`; metrics in `results/domain/`; public splits in `results/public/`; pose in `results/pose_compare*.json` and `results/person_box_pose*.json`.
- Round-1 ONNX variants (superseded) were moved to `~/football_cv_data/export_box1/`.
