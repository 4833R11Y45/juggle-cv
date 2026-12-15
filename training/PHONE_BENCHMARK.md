# Phone readiness: measured on x86, phone speed UNVERIFIED

**No phone was available.** All latencies below come from this machine: i5-13420H, RTX 3050 6 GB, WSL2, ONNX Runtime 1.32 (CUDA / CPU EP).
- They are **not** phone numbers, and no phone fps is estimated from them.
- The GPU and CPU were shared with another job, so the spreads are wide.
- Each figure is the median of up to 50 runs after 10 warm-up runs, with the p10-p90 spread in brackets.
- Raw data: `results/bench_detectors_box2.json`, `results/bench_baselines_rerun.json`, `results/bench_pose.json`.

## Detectors (domain set: ball recall @0.15 / AP50 / person recall @0.35)

| Variant | Size (MB) | Recall @0.15 | AP50 | Person recall | CUDA (ms) | CPU 1 thread (ms) | CPU 2 threads (ms) | CPU 4 threads (ms) |
|---|---|---|---|---|---|---|---|---|
| COCO YOLOX-M 640 (current) | 101.3 | 0.959 | 0.983 | 0.998 | 24.6 (24.0-38.0) | 622 (613-639) | 360 (339-391) | 250 (223-274) |
| COCO YOLOX-S 640 | 35.9 | 0.901 | 0.970 | 0.996 | 13.2 | 237 | 137 | 104 |
| COCO YOLOX-Tiny 416 | 20.2 | 0.814 | 0.928 | 0.989 | 6.0 | 57 | 32 | 25 |
| COCO YOLOX-Nano 416 | 3.7 | 0.731 | 0.878 | 0.983 | 5.0 | 15 | 9 | 8 |
| FT S 640 fp32 | 35.8 | 0.981 | 0.988 | 0.972 | 12.3 | 226 | 125 | 92 |
| **FT S 640 fp16** (accurate) | 17.9 | 0.981 | 0.988 | 0.972 | **8.3** | 232 | 132 | 96 |
| FT S 640 int8 | 9.5 | 0.985 | 0.987 | 0.965 | 31.4* | 77 | 44 | 33 |
| FT Tiny 416 fp32 | 20.2 | 0.978 | 0.987 | 0.967 | 6.0 | 56 | 30 | 22 |
| FT Tiny 416 fp16 | 10.1 | 0.978 | 0.987 | 0.967 | 5.7 | 59 | 33 | 24 |
| **FT Tiny 416 int8** (mobile) | **5.5** | 0.978 | 0.982 | 0.974 | 16.2* | **21.4** | **13.8** | **11.8** |
| FT Tiny 416 int8, float head | 5.5 | 0.978 | 0.983 | 0.970 | 14.8* | 23.6 | 13.8 | 12.9 |
| FT Tiny 320 fp32 | 20.2 | 0.959 | 0.971 | 0.978 | 4.5 | 34 | 19 | 16 |
| FT Tiny 320 int8 | 5.5 | 0.964 | 0.965 | 0.974 | 14.9* | 13.4 | 8.9 | 7.4 |
| FT Nano 416 int8 (round 1) | 1.5 | 0.794 | 0.732 | 0.430 | — | 18.7 | — | — |

\* On CUDA, the QDQ models run their Q/DQ nodes on the CPU. Ignore these figures.

**Precision on the domain set** (round 2):

| Variant | Precision @0.15 | Precision @0.30 |
|---|---|---|
| FT S 640 | 0.940 | 0.971 |
| FT Tiny 416 | 0.904 | 0.959 |
| FT Tiny 416 int8 | 0.896 | 0.962 |
| COCO-M | 0.947 | 0.968 |

## Pose (RTMPose Halpe-26, 256x192)

Agreement is measured against RTMPose-m on the same labelled person box. Distance columns are p90 in ball radii.

| Variant | Size (MB) | Knees | Ankles | Heels | Toes | Left/right feet swaps | CUDA (ms) | CPU 1 / 2 / 4 threads (ms) |
|---|---|---|---|---|---|---|---|---|
| m (current) | 55.7 | ref | ref | ref | ref | — | 4.9 | 36.2 / 19.8 / 15.8 |
| s fp32 | 22.8 | 0.34 | 0.47 | 0.58 | 0.81 | 32 | 4.7 | 13.7 / 7.8 / 6.7 |
| s fp16 | 11.4 | 0.35 | 0.47 | 0.58 | 0.82 | 34 | 3.5 | 13.9 / 7.9 / 5.3 |
| t fp32 | 14.0 | 0.56 | 0.68 | 0.79 | 1.23 | 56 | 3.1 | 8.6 / 4.9 / 3.7 |
| t fp16 | 7.0 | 0.53 | 0.67 | 0.79 | 1.24 | 56 | 2.8 | 8.5 / 5.0 / 4.3 |
| t / s int8 (all attempts) | 3.7 / 5.9 | 8.6 / 10.0 | 8.6 / 13.6 | 11.0 / 11.8 | 12.7 / 14.5 | 545 / 601 | — | broken; do not use |

**Licence and keypoint order:** RTMPose weights are Apache-2.0 (MMPose). They were trained on OpenMMLab "Body7", whose component datasets carry their own terms; this is UNVERIFIED for redistribution of derived outputs.

The Halpe-26 order is identical to m: same SimCC heads and pipeline.json. Distances to m are small and left/right swaps are rare relative to 460 frames, which is consistent with the order matching.

## Mobile compatibility checks

These come from ORT tooling on x86: `check_onnx_model_mobile_usability` and `convert_onnx_models_to_ort`.

| Model | NNAPI nodes (partitions) | CoreML nodes | Notes |
|---|---|---|---|
| FT Tiny 416 fp32 / fp16 | 273/275 (3) | 273/275 | The 2 upsample `Resize` nodes are flagged "dynamic shape" and split the graph. Replacing scales with constant sizes (`tools/fix_resize_static.py`) did not clear the flag. Checker says "should perform well: NO" |
| FT Tiny 416 int8 (QDQ) | 1101/1103 (3) | 273/1103 | CoreML NeuralNetwork cannot take Q/DQ |
| FT S 640 fp16 | 457/459 (3) | 457/459 | same Resize issue |
| RTMPose-t (batch fixed to 1) | 157/165 (9) | 156/165 | HardSigmoid and ReduceSum not supported by NNAPI; 9 partitions, so the checker recommends the CPU EP |

- **ORT format:** tiny 416 fp32, tiny 416 int8 and RTMPose-t were converted to `.ort` with the ARM target and runtime optimisation (attached to [release v0.1.0](https://github.com/4833R11Y45/juggle-cv/releases/tag/v0.1.0), with `required_operators.with_runtime_opt.config` for a reduced build). Reloaded on x86, they match ONNX to within 8e-6.
- **XNNPACK:** UNVERIFIED. The installed ORT wheels have no XNNPACK EP; the CPU EP (MLAS) is the measured path.
- **aarch64 emulation:** not run. qemu-aarch64 is not installed and there is no sudo. ARM functional correctness is UNVERIFIED.
- **FP16 on phone CPU:** UNVERIFIED. On x86 the fp16 models only halve the file size and give no CPU speed-up; any gain depends on the phone's fp16 kernels or GPU/NNAPI.

## Recommendation

| Profile | Detector | Pose | Why |
|---|---|---|---|
| **accurate** (GPU / desktop) | FT S 640 fp16 | m (unchanged) | Ball recall 0.981 vs 0.959 for COCO-M, ROI recall 0.993 vs 0.920, 3x faster than M on CUDA. Costs: person no-box in 8 of 460 frames, diameter about +2.9 % vs hand (COCO-M +0.5 %) |
| **mobile** (CPU EP) | FT Tiny 416 int8 (5.5 MB) | s fp32 (22.8 MB), or t fp32 if speed-bound | Recall 0.978 at 12-21 ms on x86 CPU (COCO-Tiny 0.814). Pose s keeps toes within 0.81 ball radii (p90) of m; t gives 1.23 |

On-device latency, thermal behaviour and NNAPI/CoreML speed are UNVERIFIED and need a real phone run.
