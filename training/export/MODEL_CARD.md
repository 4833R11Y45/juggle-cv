# Football person + ball detectors (YOLOX, 2 classes) — model card

All numbers below were measured; anything not measured is marked UNVERIFIED.

## Files (SHA-256 in `SHA256SUMS`)

Model binaries are not in the repository. [Release v0.1.0](https://github.com/4833R11Y45/juggle-cv/releases/tag/v0.1.0)
holds the S 640 fp16 and Tiny 416 int8 detectors, RTMPose-s fp32 and the
ORT-format files with their operator list. The other variants listed here were
built for the comparisons and are not published.

| File | Use | Input |
|---|---|---|
| `football_yolox_s_box2_latest_640.onnx` (+ `_fp16`, `_int8`, `_int8_fphead`) | **accurate** profile (fp16 on GPU) | 1x3x640x640 |
| `football_yolox_tiny_box2_latest_416.onnx` (+ `_fp16`, `_int8`, `_int8_fphead`) | **mobile** profile (`_int8` on CPU) | 1x3x416x416 |
| `football_yolox_tiny_box2_latest_320*.onnx` | lowest-cost option, less recall | 1x3x320x320 |
| `ort/*.with_runtime_opt.ort` | ORT-format (ARM target) for tiny 416 fp32 / int8 and RTMPose-t (batch fixed to 1) | |
| `pose/rtmpose_{t,s}_halpe26_256x192[_fp16].onnx` | RTMPose Halpe-26 t / s (upstream weights; fp16 = our conversion) | 1x3x256x192 |
| `ATTRIBUTION_openimages.tsv` | per-image author / URL / licence for all Open Images images used | |

## Interface (same as the current pipeline wrapper)

- Class order: **0 = person, 1 = ball**. The COCO baseline used 0 and 32.
- Input: BGR, 0-255 float, **no normalisation**. Letterbox to the square input, top-left aligned, with pad value 114.
- Output: `[1, N, 7]` raw YOLOX head (cx, cy, w, h, obj, cls0, cls1). The grid/stride decode and NMS happen **outside the graph**, as in `src/juggle_cv/models/yolox.py` (per-class NMS 0.45).
- Opset 17, simplified with onnxsim. Batch is fixed to 1.
- ONNX vs PyTorch on 20 val images: max abs diff below 1e-4 (`*.export.json`).
- Pipeline thresholds were kept unchanged: person 0.35, ball 0.15, acquire 0.30, ROI ball 0.10.

## Training

- **Code:** YOLOX 0.3.0 (Megvii, Apache-2.0), commit 6ddff482. Ultralytics was not used.
- **Init:** COCO-pretrained YOLOX-S / YOLOX-Tiny. The 2-class head starts from the COCO class rows 0 (person) and 32 (sports ball) (`train/make_init_ckpt.py`).
- **Recipe:**
  - 15 epochs; the last 3 without mosaic/mixup; 1 warm-up epoch.
  - Batch 32, SGD, lr 0.01/64 per image, fp16, seed 42.
  - Modal L40S, 19 min (S) and 12 min (Tiny).
  - The **final-epoch** checkpoint is shipped; there was no best-on-val selection.
- **Augmentation:** YOLOX mosaic (+ mixup for S), HSV, flip, ±10° rotation. Plus our domain augmentations (`yolox_exps/football_base.py`):
  - motion blur: p 0.35, kernel 5-25 px, random angle, 60 % of the time localised on the ball;
  - elliptical occluder paste: p 0.15;
  - large scale jitter: 0.3-2.0 for S, 0.5-1.5 for Tiny.
- **Data:** 12,636 images, 11,372 ball boxes, 39,545 person boxes (round 2). Built by `data/build_dataset.py` plus `data/closeups_and_refine.py`.

| Source | Licence | Used | Appearance |
|---|---|---|---|
| Open Images V7, class Football (/m/01226z) + Person/Man/Woman/Boy/Girl | boxes CC BY 4.0; images **CC BY 2.0** (each image checked) | train 3,490 imgs / 4,036 balls; val 44; test 154 | Flickr photos: amateur, youth and pro matches, mostly sharp daylight; ball min side 25-133 px (p10-p90). About 4 % of ball boxes are elongated (aspect > 1.5), which may include some American-football / rugby balls (label noise, not removed) |
| box2boxcam (Hugging Face, Thibault Gillard 2026) human-reviewed subsets | **CC BY 4.0** | train 1,074 (club_match 808, closeup 118, pitch_session_1 148); val 292; test 396 | iPhone sideline amateur matches, day and night, mostly tiny balls, heads blurred; ball labels only |
| Teacher labels (COCO YOLOX-L, our run) | derived | persons on Open Images (score ≥ 0.7, new boxes only) and box2boxcam (≥ 0.5) | — |
| Ball-centred crops | derived | 5,572 (side 4-10 ball diameters) | reproduce the pipeline's ROI pass |
| Truncated close-up person crops (round 2) | derived from Open Images train | 2,500 of 5,381 candidates; persons by teacher ≥ 0.5 | 9:16 / 1:1 / 16:9 crops cutting persons ≥ 200 px tall, mostly lower body |

**Excluded sources and why:**
- **Roboflow:** no API key was present in the environment, and none was created.
- **No licence, or no redistribution:** Soccana (no licence; SoccerNet-derived), sherjahongir (MIT but SoccerNet-derived), box2boxcam third-party annotations (frames not redistributable).
- **Non-commercial or NDA:** SoccerNet (NDA), SoccerReplay (CC BY-NC-SA), ImageNet soccer-ball (non-commercial).
- **Broadcast-only domain** (CC BY 4.0, excluded on domain match, not licence): Roboflow-origin football-ball-detection, keremberke football-object-detection.
- **Licence status:** COCO sports ball has mixed Flickr licences. It was not used directly; only the COCO-pretrained init was.
- **Quality:** box2boxcam auto-labelled subsets (unreviewed, grey masks).

**Attribution text (required for redistribution):**
> Trained on images from the Open Images Dataset V7 (Kuznetsova et al., 2020; annotations CC BY 4.0, Google LLC); each image is CC BY 2.0 by its Flickr author, listed in ATTRIBUTION_openimages.tsv. Also trained on box2boxcam (T. Gillard, 2026, CC BY 4.0). Model code: YOLOX (Megvii, Apache-2.0). Pose: RTMPose (OpenMMLab MMPose, Apache-2.0).

## Evaluation

### Domain set

- **Frames:** 460 frames from the 10 permitted clips, 46 per clip. 413 balls and 47 no-ball frames.
- **Checks:** every frame was checked by an AI agent looking at the image, not by a person. "Hand" in the tables and file names below means that agent's readings. 13 boxes were added or replaced, 5 choices were changed, 5 false proposals were rejected, and 6 ambiguous balls were turned into ignore regions.
- **Use:** evaluation only; nothing was trained or calibrated on these frames.
- **Labels:** `domain_eval/domain_eval_labels.json`. Frames are regenerated with `domain_eval/extract_frames.py`.
- **Groups:** original clips 203 balls, holdout clips 210 balls.

Full-frame pass, ball class:

| Model | AP50 | AP50-95 | Recall @0.15 | Recall @0.30 | Precision @0.15 / @0.30 | ROI recall @0.10 | No-ball false alarms @0.30 | Person recall @0.35 | Frames with no person box | Diameter bias vs hand (median, n=48) |
|---|---|---|---|---|---|---|---|---|---|---|
| COCO YOLOX-M 640 (current) | 0.983 | 0.917 | 0.959 | 0.937 | 0.947 / 0.968 | 0.920 | 0 % | 0.998 | 0 | +0.5 % |
| COCO YOLOX-S 640 | 0.970 | 0.846 | 0.901 | 0.845 | — | 0.803 | 0 % | 0.996 | 0 | — |
| COCO YOLOX-Tiny 416 | 0.928 | 0.757 | 0.814 | 0.751 | — | 0.808 | 0 % | 0.989 | — | — |
| COCO YOLOX-Nano 416 | 0.878 | 0.652 | 0.731 | 0.642 | — | 0.667 | 0 % | 0.983 | — | — |
| FT S 640, round 1 | 0.997 | 0.887 | 0.995 | 0.985 | — | 0.988 | 2.1 % | 0.926 | 27 | +2.4 % |
| **FT S 640, round 2** | 0.988 | 0.882 | 0.981 | 0.976 | 0.940 / 0.971 | 0.993 | 2.1 % (1/47) | 0.972 | 8 | +2.9 % |
| FT Tiny 416, round 1 | 0.986 | 0.848 | 0.981 | 0.981 | — | 0.990 | 0 % | 0.917 | 30 | +1.6 % |
| **FT Tiny 416, round 2** | 0.987 | 0.847 | 0.978 | 0.973 | 0.904 / 0.959 | 0.990 | 0 % | 0.967 | 10 | +1.6 % |
| FT Nano 416, round 1 | 0.976 | 0.791 | 0.971 | 0.956 | — | 0.988 | 2.1 % | 0.893 | 46 | +2.0 % |

**Breakdown by condition and clip.** Every condition and clip is in `../results/domain/*_metrics.json`.
- FT S round 1 vs COCO-M, recall @0.15: occluded 0.971 vs 0.868, edge 0.977 vs 0.841, small 0.988 vs 0.938, blurred 0.994 vs 0.955.
- Lowest clip recall: COCO-M 43513 0.891; FT S 0.974.

### Pose downstream of the person box

RTMPose-m was run from each detector's chosen person box and compared with pose from the COCO-M box. Distances are p90 in ball radii.

| Detector | Hips | Knees | Ankles | Heels | Toes | Toes > 1 radius |
|---|---|---|---|---|---|---|
| FT S, round 1 | 0.13 | 0.11 | 0.21 | 0.26 | 0.43 | 4.7 % |
| FT S, round 2 | 0.13 | 0.12 | 0.19 | 0.24 | 0.36 | 2.3 % |
| FT Tiny, round 2 | 0.13 | 0.11 | 0.17 | 0.22 | 0.38 | 3.4 % |

### Public (non-domain) splits, ball AP50

| Model | OI val (44 imgs) | OI test (154) | b2b val (292) | b2b test (396) |
|---|---|---|---|---|
| COCO YOLOX-M | 0.858 | 0.853 | 0.194 | 0.098 |
| FT S, round 2 | 0.967 | 0.917 | 0.443 | 0.218 |
| FT Tiny, round 2 | 0.965 | 0.901 | 0.200 | 0.104 |

## Quantisation

- **FP16:** onnxconverter-common with keep_io_types, so inputs and outputs stay fp32. Accuracy is identical to FP32 on the domain set.
- **INT8:** ORT static QDQ with per-channel symmetric int8 weights and asymmetric uint8 activations, MinMax calibration.
  - Calibration used 300 **training** images (150 full images, 150 ball crops, seed 0); no domain frames.
  - `_int8_fphead` keeps the final reg/obj/cls convs in float.
- **Domain results:**
  - S INT8: AP50 0.987, recall @0.15 0.985.
  - Tiny 416 INT8: AP50 0.982, recall @0.15 0.978. Both are within 0.01 of fp32.
  - AP50-95 drops by about 0.03-0.05; boxes get slightly looser.
- **Nano INT8 fails:** AP50 0.73 at 416 and 0.16 at 320, with false alarms above 80 %. Nano was dropped.
- **RTMPose INT8 fails:**
  - Fully quantised t and s: about 4 % of keypoints within 2 px of fp32.
  - A single quantised conv in the first CSP stage is enough to break it (`tools/pose_int8_sensitivity.py`).
  - Float head, and float for the 9 most sensitive convs, still fail.
  - Pose stays fp32/fp16.

## Known weaknesses

- **Ball diameter is about 2-3 % too large** against the AI agent's blind readings (S round 2: median +2.9 %; COCO-M +0.5 %).
  - It is also about 2 % too large against Open Images val/test labels (non-eval).
  - Metric scale ∝ 1/diameter, so metric distances would come out about 2-3 % short.
  - The source labels are not looser than the teacher (median ratio 1.006 on Open Images, 0.995 on box2boxcam), so teacher-refined boxes would not fix it.
  - No correction factor is applied: the only non-eval labelled data (Open Images) is not hand-audited, and box2boxcam points the other way (−1.7 %).
- **Persons:**
  - In 8 of 460 frames (S round 2) there is no person box at 0.35. Most are in clip 42541 (portrait close-up, truncated person).
  - COCO-M has none.
  - Mean person IoU against COCO-L-style labels is 0.898 vs 0.964.
- **False alarms:** 1 of 47 no-ball frames has a false ball at 0.30 (S).
- **Training length:** short (15 epochs). Validation AP had plateaued.
- **Repeatability:** one seed only, so run-to-run variance is unmeasured.
- **Domain evaluation size:** 460 frames from 10 clips (Mixkit), so per-clip numbers rest on 20-46 balls.
- **Persons are inferred in close-ups:** the teacher misses some legs-only persons in the close-up crops.
