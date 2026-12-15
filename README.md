# juggle-cv

[![CI](https://github.com/4833R11Y45/juggle-cv/actions/workflows/ci.yml/badge.svg)](https://github.com/4833R11Y45/juggle-cv/actions/workflows/ci.yml)

Turns a video of someone juggling a football into data: every touch, the body
part that made it, and how long and how high the ball flew.

![Overlay on a development clip: 7 s at real time, 12 fps](docs/demo_43513.gif)

**What it does.** Finds the ball and the player's pose in each frame, fits a
parabola to every flight, and takes each touch from where two flights meet, so
touch times are finer than one frame. The ball's known size turns pixels into
metres. You get an annotated video plus JSON and CSV. It runs locally on ONNX
Runtime, on GPU or CPU.

| | |
|---|---|
| **0.90 recall / 0.96 precision** | unseen, clearer footage (5 clips), default profile |
| **0.69 recall / 0.81 precision** | all 15 unseen clips, 10 of them blurry 320x240 amateur video, default profile |
| **28 MB of models** | the `mobile` profile, INT8 ball detector; 0.67 / 0.73 on the same 15 clips |

**Why the detector was fine-tuned.** On sharp development clips, a YOLOX
detector trained further on football images scored slightly worse than the
stock COCO model. On unseen blurry clips it doubled recall, from 0.26 to 0.55. Its
weakness was players cut off by the frame edge, so the default profile uses
the fine-tuned model for the ball and the stock model for the player.

**How it was made.** AI agents wrote the code, trained the detector and
labelled the test clips, under human direction. No person has recounted the
test labels yet, so read the scores as agreement with an AI labeller.

Phone speed has not been measured yet. Test method and failures:
[How well does it work](#how-well-does-it-work) and
[docs/EVALUATION.md](docs/EVALUATION.md).

## More examples

| | | |
|---|---|---|
| ![43513 overlay, 3.5 s](docs/43513.gif) | ![43487 overlay, 3.5 s](docs/43487.gif) | ![42541 overlay, 3 s](docs/42541.gif) |
| *43513, development clip (first run before any work on it), real time.* | *43487, development clip, night session, real time.* | *42541, development clip, slow-motion portrait close-up.* |

How to read the overlay: the **yellow line** is where the ball was actually
detected since the last touch (the last 0.4 s at most). The **solid white
curve** is a parabola fitted to the detections of the current flight; it ends
at the latest detection. The **dashed white
curve** is the prediction of where the ball will go next, drawn from the
detections so far only; it appears a short time after each touch and stops
at the height where the earlier touches happened. The **dot** on the ball
marks where it was struck, and the coloured label names the body part
("Foot" without a side means the side could not be told from the image).
The HUD in the corner counts touches, shows the last flight time and apex
height, and has a timeline with one tick per touch. The GIFs are cut from the
overlay videos at 8 fps and reduced in size (ffmpeg, 256-colour palette), so
the key inside the HUD is hard to read in them; in the full-resolution
overlay videos that `juggle-cv analyze` writes it is legible.

## How well does it work

Tested on 15 clips the pipeline had never seen. A separate AI
agent ("the tester") marked every contact frame by frame before seeing any
output; no person has checked those labels yet. Recall is the share of
real contacts that were found; precision is the share of reported touches
that were real. A match is within ±2 frames.

| Profile | Clearer footage (Kinetics-600, 5 clips, 71 contacts) | Blurry 320x240 footage (UCF101, 10 clips, 108 contacts) | All 15 clips (179 contacts) |
|---|---|---|---|
| `accurate` (default) | **0.90 / 0.96** | 0.55 / 0.69 | **0.69 / 0.81** |
| `pretrained` | 0.87 / 1.00 | 0.26 / 0.72 | 0.50 / 0.89 |
| `mobile_split` | 0.86 / 0.87 | 0.55 / 0.66 | 0.67 / 0.75 |
| `mobile` (first run only) | 0.86 / 0.86 | 0.55 / 0.63 | 0.67 / 0.73 |

*Recall / precision.*

* On the clearer footage the default profile finds about nine in ten
  contacts, and nearly everything it reports is real.
* It found all 38 contacts the tester was certain of.
* Fine-tuning the ball detector doubled recall on the blurry clips, from 0.26
  to 0.55.
* Even the 28 MB `mobile` profile stays close to the default on these clips.

The limits:

* On small, blurry clips it finds about half the contacts.
* Status `ok` is not a guarantee. On the default profile, seven of the 15
  clips were poorly counted without a clear warning in the first run. Guards
  written afterwards brought that down to five.
* The guards are cautious: on the default profile they also exclude 19% of
  the frames the tester judged usable.
* The table, except the `mobile` row, is the second run on the same clips,
  made after the guards were written. Nothing was tuned on the clips and the
  scores barely moved (default: 0.70 / 0.80 before), but the second run is
  not fully independent.

Per-clip failures, the guards, the ten development clips and the tester's
earlier rounds are in [docs/EVALUATION.md](docs/EVALUATION.md).

## Models: what was trained, and the twist

The first version used COCO-pretrained YOLOX-M (ball = "sports ball") and
RTMPose-m. YOLOX-S and YOLOX-Tiny were then fine-tuned on two classes
(person, ball), and quantised versions were exported for phones; the model
card is `training/export/MODEL_CARD.md` and the phone notes are
[training/PHONE_BENCHMARK.md](training/PHONE_BENCHMARK.md).

The twist: on the ten sharp development clips the fine-tuned detector looked
like a loss end to end (in-scope recall/precision 0.57/0.87 against 0.60/0.92
for COCO-M; its person class also misses a body cut by the frame edge on
42541). On the unseen low-resolution UCF101 clips it roughly doubled recall
(0.27 → 0.56). The development clips were too clean to show what the
fine-tuning was for. The default profile now takes the ball from the
fine-tuned S and the person from the pretrained COCO-M, which runs only once a
second with the person box carried forward from the pose keypoints in between.

**Detectors on 460 AI-checked frames from the development clips** (model
card; evaluation only, nothing trained or calibrated on them; ball recall at
score 0.15):

| Model | Ball AP50 | Ball recall | ROI-pass recall | Person recall | Frames with no person box | Ball diameter vs AI readings (median) |
|---|---|---|---|---|---|---|
| COCO YOLOX-M 640 | 0.983 | 0.959 | 0.920 | 0.998 | 0 | +0.5% |
| COCO YOLOX-S 640 | 0.970 | 0.901 | 0.803 | 0.996 | 0 | n/m |
| COCO YOLOX-Tiny 416 | 0.928 | 0.814 | 0.808 | 0.989 | n/m | n/m |
| Fine-tuned S 640 | 0.988 | 0.981 | 0.993 | 0.972 | 8 | +2.9% |
| Fine-tuned Tiny 416 | 0.987 | 0.978 | 0.990 | 0.967 | 10 | +1.6% |

**Quantisation** (model card): FP16 halves the file with identical accuracy.
INT8 (static, QDQ, calibrated on 300 training images): S 0.985 and Tiny 0.978
ball recall, within 0.01 of FP32. Two failures: YOLOX-Nano INT8 collapses
(AP50 0.73 at 416, 0.16 at 320, false alarms above 80%), and every INT8
RTMPose attempt is broken (about 4% of keypoints within 2 px of FP32; a single
quantised convolution in the first stage is enough), so pose stays FP32/FP16.

**Profiles** (`--profile NAME`, defined in `configs/profiles.yaml`):

| Profile | Ball detector | Person detector | Pose | Model files | Dev in-scope R / P | Blind all-clip R / P | CPU fps, 1 / 4 threads | CUDA fps |
|---|---|---|---|---|---|---|---|---|
| `accurate` (default) | fine-tuned S, FP16 | COCO YOLOX-M, once a second | RTMPose-m | 17.9 + 101.3 + 55.7 MB | 0.58 / 0.87 | 0.69 / 0.81 | 3.14 / 5.72 | 25.4 |
| `pretrained` | COCO YOLOX-M | same model | RTMPose-m | 101.3 + 55.7 MB | 0.60 / 0.92 | 0.50 / 0.89 | 1.40 / 2.90 | 17.0 |
| `finetuned_s` | fine-tuned S, FP16 | same model | RTMPose-m | 17.9 + 55.7 MB | 0.57 / 0.87 | 0.70 / 0.80 (first run) | 3.23 / 5.38 | 24.4 |
| `mobile` | fine-tuned Tiny 416, INT8 | same model | RTMPose-s | 5.5 + 22.8 MB | 0.56 / 0.88 | 0.67 / 0.73 (first run) | 12.7 / 17.8 | n/a |
| `mobile_split` | fine-tuned Tiny 416, INT8 | COCO YOLOX-Tiny, once a second | RTMPose-s | 5.5 + 20.2 + 22.8 MB | 0.58 / 0.89 | 0.67 / 0.75 | 13.0 / 12.0 | n/a |

Speeds are inference throughput on one laptop (Intel i5-13420H, RTX 3050 6 GB
Laptop, WSL2, ONNX Runtime 1.32), clip 43487, 90 frames, median of 3 runs;
the CPU was shared with other jobs, so the 4-thread figures are noisy (see
[Speed](#speed)). INT8 models run their quantise/dequantise nodes on the CPU
under CUDA, so CUDA figures for the mobile profiles are not meaningful.
**Phone speed is unmeasured**: no phone was available. ORT-format files for an
ARM build and the operator list are attached to
[release v0.1.0](https://github.com/4833R11Y45/juggle-cv/releases/tag/v0.1.0)
(the `.ort` files and `required_operators.with_runtime_opt.config`); how to
measure on a device is described in
[training/PHONE_BENCHMARK.md](training/PHONE_BENCHMARK.md).

**Training** (model card): YOLOX 0.3.0 (Megvii, Apache-2.0) from the COCO
weights, 15 epochs, on 12,636 images with 11,372 ball and 39,545 person boxes:
Open Images V7 football and person images (annotations CC BY 4.0, images
CC BY 2.0, each checked; per-image attribution in
`training/export/ATTRIBUTION_openimages.tsv`), human-reviewed subsets of
box2boxcam (CC BY 4.0), pseudo-labels for persons from COCO YOLOX-L, and
ball-centred and truncated-body crops derived from these. Sources without a
licence, with non-commercial terms, or behind an NDA (SoccerNet and its
derivatives among them) were excluded. Training ran on Modal (an L40S GPU,
19 min for S and 12 min for Tiny; $5.64 for the whole training effort).
Attribution text: see [NOTICE](NOTICE).

## Scope

The target is the sport: ordinary keepy-uppies by one standing player, the
ball in free flight between touches. Freestyle (seated or lying juggling,
carries, balances, rolls, stalls held on the body) is out of scope by
decision; such stretches are marked and not counted rather than analysed.
Several players or balls in play are out of scope too.

The ten development clips are Mixkit stock videos (not redistributed; the
images in `docs/` come from them only). The blind-test clips come from the
research datasets UCF101 and Kinetics-600 and from archive.org; their videos
and frames are not redistributed and no image from them is in this
repository (citations in [Credits and licences](#credits-and-licences)).

## Contents

1. [More examples](#more-examples)
2. [How well does it work](#how-well-does-it-work)
3. [Models: what was trained, and the twist](#models-what-was-trained-and-the-twist)
4. [Scope](#scope)
5. [What it measures](#what-it-measures)
6. [How it works](#how-it-works)
7. [Design decisions](#design-decisions)
8. [Speed](#speed)
9. [Known limitations and what would fix them](#known-limitations-and-what-would-fix-them)
10. [Limitations, unsupported and untested (detail)](#limitations-unsupported-and-untested-detail)
11. [Install and run](#install-and-run)
12. [Adding a ball](#adding-a-ball)
13. [Tests](#tests)
14. [Credits and licences](#credits-and-licences)

Test results in full: [docs/EVALUATION.md](docs/EVALUATION.md).

## What it measures

Per touch (`touches.csv`, `analysis.json`):

* `t`: contact time in seconds from the first frame's timestamp, with a 1-sigma
  uncertainty `t_sigma`, and `frame_float`, the same time as a fractional frame
  index.
* `kind`: what happened (see the table below). Only `touch`, `launch` and
  `trap` count towards the touch total and the per-part counts.
* `body_part`: one of `left_foot`, `right_foot`, `left_shin`, `right_shin`,
  `left_thigh`, `right_thigh`, `head`, `chest`, `left_shoulder`,
  `right_shoulder`, `left_arm`/`right_arm` (hand or arm), `ground` or
  `unknown`. Left and right are the player's own sides. When the image cannot
  separate the sides, the label has no side (`foot`, `shin`, `thigh`; shown as
  "Foot") and `side_note` says why (legs overlap, legs appear crossed, player
  side-on, twisting, other leg not visible). The pose model's own side for
  these contacts is not reported: it was right in only 3 of 12
  checked by the AI tester. See [Left and right](docs/EVALUATION.md#left-and-right).
* `confidence` in [0, 1], the runner-up part, `observed` (false if the ball
  was not seen around the contact), `keypoint_score` (the lowest pose score
  among the keypoints that define the chosen part) and `contact_x_img`,
  `contact_y_img`, the estimated contact point on the ball surface.

| Event kind | Meaning | Counted |
|---|---|---|
| `touch` | ball in flight, struck by a body part, flies on | yes |
| `launch` | ball at rest or rolling, set in flight by a body part | yes |
| `trap` | ball in flight, stopped by a body part (a sole stop, a cushion that kills the ball): a fitted arc that ends in a stall | yes |
| `handball` | contact attributed to the hand or arm | no |
| `bounce` | ball in flight rebounds from the ground | no |
| `landing` | ball in flight comes to rest on the ground with no body part near | no |

Per flight (`flights.csv`; one row per fitted ballistic arc):

* `terminated`: true when observed contacts bound the arc at both ends. An
  arc whose fit simply ends (ball leaves the frame, track lost, clip ends) or
  whose contact was not observed is unterminated: `end_reason` says why, it
  has no flight time, and it is left out of the flight statistics.
* Flight time in video seconds, and in real seconds when the clip is detected
  as slow motion.
* Apex height above the launch point in metres, from the ball-size scale,
  with two uncertainties. `apex_height_sigma_m` is the scale error only (the
  spread of ball sizes over the arc and the ball tolerance).
  `apex_height_total_sigma_m` adds half the difference to the physics height
  below and, for arcs whose apparent ball size changed, half that change.
* A second height from physics alone, 0.5 g (t_rise / k)^2, its error from
  the launch-time uncertainty, and `heights_agree`: true when the two heights
  differ by less than twice their combined error (no fixed percentage).
* `height_flags`: the two heights disagree; the apex was not sampled
  (extrapolated, possibly above the frame); the ball's distance to the camera
  changed over the arc (`size_ratio` above 1.15, 90th vs 10th percentile of
  the apparent size); the flight is unterminated.

`analysis.json` also has `flight_stats` (counts of fitted, terminated and
unterminated flights, the median flight time over terminated flights, and the
median apex over terminated flights with a sampled apex and no depth change)
and `causal_prediction` (see [Overlay](#overlay)).

Per video: counts per body part, a status (`ok`, `no_ball`, `no_person`,
`insufficient_samples`, `suspect_orientation`, `partly_out_of_scope`,
`out_of_scope`, `partly_unobserved`, `ball_mostly_untracked`), warnings, and a
probe summary of the input. A `scope` block lists the ranges that are not
counted (`carry`, `out_of_scope: not standing`, `out_of_scope: more than one
player or ball`, `low_confidence: touches faster than this frame rate
resolves`, `low_confidence: ball not tracked`) and the fraction of the clip
they cover; totals count only
in-scope time, and uncounted touches are tallied separately. The overlay shows
a banner over those ranges and the counters do not move. Status becomes
`partly_out_of_scope` when 20% or more is marked and `out_of_scope` at 50%. The probe
covers container, codec, size, rotation, frame-rate statistics from the
timestamps, duplicated frames, audio and HDR tags.

### Scale

The ball is the ruler. By default it is a FIFA size 5 ball. The FIFA manual
gives the circumference range 68.0-70.0 cm; this project uses its
midpoint, 69.0 cm (a choice, not a figure from the manual), so the diameter is 0.2196 m ± 1.4%. Source: FIFA
Quality Programme for Footballs, Testing Manual 2018,
<https://digitalhub.fifa.com/m/4e93a32cd03542cf/original/testing-manual-fifa-quality-programme-for-footballs-2018.pdf>.
The balls in the development clips look like size 5 match balls, but neither their
size nor their model is verified. The diameter can be set per video
(`--ball-diameter` or `--ball`).

A second, independent scale comes from gravity. Each arc gives an apparent
gravity in pixels/s². Dividing it by 9.81 m/s² times the ball-size scale gives
`g_rel`. Real-time footage should give g_rel ≈ 1. Slow motion by a factor k
gives 1/k². When g_rel is consistent across arcs (relative spread ≤ 0.2) and
k > 1.15, the clip is flagged as slow motion, and real-time durations are
reported as video durations / k.

### Overlay

The images and GIFs in `docs/` are rendered with the default `accurate`
profile from the development clips only.

| | |
|---|---|
| ![43487 overlay](docs/still_43487_f0152.jpg) | ![42541 overlay](docs/still_42541_f0052.jpg) |
| *Night session, real time (k = 1.06).* | *Slow-motion clip: apparent gravity is 0.15 g, so the HUD shows the estimated factor (k = 2.58) and real-time durations.* |
| ![43490 overlay](docs/still_43490_f0125.jpg) | ![42540 overlay](docs/still_42540_f0046.jpg) |
| *Low-angle night clip.* | *Portrait 1080x1920 close-up: legs are mostly out of view, and legs the pose model extrapolates past the frame edge are not drawn.* |

The overlay video has the source's size, frame count and timestamps. It
shows:

* **The pose skeleton.** A limb is not drawn when a keypoint is below the
  score threshold, within 2% of the frame edge, outside the person box, or
  more than 1.6 times its median length over the surrounding second. A limb
  with a joint inside the ball circle is drawn only if it is the part
  credited with the current touch (the pose model often locks a wrist or
  knee onto the ball). A leg is hidden from the knee down (or from the hip)
  when the pose model has evidently extrapolated it past the frame edge: the
  knee or ankle lies in the border band (8% of the short side) and either the
  hip-knee-ankle line is straight or the ankle is not confidently seen.
  Around a touch whose side is uncertain both legs are drawn in a neutral
  colour, so the drawing never contradicts the label.
* **The ball outline** (the same circle the physics uses) and a **yellow
  trail**: the detected ball positions of the current flight only (it resets
  at every contact), over at most the last 0.4 s.
* **The flight arc**, set by `overlay.arc_mode`:
  * `causal` (default): a solid white curve fitted to this flight's ball
    positions seen so far, ending at the last one, then a dashed prediction
    of where the ball will go, stopping at the height where the earlier
    touches happened. The prediction appears only once the flight has been
    seen for 0.12 s and fades in. Nothing later in the video is used, except
    two clip-wide quantities: the gravity scale and where the flight started.
  * `past`: the hindsight fit, up to the last position seen.
  * `full`: the whole hindsight fit, the future part dashed. This is not a
    prediction; it is drawn from data the video has not shown yet.
* **At each event** a dot on the ball's surface where it was struck (it moves
  with the ball while it fades) and a short label in plain words ("Left
  foot", "Foot" when the side is uncertain, "Out of view" for a contact
  outside the frame, "Hand/arm (not counted)"). The label sits within 7 ball
  radii and at most 20% of the frame's short side from the contact, joined by
  a leader line; a contact outside the frame gets an arrow at the frame edge
  instead. Both fade within 0.35 s and only the latest event is shown, so
  labels never overlap each other.
* **The HUD**: touch count, last flight time and apex ("less certain" when
  the apex has a flag), counts per part, the clip timeline with one tick per
  event, and a key with line samples (yellow = ball path seen, white solid =
  fitted flight, white dashed = predicted path, dot = contact point). Its rows
  have fixed slots and never reorder, and its size is fixed for the clip.

The HUD corner and each label's position are chosen to cover as little as
possible of the player (the convex hull of the confident keypoints) and the
ball. The HUD changes corner only when its corner becomes covered, stays at
least 0.75 s in a corner (unless it would cover the ball), and is 25% smaller
on portrait frames. Each label's position is fixed for its lifetime. This
reduces overlap but does not remove it; see
[Overlay defects](docs/EVALUATION.md#overlay-defects-still-visible) for what is still wrong.

`analysis.json` reports how good the causal prediction is
(`causal_prediction`): for every terminated flight, at 20 ms steps, the
predicted time at which the ball reaches the next contact's height versus the
actual contact time, and the horizontal error there, binned by time since the
launching touch.

## How it works

The whole project in one picture: how the models are made, what runs on each
video, and how the result is checked. The text diagram below it gives the
detail of each runtime stage.

```mermaid
flowchart TD
  subgraph TRAIN["Model preparation (offline, training/)"]
    direction TB
    D1["Open Images V7 (CC BY 2.0)<br/>+ box2boxcam (CC BY 4.0)"] --> D2["Build 2-class dataset<br/>person, ball; close-up crops"]
    D2 --> T1["Fine-tune YOLOX-S and YOLOX-Tiny<br/>(Modal, L40S GPU)"]
    T1 --> E1["Export ONNX<br/>FP16, static INT8, ORT mobile format"]
    E1 --> E2["Domain check on 460 AI-checked frames<br/>MODEL_CARD.md, SHA-256 pins"]
    U1["Upstream pretrained<br/>COCO YOLOX (Megvii), RTMPose Halpe-26 (OpenMMLab)"]
  end

  E2 --> M["models/<br/>scripts/download_models.py, SHA-256 checked"]
  U1 --> M
  M --> P["Profile (configs/profiles.yaml)<br/>pretrained, accurate (default), finetuned_s, mobile, mobile_split"]

  V["Video, any frame rate or container"] --> A1

  subgraph INF["Inference per frame (ONNX Runtime, CUDA or CPU)"]
    direction TB
    A1["Probe and decode (PyAV)<br/>PTS timestamps, rotation, SAR, deinterlace, duplicate frames"]
    A1 --> B1["Ball detector<br/>full frame, ROI pass, tiled search"]
    B1 --> B2["Ball tracker<br/>constant-acceleration Kalman filter"]
    A1 --> C1["Person detector<br/>every frame, or every 1 s with the box<br/>carried forward from keypoints"]
    C1 --> C2["RTMPose, 26 keypoints<br/>people nearest the ball"]
    A1 --> G1["Camera motion<br/>LK features, RANSAC similarity"]
  end
  P --> B1
  P --> C1

  B2 --> K["Cache (.npz)<br/>keyed on video content, model hashes, config"]
  C2 --> K
  G1 --> K

  subgraph ANA["Analysis (NumPy, no model)"]
    direction TB
    H1["Stabilised ball track"] --> H2["Ballistic segmentation<br/>x linear, y parabolic in time; robust fits"]
    H2 --> H3["Touches<br/>arc boundaries, sub-frame contact time"]
    H3 --> H4["Body-part attribution<br/>nearest limb segment, left/right or abstain"]
    H2 --> H5["Flights<br/>flight time, height, landing-prediction error"]
    H6["Metric scale<br/>ball diameter (configs/balls.yaml) vs gravity"] --> H5
    H4 --> H7["Scope guards and status<br/>carry, not standing, several players, untracked ball"]
    H5 --> H7
  end
  K --> H1
  K --> H4

  H7 --> O1["analysis.json, touches.csv, flights.csv"]
  H7 --> O2["Overlay video<br/>skeleton, ball trail, fitted arc, prediction, HUD, timeline"]

  subgraph EVAL["Evaluation"]
    direction TB
    X1["117 unit tests"]
    X2["Encoding invariance<br/>scripts/eval_invariance.py"]
    X3["10 development clips<br/>contacts counted by an AI agent"]
    X4["Blind test, 15 unseen clips<br/>UCF101 and Kinetics-600"]
  end
  O1 --> X2
  O1 --> X3
  O1 --> X4
```

```
video ──► probe (PTS stats, rotation, SAR, interlace, HDR tags, audio)
  │
  ├─► decode (PyAV; deinterlace, SAR resize, rotate; duplicate-frame check)
  │
  ├─► detect      YOLOX (COCO: person 0, sports ball 32), full frame
  │   track       constant-acceleration Kalman filter, gates in ball diameters
  │   ROI pass    second detection on a crop around the prediction when the
  │               full frame finds nothing (or always, for small balls)
  │   tiled pass  while no ball is tracked, every 0.25 s of video time
  ├─► pose        RTMPose Halpe-26 on up to 2 people nearest the ball
  ├─► camera      LK features on the background, RANSAC similarity per frame
  │               ──► cache: outputs/<clip>/cache/frames_<detector>.npz,
  │                   keyed on file content, model hashes, inference config
  │
  ├─► physics     stabilised track ──► greedy ballistic segmentation
  │               (x linear, y quadratic in PTS time), robust fits,
  │               gravity prior from the clip's own clean arcs,
  │               flight / stall / irregular classes,
  │               contact time = closest approach of consecutive fitted arcs,
  │               or the end of a flight that runs into a stall (trap)
  ├─► attribution body-part segments in ball radii, ground, contact point,
  │               planted-foot penalty, left/right separability check
  ├─► flights     termination, two heights and their disagreement, flags,
  │               causal landing-prediction error
  ├─► report      analysis.json, touches.csv, flights.csv
  └─► overlay     same size, frame count and timestamps; H.264 yuv420p; audio copied
```

## Design decisions

**2D pose, not 3D.** One camera, an unknown camera height, and a player who is
often cut off by the frame. 3D lifting would add a learned depth prior that
nothing here can check. The question being asked ("which part touched the
ball?") is answered by 2D overlap between the ball and limb segments in the
image plane, with sizes in ball radii. 2D Halpe-26 also gives heel and toe
keypoints, which a foot needs.

**Touches from physics, not from keypoint proximity.** Between touches, the
ball is a projectile, so parabolas are fitted to the ball track. A touch is where
one fitted arc ends and the next begins: the time of closest approach between
the two curves, computed exactly as the roots of a cubic. This gives
sub-frame timing. The synthetic tests reach a mean error of 0.01-0.05 frames
at 10-240 fps, with instantaneous contacts. It also ignores feet that come
near the ball without touching it.

**Time from timestamps only.** Every time is a presentation timestamp
converted with the stream's time base, relative to the first frame. Frame
index / fps is never used. Variable-frame-rate input, non-zero start times
and odd time bases therefore need no special handling. Duplicated frames (the
same image under a later timestamp) are detected by image comparison and
excluded from the track.

**No per-video tuning.** Thresholds are in ball diameters or radii, fractions
of the frame, seconds, or diameters per second. Sample counts, such as the
minimum points per arc, are derived from the measured frame interval. Results
do not depend on the file name: the name only sets the output folder, and the
detection cache is keyed on the file's content, not its name. The only per-video input is the optional
ball diameter. Some values are chosen heuristics, such as limb thickness in
ball radii and the shin/foot split; `config.py` marks them as such.

**Camera motion.** All five clips are handheld or moving. Background features
outside the player and ball boxes give a per-frame similarity transform
(shift, rotation, zoom). The ball track is mapped into the first frame's
coordinates before fitting. Parallax and lens distortion are not modelled.

**Ball attribution.** Each body part is a set of 2D segments with a thickness
in ball radii, plus a disc for the head and a polygon for the chest. The part
nearest the ball surface wins. If two parts overlap, the tie goes to the one
nearer the contact point, which is taken on the ball surface opposite the
change in velocity. Keypoints below the score threshold (0.35, a heuristic) are
neither drawn nor used. A contact outside the frame, or more than 1.5
diameters from any observed ball position, is labelled `unknown` rather than
guessed. A bounce (`ground`) needs the ball's bottom at the level of the
standing feet and no foot within contact range.

**Small and large balls.** YOLOX takes a fixed 640x640 input. A crop around
the predicted ball is resized to that input, so the second pass sees a small
ball at a higher resolution. If the ball would be under 24 px in the
full-frame input (wide 4K shots), the crop pass runs on every frame.

**Models and licences.** Only Apache-2.0 or MIT weights: YOLOX (Megvii) and
RTMPose (OpenMMLab). No Ultralytics/AGPL code or weights.

## Speed

These are laptop figures; **phone speed is unmeasured**. Clip 43487
(1920x1080), `juggle-cv benchmark VIDEO --frames 90 --profile NAME --devices
cpu --threads N` (or `--devices cuda`) after a 2-frame warm-up, three runs per
setting, median with min-max in brackets. Machine: Intel i5-13420H, NVIDIA RTX
3050 6 GB Laptop GPU, WSL2 on Windows, ONNX Runtime 1.32. The CPU was shared
with other jobs during some runs, so the 4-thread figures are noisy and in
two profiles no faster than 2 threads.

Inference throughput, frames per second:

| Profile | CPU, 1 thread | CPU, 2 threads | CPU, 4 threads | CUDA | Peak memory, CPU |
|---|---|---|---|---|---|
| `accurate` (default) | 3.14 (3.12-3.15) | 5.26 (5.26-5.27) | 5.72 (5.54-5.99) | 25.4 (25.2-26.0) | 760-800 MB |
| `pretrained` | 1.40 (1.40-1.44) | 2.44 (2.42-2.47) | 2.90 (2.82-2.94) | 17.0 (17.0-17.3) | 640-680 MB |
| `finetuned_s` | 3.23 (3.22-3.31) | 5.49 (5.46-5.60) | 5.38 (4.51-6.11) | 24.4 (24.4-26.1) | 500-530 MB |
| `mobile` | 12.7 (12.4-12.8) | 17.6 (16.6-18.5) | 17.8 (17.8-19.2) | (16.0) | 320-360 MB |
| `mobile_split` | 13.0 (12.9-13.1) | 15.7 (14.5-16.2) | 12.0 (11.2-13.9) | (16.0) | 370-410 MB |

Per stage, ms per frame, CPU at 1 thread (CUDA for `accurate` in the last
column):

| Stage | `pretrained` | `accurate` | `mobile` | `mobile_split` | `accurate`, CUDA |
|---|---|---|---|---|---|
| decode | 6.9 | 6.9 | 6.7 | 7.2 | 6.4 |
| ball (and person) detection, full frame | 641 | 240 | 26 | 24 | 16.8 |
| ROI pass around the ball | 21 | 0 | 26 | 24 | 0 |
| person detection (once a second, averaged) | in detection | 28 | in detection | 2.7 | 1.4 |
| pose | 40 | 39 | 17 | 16 | 8.8 |
| camera motion | 4.9 | 4.8 | 2.7 | 2.4 | 4.5 |

* The ROI pass runs on almost every frame of 43487 under the 416-pixel Tiny
  models, because the ball is under 24 px in their input; lowering that
  threshold to 16 px saved about 18 ms per frame on the development clips but
  lost 3 matched contacts, so it stays at 24.
* Drawing the overlay costs about 18-28 ms per frame including a second
  decode; analysis (physics, attribution, scope) took 0.5-0.6 s for the
  whole 589-frame clip 43487 with `pretrained` (earlier measurement).
* INT8 models are slower on CUDA (their quantise/dequantise nodes run on the
  CPU), and FP16 gives no speed-up on this CPU; figures in brackets are not
  representative.
* Model file sizes are in [Models](#models-what-was-trained-and-the-twist).

## Known limitations and what would fix them

These are proposals, not plans; unless a bracket says otherwise, none of them is implemented or tested.

* **Carries, balances and rolls.** The pipeline only knows free flight and
  contact: a ball resting on the neck, rolled along the shin or balanced on
  the sole is cut into spurious traps, launches and touches (42544, 43511,
  43501). A fix would be an explicit "in contact" state: the ball moving with
  a body keypoint (small distance to it, matching velocity) for several
  frames, reported as one carry with a start and end time instead of a
  stream of touches. [Implemented: ball within 0.5 radii of a non-arm body
  part and slower than 3 diameters/s for at least 0.3 s (longer than any
  free-flight apex) becomes one uncounted `carry` range; touches at its
  start and end still count. Carries where the body moves fast are missed.]
* **Dense juggling at 24 fps.** A touch is found where two fitted arcs meet,
  and an arc needs a minimum number of samples. Low taps 3-8 frames apart
  leave 2-7 samples per arc at 24 fps, so most of them vanish (43511
  f0-300). Footage at 60 fps or more would give 2.5 times the samples per
  arc. Without it, short gaps could be handled by detecting abrupt velocity
  changes in the raw track instead of requiring a fitted arc on each side,
  at the cost of more false touches. [The frame-rate check now uses the
  intervals between the ball's low points and unexplained moving stretches,
  marks `low_confidence` ranges and gives a clip-level minimum fps; on
  43511 f0-300 the low points are 12-13 frames apart, so it still finds
  nothing to flag there.]
* **A ball detector fine-tuned for footballs.** [Done; see
  [Models](#models-what-was-trained-and-the-twist). It doubled recall on the
  low-resolution blind clips, but its boxes are 2-3% larger than the
  AI agent's readings, so metric heights from it come out about that much short (a
  stated uncertainty term, not corrected), and its person class misses
  bodies cut by the frame edge, hence the COCO person detector in the
  default profile.]
* **Pose on seated and lying bodies.** RTMPose is trained mostly on upright
  people; on 43501 and 42544 the skeleton tangles and shin and foot are
  confused. A pose model trained with more ground-level poses, or temporal
  smoothing of keypoints, would be needed. [Such footage is now marked
  `not standing` (leg length against torso, torso tilt) and not counted.]
* **Left/right needs leg identity tracking.** The pose model sometimes swaps
  the legs for a frame or two; the current rule abstains when the image is
  ambiguous but cannot catch a clean swap (43513 f146, f311). Tracking each
  leg through time (keeping the assignment that moves least from frame to
  frame) would catch single-frame swaps.
* **The 7% gap between ball-size and gravity scale** on the real-time
  development clips (g_rel ≈ 0.93) is not explained. Separating the causes
  would need footage with a known ball and a measured camera distance, or a
  calibrated lens.
* **Untested inputs.** No native footage at 50 fps or more and no phone
  footage (vertical, variable frame rate, stabilised) has been tested; the
  frame-rate handling is validated only on synthetic tracks and re-timed
  copies.
* **Low-resolution amateur footage** (the UCF101 blind clips, 320x240): about
  half the contacts are found with the fine-tuned detectors and a quarter
  with COCO-M. The ball is a few pixels across and blurred; more resolution
  or frame rate is the fix, not a rule change.
* **Chasing the ball, using the hands, walking off** are not recognised as
  out of scope by any dedicated rule. In the second blind run the guards for
  an untracked ball and several players flagged 27-60% of the frames the
  tester marked out of scope (round 1: 1-9%), while excluding 18-39% of
  in-scope frames; the rest of the out-of-scope frames were counted.
* **The status guards were written after the first blind run**, so the
  second run is not a fully independent test of them. In it they flagged most
  silent failures but left `ok` on the archive clip (`accurate`), the
  three-person clip (`mobile_split`) and g25, and newly flagged a clean clip
  (g20, `pretrained`).
* **The several-players guard needs two pose slots**, so it does not work in
  the `mobile` and `mobile_split` profiles (one slot each).
* **Phone deployment is unverified**: latency, NNAPI/CoreML/XNNPACK paths and
  ARM correctness were not measured (see
  [training/PHONE_BENCHMARK.md](training/PHONE_BENCHMARK.md)).

## Limitations, unsupported and untested (detail)

Known failure modes on the development clips:

* **Contacts at or beyond the frame edge.** A high kick at the top border
  (43490 f85.5), a thigh touch at the left edge (42540 f21.5) and a header
  with the ball mostly out of frame (42540 f275) are missed. Contacts more
  than 1.5 diameters from any observed ball position are labelled `unknown`.
* **Soft cushioning touches** that absorb a slow ball without reversing it
  (42541 f252) do not break the parabola enough to be seen.
* **Kick-ups from a rolling ball at the very start of a clip** (43490 f2.5)
  merge into the first arc.
* **Bounce followed at once by a sole trap** (43490 f288.5 + f290) is
  reported as one `trap`. A dribble with the sole (43490 f164-170) is one
  stall, not separate contacts.
* **Shin versus foot** on instep contacts with the knee raised: 3 of the
  tester's foot contacts (43490 f211, 43487 f285.5, f327) are labelled shin.
* **Hand versus thigh** when the hand is near the ball (43487 f436): arm
  attribution exists (`handball`, not counted) but did not win there.
* **Left/right**: errors are turned into "side uncertain" labels where
  the image cannot separate the legs; on the five newer clips 2 of 9 committed
  sides were still wrong (see [Left and right](docs/EVALUATION.md#left-and-right)). A side is
  withheld when the other leg is almost as close (margin below 0.2 radii).
* **Overlay drawing**: implausible limbs are hidden, but wrong joints with a
  plausible geometry are still drawn, and the HUD covers part of the player
  in the portrait close-ups; the frames are listed under
  [Overlay defects](docs/EVALUATION.md#overlay-defects-still-visible).
* **A false `suspect_orientation`** (fixed): on 42544 the sideways-curvature
  check fired (ratio 0.82, threshold 0.5) although the picture is upright,
  because most of its "flights" were carries with almost no curvature. The
  check now uses short raw-track windows with clear curvature (at least 0.2
  diameters), outside marked ranges, and needs at least 5 of them.
* **Slow motion that cannot be decided**: on 42537 the tester judged the
  footage slow motion from the images. Its arcs give two clusters of g_rel (0.48-0.68
  and 0.04-0.06) under a panning camera, so the evidence does not settle it.
  `scale.playback_speed` is now `undetermined` there (and on 42544), with a
  note, instead of silently assuming real time.
* **Depth changes within an arc** bias the metric scale for that arc. These
  arcs are flagged, not corrected.
* **g_rel ≈ 0.93 on presumably real-time clips** (see above). Heights from
  the ball scale and from gravity differ by about 7%; the total ± includes it.
* **Contact timing at a stall boundary** can be off by about a frame: on
  43490 the launch out of the sole dribble is reported at f171.3, where the
  tester sees the reversal at f170 (±1 frame).
* **A picture upside down without metadata** (content turned 180°) is
  detected from the direction gravity bends the raw track: short pieces of
  the track that a parabola fits well vote on whether they open towards the
  bottom of the image. On the five clips 90-100% of such pieces do; on the
  same tracks turned upside down 0-10% do (threshold 50%). The status becomes
  `suspect_orientation`.
* **A picture rotated without rotation metadata** (content turned 90°) is
  detected: arcs then curve sideways, the status becomes
  `suspect_orientation` and a warning says the outputs are unreliable. On
  the five clips the sideways/vertical curvature ratio is 0.02-0.08 (0.025-0.11
  over all ten with the windowed check); on the
  same tracks turned 90° it is 7-15 (threshold 0.5). Correcting the rotation
  automatically is not implemented.

Unsupported or untested (input handling):

* **Native high-frame-rate footage (50+ fps): untested.** It was validated
  only on synthetic tracks and re-timed copies.
* **HDR (PQ/HLG):** decoded, but there is no tone mapping. A warning is
  raised. Only a synthetic HDR-tagged file was tested, for "does not crash".
* **Real 4K footage: untested.** The small-ball crop pass is exercised only
  through its size rule.
* **Interlaced input** is deinterlaced (bwdif). This was tested on a
  synthetic interlaced file only.
* **Rotation** is supported in multiples of 90°. Other angles produce a
  warning and are ignored.
* **Odd frame sizes** are padded by one pixel in the output video (H.264
  4:2:0 needs even sizes).
* **Several balls:** a warning is raised when more than one confident ball is
  seen in over 10% of frames. Only one ball is tracked.
* **Several people:** pose runs on the two people nearest the ball, and the
  nearest person is used for each touch. Two jugglers sharing a ball are not
  handled.
* **Camera motion** is compensated with a 2D similarity model. Strong
  parallax, rolling shutter and lens distortion are not modelled.
* **Resuming:** detections are cached per video, and analysis and rendering
  re-run from the cache. Inference itself cannot resume partway through a
  video.
* **Other balls and sports:** only the football size registry is provided.
  Any ball COCO calls a sports ball should be tracked, but this is untested.
* **Frame rate warnings:** the minimum usable frame rate is derived from the
  time between the ball's low points (8 samples per flight on the shortest
  10%; `frame_rate_adequacy.min_fps_needed` in the JSON). Below it, or where
  touches come faster than that, the pipeline marks `low_confidence` ranges
  and warns. Those ranges are not counted.

## Install and run

```bash
conda env create -f environment.yml        # Python 3.11, env "football-cv"
conda activate football-cv                 # installs this package with pip -e
python scripts/download_models.py --all \
  --from https://github.com/4833R11Y45/juggle-cv/releases/download/v0.1.0   # into models/, SHA-256 checked
```

No model file is in the repository. Two kinds have to be downloaded:

* Upstream models, from pinned public URLs (fetched without `--from`):
  COCO YOLOX-Tiny, -S, -M and -L (Megvii release 0.1.1rc0) and RTMPose-m
  (OpenMMLab model zoo).
* Project models, published as release assets of this repository:
  `football_yolox_s_box2_latest_640_fp16.onnx`,
  `football_yolox_tiny_box2_latest_416_int8.onnx` and
  `rtmpose_s_halpe26_256x192.onnx`. They are the assets of release `v0.1.0`,
  at the base URL
  `https://github.com/4833R11Y45/juggle-cv/releases/download/v0.1.0`;
  `--from` also takes a local folder holding the files under those names.

Every file is checked against its SHA-256 pin in
`scripts/download_models.py`. The default profile (`accurate`) needs the
fine-tuned S, COCO YOLOX-M and RTMPose-m; `--profile pretrained` needs only
the upstream models.

`environment.yml` installs `onnxruntime-gpu[cuda,cudnn]`, which brings its own
CUDA and cuDNN libraries. ONNX Runtime falls back to the CPU if no GPU is
usable. On a machine without a GPU, `pip install -e .[cpu]` is enough.
`matplotlib` is only needed for `juggle-cv plot` (`pip install -e .[plot]`).

```bash
juggle-cv probe VIDEO                      # what the decoder sees
juggle-cv analyze VIDEO --out outputs      # full analysis + overlay video
juggle-cv batch Raw_video --out outputs    # every video in a folder
juggle-cv analyze VIDEO --no-video         # JSON/CSV only
juggle-cv analyze VIDEO --ball-diameter 0.205   # a smaller ball
juggle-cv review VIDEO                     # one crop per touch, for checking labels
juggle-cv plot VIDEO                       # y/x/diameter vs time with arcs and touches
juggle-cv still VIDEO 120 240 --dest docs  # overlay frames as images
juggle-cv benchmark VIDEO --frames 120 --devices cuda,cpu
juggle-cv analyze VIDEO --profile mobile   # fine-tuned YOLOX-Tiny INT8 + RTMPose-s, CPU; see configs/profiles.yaml
juggle-cv analyze VIDEO --threads 4        # CPU thread count for ONNX Runtime
```

Outputs go to `outputs/<video name>/`:

* `<name>_analysis.mp4`
* `analysis.json`
* `touches.csv`
* `flights.csv`
* `cache/frames_<detector>.npz`, the detections. A second `analyze` re-uses
  them only if the video content (size, time stamp and SHA-256 of three 1 MiB
  samples), the model files (SHA-256) and the inference settings (models,
  detection, tracking, camera) are unchanged; the log says which. Analysis and
  rendering always re-run. `--force` recomputes the detections.

Models are looked up in `$JUGGLE_CV_MODELS`, `--models DIR`, or `models/`
(relative to the working directory, then to the repository). If they are
missing, the error names the download command.

Settings live in `configs/default.yaml`. To change a setting, pass a smaller
YAML with only the keys to change: `--config my.yaml`.

## Adding a ball

The ball registry in `configs/balls.yaml` is optional:

```yaml
balls:
  size4:
    description: "Size 4 football (cite the source of these numbers)"
    circumference_m: 0.645            # nominal
    circumference_min_m: 0.635
    circumference_max_m: 0.655
```

The numbers above are only an example of the format, not a verified
specification. Entries may also give `diameter_m`, `diameter_min_m` and
`diameter_max_m` directly.

Then run `juggle-cv analyze VIDEO --ball size4`. Without a registry entry,
`--ball-diameter 0.205` gives a diameter directly. In that case the ±
uncertainty covers measurement scatter only. The default is FIFA size 5 (see
[Scale](#scale)).

## Tests

```bash
pytest -q        # 117 tests, under a minute on the machine above; no videos, models or GPU needed
```

* **Physics:** synthetic juggling tracks with noise, dropped samples and gross
  outliers at 10, 24, 25, 30, 50, 60, 120 and 240 fps, variable frame rate,
  and a non-zero start time. They check touch timing in frames, missed and
  extra touches, slow-motion factors from 1 to 4, apex heights, and no
  touches while the ball rests.
* **Video I/O:** files generated with PyAV and ffmpeg in h264 4:2:2 10-bit,
  4:4:4, full range, HEVC 10-bit, VP9/WebM, AV1/MKV, MPEG-4/AVI and ProRes/MOV.
  Also VFR, non-zero start, rotation metadata, non-square pixels, odd sizes,
  interlaced, HDR tags, audio passthrough, duplicated frames, and an exact
  timestamp round trip through the writer.
* **Attribution:** geometry on a synthetic skeleton: each body part,
  `unknown` far away, the low-score keypoint rule, ground versus launch, the
  nearest person, and scale invariance.
  Left/right separability (crossed legs, overlapping legs, side-on player)
  and the planted-foot rule.
* **Ball circles:** blur and border cuts, and the tracker accepting a ball
  cut by the bottom edge.
* **Flights:** synthetic `FrameData` (no video): terminated versus
  unterminated flights, both heights and the total uncertainty, and the
  sideways and upside-down picture checks.
* **Causal prediction and arc modes:** the causal fit ignores later samples,
  landing error is recorded, and each `arc_mode` draws.
* **Cache key:** a different file with the same name, size and time stamp,
  an inference config change, and a model file change each change the key;
  an analysis-only change does not.
* **Scope and guards:** carries, posture, frame-rate adequacy, an untracked
  ball, a second person near the ball, a second moving ball, the small-ball
  warning, the detector-bias uncertainty and the slow-motion evidence rule,
  on synthetic data.
* **Profiles and propagation:** every profile loads, names pinned model
  files and matches the pins when the files are present; the person-box
  propagation and its re-detect triggers.

## Credits and licences

* Code: MIT, © 2026 Abeer Ilyas (see `LICENSE`). Data and model attribution
  is collected in [NOTICE](NOTICE).
* YOLOX (Megvii-BaseDetection/YOLOX), Apache-2.0: COCO-pretrained ONNX exports
  from release 0.1.1rc0, and YOLOX 0.3.0 for the fine-tuning.
* RTMPose (OpenMMLab MMPose), Apache-2.0: RTMPose-m
  (`rtmpose-m_simcc-body7_pt-body7-halpe26_700e-256x192`) and RTMPose-s,
  Halpe-26. Their training datasets have their own terms, which have not
  been reviewed here.
* Fine-tuning data: Open Images Dataset V7 (Kuznetsova et al., 2020;
  annotations CC BY 4.0, Google LLC; each image CC BY 2.0 by its Flickr
  author, listed in `training/export/ATTRIBUTION_openimages.tsv`) and
  box2boxcam (T. Gillard, 2026, CC BY 4.0).
* Development footage: Mixkit stock videos 42524, 42540, 42541, 43487 and
  43490 (titles as in their file names), and 43513 ("Man juggling the ball
  very skilfully"), 43501 ("Soccer freestyler juggling the ball very
  skillfully"), 43511 ("Skilled freestyler juggling the ball in a parking
  lot"), 42537 ("Skillful female soccer player doing ball juggling") and
  42544 ("Professional freestyler doing skillful ball juggling"), from
  <https://mixkit.co/free-stock-video/>, under the Mixkit free licence. Not
  redistributed here, apart from the short overlay excerpts and stills in
  `docs/`.
* Blind-test footage (not redistributed; no frames or images from it are in
  this repository): UCF101 (K. Soomro, A. R. Zamir and M. Shah, "UCF101: A
  Dataset of 101 Human Actions Classes From Videos in The Wild",
  CRCV-TR-12-01, 2012), Kinetics-600 (J. Carreira et al., "A Short Note
  about Kinetics-600", 2018), and one archive.org clip: "Juggling Jack" by
  Chris Harvey (2006), CC BY 2.5, <https://archive.org/details/soccer_01>
  (file `juggling_jack01.mp4`). UCF101 and Kinetics-600 are research
  datasets; their videos remain under their owners' terms.
* Ball size: FIFA Quality Programme for Footballs, Testing Manual 2018 (link
  above).
