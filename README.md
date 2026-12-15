# juggle-cv

Analyse a video of someone juggling a football. For every touch, juggle-cv
reports when it happened (to a fraction of a frame) and which body part made
it. For every flight between touches, it reports the flight time and the apex
height in metres. The metric scale comes from the size of the ball. The output
is an annotated copy of the video plus JSON and CSV files.

Everything runs locally with ONNX Runtime, on a GPU if one is available and on
the CPU otherwise. The models are YOLOX (COCO-pretrained, and fine-tuned for
this project on a person and a ball class) and RTMPose, all Apache-2.0.
Profiles trade accuracy for size and speed, down to 28 MB of models for
phone-class CPUs (phone speed itself is unmeasured).

![Overlay on development clip 43513: 7 s at real time, 12 fps](docs/demo_43513.gif)

*Output of `juggle-cv analyze` on development clip 43513 (7 s, real time, reduced to 12 fps and 600 px for the GIF; the output video keeps the source size and frame rate).*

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

In short: on clean footage of one standing player doing ordinary keepy-uppies
it finds about nine in ten contacts and almost never invents one. On small,
blurred 320x240 amateur clips it finds about half. In the first blind test it
often reported status `ok` on that footage while being badly wrong; guards
written after that test now flag most of those clips, but not all (see the
second blind run below).

### Blind final test on unseen clips

After development stopped, a separate tester collected 17 unseen clips,
judged 15 of them usable, and labelled every contact frame by frame
**before** seeing any pipeline output. The pipeline was run once per
profile with default settings and scored against those labels (round 1).
The status guards described below were then written, on the development
clips only, and the tester re-ran the current code blind on the same clips
(current). Nothing was tuned on these clips, but because the guards were
written after round 1 showed what fails, the second run is not a fully
independent test of them.

* 10 clips from UCF101 (320x240, "SoccerJuggling", amateur, often blurred,
  duplicated frames, handheld cameras) and 5 from Kinetics-600 (higher
  resolution, mostly static). Two more clips were judged unsuitable (below).
* 179 contacts rated "sure" or "fairly sure" are the ground truth (38 sure,
  141 fairly sure; another 70 rated unsure are left out). A reported touch
  matches a contact within ±2 frames. Recall is against the tester's list;
  on blurred clips the list is itself uncertain, which is why only 38
  contacts are rated sure.

Recall / precision, sure and fairly-sure contacts, ±2 frames, round 1 →
current:

| Profile | UCF101 (10 clips, 108 contacts) | Kinetics-600 (5 clips, 71) | All 15 clips (179) |
|---|---|---|---|
| `accurate` (round 1: fine-tuned S alone; current: fine-tuned S ball + COCO person) | 0.56 / 0.69 → 0.55 / 0.69 | 0.92 / 0.94 → 0.90 / 0.96 | 0.70 / 0.80 → 0.69 / 0.81 |
| `pretrained` (COCO YOLOX-M) | 0.27 / 0.66 → 0.26 / 0.72 | 0.87 / 1.00 → 0.87 / 1.00 | 0.51 / 0.86 → 0.50 / 0.89 |
| `mobile_split` (fine-tuned Tiny INT8 + COCO person, RTMPose-s) | 0.55 / 0.65 → 0.55 / 0.66 | 0.86 / 0.86 → 0.86 / 0.87 | 0.67 / 0.74 → 0.67 / 0.75 |
| `mobile` (fine-tuned Tiny INT8, RTMPose-s), round 1 only, not re-run | 0.55 / 0.63 | 0.86 / 0.86 | 0.67 / 0.73 |

* The guards changed statuses, not detection: pooled recall moved by at
  most 0.02 and precision rose slightly because touches inside newly flagged
  stretches are no longer counted. On individual clips the count can change
  a lot (the three-person clip below went from 11 to 4 counted on
  `accurate`).
* On the 38 contacts rated sure, recall is 1.00 (`accurate`), 0.95
  (`pretrained`) and 0.92 (`mobile_split`), the same as round 1.
* Left/right (round 1) on contacts whose side the tester was confident of:
  21 correct, 2 wrong, 5 without a side (`pretrained`); 34 correct, 2 wrong,
  12 without a side (fine-tuned S); 34 / 2 / 9 (mobile profiles).
* The `pretrained` collapse on UCF101 is a detection failure: the COCO
  detector associates the ball in 3-74% of frames on those clips (round 1),
  the fine-tuned detectors in 60-100%.
* At ±3 frames all-clip recall / precision (current) rise to 0.72 / 0.85
  (`accurate`), 0.54 / 0.95 (`pretrained`) and 0.69 / 0.79
  (`mobile_split`): many extras are near misses in timing.

The two unsuitable clips, and what the pipeline did with them (round 1 →
current):

* a 15 fps archive.org clip of a freestyle trick with the ball pinned against
  the legs and often out of frame: `accurate` `partly_out_of_scope` with 13
  counted touches → `ok` with 14; `pretrained` `ok` with 0 →
  `ball_mostly_untracked`; `mobile_split` `ok` with 16 →
  `partly_out_of_scope` with 16.
* a Kinetics clip where a boy, a girl and an adult kick several balls:
  `accurate` `ok` with 11 → `out_of_scope` (4 counted); `pretrained` `ok`
  with 12 → `out_of_scope` (6); `mobile_split` `ok` with 14 → still `ok`
  with 11, because the several-players test needs two pose slots and is off
  in the mobile profiles.

What the guards fixed and what they did not, on the current code:

* **Now flagged:** `pretrained` on g04, g11, g22 and the archive clip
  (`ball_mostly_untracked`); the three-person clip on `accurate` and `pretrained` (`out_of_scope`).
* **Still wrong:** `mobile_split` reports `ok` on the three-person clip;
  `accurate` reports `ok` with 14 touches on the unsuitable archive clip;
  g16 (recall 0.07) and g25 (recall 0.20, precision 0.18-0.40) stay wrong on
  every profile without an adequate flag (g16 only `partly_out_of_scope`, g25
  `ok`).
* **New false alarm:** clean clip g20 (recall 0.57, precision 1.00 on
  `pretrained`; 0.93 / 1.00 on the others) is marked `ball_mostly_untracked` on `pretrained`.
* **Scope:** of the frames the tester marked out of scope (chasing the ball,
  hands, carries, other players), 34% are now flagged on `accurate`, 60% on
  `pretrained` and 27% on `mobile_split` (round 1: 1-9%). The cost is that
  19%, 39% and 18% of the frames the tester judged in scope are excluded
  (round 1: 6-14%).

Clips reported `ok` (or only `partly_out_of_scope`) while recall or
precision was poor:

| Profile | Round 1 | Current |
|---|---|---|
| `accurate` | 1hE, g01, g02, g03, g16, g22, g25 | g02, g03, g16, g22, g25 |
| `pretrained` | g01, g03, g04, g11, g16, g22, g24, g25 | g16, g25 |
| `mobile_split` | 1hE, g01, g11, g16, g25 | 1hE (`partly_out_of_scope`), g16, g25 |

Clips left these lists because they are now flagged (`partly_unobserved`,
`ball_mostly_untracked` and the like), not because they are counted better:
the touch counts on them are unchanged or nearly so.

Slow motion: in round 1 two clips were probably flagged as slow motion
wrongly (g01 and 1hE). Neither is flagged now (on 1hE `accurate` the
evidence is reported as too weak, g_rel 0.73). g25 is still flagged on
`accurate` (k 2.24) and `mobile_split` (k 2.29) and not on `pretrained`
(evidence too weak); whether g25 is really slowed is not known.

### Guards added after the first blind test

These follow from the round-1 failures, but each is a general rule with its
own justification, and none was tuned on the blind clips. Their effect on the
blind clips is measured above (second run, not fully independent of them);
the figures below are from the ten development clips.

* **Ball not tracked.** A stretch where the ball is not tracked for at least
  as many frames as a flight needs samples (8) could hide a whole
  touch-flight-touch, so it becomes a `low_confidence: ball not tracked`
  range and nothing is counted across it. Status is `partly_unobserved` from
  20% of the clip and `ball_mostly_untracked` from 50% (or when the ball is
  tracked in under half the frames).
* **Several players or balls.** Another person at least half the player's
  height with the ball within half that height of them, or another confident
  ball moving between frames, decided by a 1 s majority: the stretch is
  `out_of_scope: more than one player or ball`, and status follows the scope
  rules (`out_of_scope` from 50%). The person test needs two pose slots, so
  it is off in the mobile profiles (one slot).
* **Small ball.** The ball-size scale now carries a box-resolution term
  (1 px over the diameter); above 5% the output warns that the ball is small
  for the detector. The term is in every height uncertainty.
* **Detector bias.** Under the fine-tuned detectors the model card's measured
  diameter bias (+2.9% for S, +1.6% for Tiny) is added to the height
  uncertainty as a stated systematic term. No correction is applied.
* **Slow motion.** Flagged only with at least 4 arcs in the gravity estimate
  and an apparent gravity below the flag level by more than 2 sigma of the
  ball-size scale; otherwise `playback_speed` is `undetermined`, with a note.

Status on the development clips, `pretrained` profile, before → after the
guards: 42540 (ball tracked in 47% of frames) `ok` → `ball_mostly_untracked`;
42537 (ball out of frame, 76% tracked) `ok` → `partly_unobserved`; the other
eight unchanged (six `ok`, 43501 and 42544 `out_of_scope`, 43511
`partly_out_of_scope`). With the default profile 42540 is
`partly_unobserved` (60% tracked). No slow-motion flag changed, no clip got
the small-ball warning (the smallest median ball is 74 px), and on 43511 8-9%
of frames are marked as more than one player (a second person sits near the
ball). Counted touches on the clean clips did not change.

### Development clips

All ten Mixkit clips (42524, 42537, 42540, 42541, 42544, 43487, 43490, 43501,
43511, 43513) are development data: the rules were built and tuned on them,
partly after an independent tester's frame-by-frame counts, so their figures
are optimistic. In-scope recall / precision against the tester's lists
(±2 frames, contacts inside ranges the pipeline marks as out of scope or low
confidence excluded), with the guards:

| Profile | In-scope recall / precision | Matched / counted of in-scope contacts | Sides on the 38 tuning contacts (correct / wrong / none) | 42541: frames with no person box | g_rel, real-time clips 43490 / 43487 / 43513 / 43511 |
|---|---|---|---|---|---|
| `pretrained` | 0.60 / 0.92 | 140 / 152 of 232 | 31 / 0 / 7 | 0% | 0.93 / 0.93 / 0.98 / 0.94 |
| `accurate` (default) | 0.58 / 0.87 | 132 / 151 of 229 | 30 / 0 / 8 | 0% | 0.91 / 0.89 / 0.96 / 0.91 |
| `finetuned_s` | 0.57 / 0.87 | 132 / 151 of 230 | 30 / 0 / 8 | 17% | 0.91 / 0.89 / 0.96 / 0.91 |
| `mobile` | 0.56 / 0.88 | 141 / 160 of 252 | 27 / 0 / 11 | 17% | 0.95 / 0.92 / 1.00 / 0.92 |
| `mobile_split` | 0.58 / 0.89 | 137 / 154 of 236 | 27 / 0 / 11 | 0% | 0.95 / 0.92 / 0.99 / 0.92 |

The in-scope contact count differs between profiles because the marked
ranges depend on what is detected. Per-clip detail for `pretrained` is in
[Results on the development clips](#results-on-the-development-clips).

#### History: first run on the five newer development clips

A separate tester picked five new Mixkit clips, wrote down every contact they
could see frame by frame, and only then ran the pipeline once with default
settings. The table below is that first run. Since then the failures it
exposed have been worked on using these clips, so all ten clips are now
development data and none of the figures in this README is a held-out
result. A separate set of unseen internet videos is kept for the final test.

After that work the pipeline marks footage it does not handle (carries,
balances and rolls; a player who is not standing; touches faster than the
frame rate resolves) and leaves it uncounted instead of guessing. Measured
over the ten clips, on contacts inside the parts still counted: 140 of 237
found (59%) and 140 of 153 counted touches real (92%), against 186 of 355
(52%) and 186 of 242 (77%) before. 43501 and 42544 are now reported
`out_of_scope` (99% and 100% of each clip marked), 43511 `partly_out_of_scope`
(36% marked). Two real stretches are wrongly marked: the 43487 cartwheel
(f537-561, one contact) and one contact at the edge of the seated phase of
43511 (f494). The dense f0-300 stretch of 43511 is still not flagged.

| Clip | What is in it | Contacts listed by the tester | Counted touches reported | Matched (within 2 frames) | Extra | Status reported |
|---|---|---|---|---|---|---|
| 43513 | standing player, full body, camera moves | 29 | 23 | 22 | 1 | `ok` + camera-motion warning |
| 43501 | freestyle seated or lying on the floor | 37 | 27 | 19 | 8 | `ok` |
| 43511 | static wide shot, dense low juggling, neck and sole carries | 135 | 52 | 42 | 10 | `ok` |
| 42537 | upper body only, camera pans, ball leaves the frame | 9 | 8 | 4 | 4 | `ok` |
| 42544 | seated freestyle, close moving camera, ball mostly in continuous contact | 28 | 38 | 9 | 29 | `suspect_orientation` (for the wrong reason: nothing is rotated) |
| **All five** | | **238** | **148** | **96** | **52** | |

Pooled, 96 of the 238 listed contacts are found (40%), and 96 of the 148
reported touches match a listed contact (65%). The best case is the one clip
that looks like the development footage, 43513: 22 of 29 found, 22 of 23
reported touches real. The body part agrees on about 79% of matched
contacts. Of the contacts where the pipeline committed to a side and the
tester could verify it, 7 of 9 are correct; the two wrong ones are 43513 f146
and f311, labelled left foot where the player used the right.

Caveats on this ground truth: the tester marked every contact as approximate
(±2 frames) and none as "sure"; on dense stretches the list is probably
incomplete, so recall is measured against the tester's list, and the 65% is a
floor, because some of the extras were real contacts the tester had not
listed.

What failed in that first run, by clip (current state in brackets):

* **Dense juggling** (43511, f0-300): contacts 3-8 frames apart at 24 fps
  leave too few ball positions per arc to fit; most are missed, and the
  status is still `ok` with no warning about it (the frame-rate check reports
  the rate as adequate). [Still missed and not flagged: the ball's low points
  in that stretch are 12-13 frames apart, so the track gives no evidence of
  the faster contacts the tester saw.]
* **Continuous carries, rolls and balances** (neck, chest, sole, shin; 42544,
  43511, 43501): the ball is never in free flight, so the pipeline reports
  traps, launches and touches where no contact changes. [Now marked as
  uncounted `carry` ranges; the moving neck and head carries in 43511 are
  only partly marked, so some touches inside them still count.]
* **Seated or lying bodies** (43501, 42544): the pose model gives tangled
  skeletons, and shin and foot are confused. [Now marked `not standing` and
  not counted.]
* **Ball out of frame** (42537): contacts outside the frame become `unknown`
  events with zero confidence (6 of the 8 counted touches).
* **Heights on 42544 are not credible**: the ball-size and gravity scales
  disagree by a factor of about 4 (ratio 0.27). Its `suspect_orientation`
  status comes from the sideways-curvature check (median ratio 0.82,
  threshold 0.5) although the picture is upright. [Cause: most of its
  "flights" were carries and rolls with almost no curvature, so the ratio was
  noise. The check now uses short windows of the raw track with clear
  curvature, outside marked ranges; 42544 is no longer flagged.]

What held: the ball was accepted by the tracker in 76-97% of frames; the
ball-size and gravity scales agree to 0.98 and 0.94 on the two standing-player
clips (43513, 43511); and the camera-motion warning was raised on exactly the
four clips with a moving camera.

## Models: what was trained, and the twist

The first version used COCO-pretrained YOLOX-M (ball = "sports ball") and
RTMPose-m. A second developer then fine-tuned YOLOX-S and YOLOX-Tiny on two
classes (person, ball) and exported quantised versions for phones; the model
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

**Detectors on 460 hand-checked frames from the development clips** (model
card; evaluation only, nothing trained or calibrated on them; ball recall at
score 0.15):

| Model | Ball AP50 | Ball recall | ROI-pass recall | Person recall | Frames with no person box | Ball diameter vs hand (median) |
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
| `finetuned_s` | fine-tuned S, FP16 | same model | RTMPose-m | 17.9 + 55.7 MB | 0.57 / 0.87 | 0.70 / 0.80 (round 1) | 3.23 / 5.38 | 24.4 |
| `mobile` | fine-tuned Tiny 416, INT8 | same model | RTMPose-s | 5.5 + 22.8 MB | 0.56 / 0.88 | 0.67 / 0.73 (round 1) | 12.7 / 17.8 | n/a |
| `mobile_split` | fine-tuned Tiny 416, INT8 | COCO YOLOX-Tiny, once a second | RTMPose-s | 5.5 + 20.2 + 22.8 MB | 0.58 / 0.89 | 0.67 / 0.75 | 13.0 / 12.0 | n/a |

Speeds are inference throughput on one laptop (Intel i5-13420H, RTX 3050 6 GB
Laptop, WSL2, ONNX Runtime 1.32), clip 43487, 90 frames, median of 3 runs;
the CPU was shared with other jobs, so the 4-thread figures are noisy (see
[Speed](#speed)). INT8 models run their quantise/dequantise nodes on the CPU
under CUDA, so CUDA figures for the mobile profiles are not meaningful.
**Phone speed is unmeasured**: no phone was available. ORT-format files for an
ARM build and the operator list are in `training/export/ort/`; how to measure
on a device is described in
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

1. [How well does it work](#how-well-does-it-work)
2. [Models: what was trained, and the twist](#models-what-was-trained-and-the-twist)
3. [Scope](#scope)
4. [What it measures](#what-it-measures)
5. [Results on the development clips](#results-on-the-development-clips)
6. [Changes after review](#changes-after-review)
7. [How it works](#how-it-works)
8. [Design decisions](#design-decisions)
9. [Speed](#speed)
10. [Known limitations and what would fix them](#known-limitations-and-what-would-fix-them)
11. [Limitations, unsupported and untested (detail)](#limitations-unsupported-and-untested-detail)
12. [Install and run](#install-and-run)
13. [Adding a ball](#adding-a-ball)
14. [Tests](#tests)
15. [Credits and licences](#credits-and-licences)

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
  these contacts is not reported: it was right in only 3 of 12 checked by
  hand. See [Left and right](#left-and-right).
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
gives the circumference range 68.0-70.0 cm; I use its midpoint, 69.0 cm (my
choice, not a figure from the manual), so the diameter is 0.2196 m ± 1.4%. Source: FIFA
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
[Overlay defects](#overlay-defects-still-visible) for what is still wrong.

`analysis.json` reports how good the causal prediction is
(`causal_prediction`): for every terminated flight, at 20 ms steps, the
predicted time at which the ball reaches the next contact's height versus the
actual contact time, and the horizontal error there, binned by time since the
launching touch.

## Results on the development clips

**These are the clips the pipeline was developed and tuned on, and this
section uses the `pretrained` profile (COCO YOLOX-M, RTMPose-m) unless it
says otherwise.** Unseen footage is covered by the blind test in
[How well does it work](#how-well-does-it-work); expect new footage to look
more like that.

The first five development clips are 1080p stock clips from Mixkit (see
[Credits](#credits-and-licences)). The source files are 23.976 fps, H.264, without audio.
Three are landscape 1920x1080, and two (42541, 42540) are portrait 1080x1920. They are not in this repository.

### Contacts and labels against hand counts

Two people stepped through the clips frame by frame and wrote down every
contact before looking at the output: me for 42541, and an independent tester
for 43490, 43487, 42524 and 42540 (the tester marked each contact as sure or
unsure). "Matched" means within 2 frames. Part agreement is by part (foot,
shin, thigh, ...) over matched contacts that the pipeline attributed; side is
checked separately below. The counts were written before the output was
seen, but the pipeline was then changed after comparing with them (see
[Changes after review](#changes-after-review)), so the table measures fit to
these clips, not accuracy on new footage.

| Clip | Hand-counted contacts (sure + unsure) | Sure matched | Unsure matched | Extra | Part agreement | Counted touches reported |
|---|---|---|---|---|---|---|
| 42541 (slow motion; mine) | 11 + 1 | 11/11 | 0/1 (soft thigh cushion f252) | 0 | 10/10, plus 1 `unknown` (contact below the frame) | 11 |
| 43490 (tester) | 20 + 3 | 17/20 | 2/3 | 0 | 17/19 | 19 |
| 43487 (tester) | 36 + 11 | 36/36 | 5/11 | 1 | 36/41 | 41 |
| 42524 (tester) | 15 + 2 | 15/15 | 0/2 | 0 | 9/9, plus 6 `unknown` | 15 |
| 42540 (tester) | 6 + 10 | 4/6 | 4/10 | 1 | 4/4, plus 4 `unknown` | 8 |

The tester's 43490 count is 23 including unsure contacts; the earlier README
figure of 20 was my count and did not include the sole stop at f149.5, the
sole landing at f290 or the unsure f163.5. The sure contacts still missed:

* 43490 f2.5: kick-up from a rolling ball in the first frames, merged into
  the first arc;
* 43490 f85.5: a high kick at the top border; the ball leaves the frame;
* 43490 f290: the sole landing after a bounce at f288.5. The pipeline reports
  one `trap` at f287.2 where the tester sees a bounce and then a sole trap;
* 42540 f21.5: thigh at the left edge, ball barely in frame;
* 42540 f275: a header with the ball mostly out of frame (44% of 42540's
  frames have an accepted ball, against 90-98% on the other clips).

Label disagreements and extras, with my reading of the frames:

* Shin versus foot: 43490 f211, 43487 f327 (sure) and 43487 f285.5 (unsure)
  are labelled shin where the tester sees the foot. The ball centre lies
  beside the lower shin on these instep contacts; the shin/foot split is a
  modelling choice I have not fixed.
* 43487 f436: labelled `right_thigh`; the tester (unsure) sees the right
  hand/forearm. The wrist keypoint is on the ball and the thigh is also within
  contact range, so I cannot tell from the frames.
* 43487 f555.5 `right_shin` and f389.9 `right_foot` where the tester (unsure)
  sees a ground bounce.
* 43487 f300.8 (extra): the ball rises past the hip and drops next to the
  thigh at f300-301. The arc before it (f296-300) fits gravity and the one
  after it starts with a different velocity, so the pipeline reports a thigh
  touch. The tester saw no contact. From the frames I cannot tell whether the
  thigh brushed the ball; I count it as an extra.
* 42540 f337.9 (handball): the tester was unsure about a chest contact
  there. The player is a close-up with the ball at the bottom edge; I count
  it as an extra. A chest touch reported at f328.5 in the first round, with
  no visible contact, disappeared when the tracker started accepting balls
  cut by the frame edge (see below).
* 43490 f290: the sole lands on the ball 2.8 frames after the reported trap
  (f287.2); the bounce at f288.5 and the sole contact are merged.

### Left and right

Left/right is the player's own side. Side errors had one main cause, seen in
the frames: when the kicking foot meets the ball, the standing foot often
overlaps the ball in the 2D image (43490 f23, f250, f262; 43487 f327) and was
nearer the ball centre. A second cause is the pose model swapping the legs
during a kick, which shows up as legs that appear crossed relative to the hips
(43487 f48, f137; 42540 f179). The changes:

* the planted foot is penalised: an ankle that is slow, slower than the other
  ankle and lower (or at most a third of its speed) is treated as standing;
* a side is reported only when the image supports it: both hips visible, the
  player not side-on (hip separation at least 15% of the torso length), the
  shoulders and hips facing the same way, the relevant points of both legs
  visible and at least half a ball radius apart, and the legs not crossed.
  Otherwise the label is `foot`/`shin`/`thigh` without side, with a
  `side_note`;
* one exception, added in the second review round: when the only problem is
  that the legs appear crossed, the contact is with the foot or shin, and the
  player's facing direction is clear (at least two of hip order, shoulder
  order and the face agree), the side comes from the image position of the
  contacting ankle relative to the other one (facing the camera, the image
  right is the player's left). This trusts the hips over the pose model's
  leg names. Thigh contacts are excluded: crossing the knee in front of the
  body is a real movement, and the one crossed thigh contact in the tuning
  set (42540 f37) would have come out wrong.

Two sets of contacts with a side written down by the tester before seeing the
output: the 38 contacts used to develop these rules (I checked one of them,
43487 f475, in the frames and corrected it: the kicking foot is on the image
right, the player's left while facing the camera, so the pipeline's
`left_foot` was right), and a list for 42541 that the tester made in the
second round and that was not used for tuning (the image-position rule does
not fire there: the face is out of view, so the facing direction is unclear).

| | Correct side | Wrong side | No side given |
|---|---|---|---|
| 38 tuning contacts, first version | 27 | 9 | 2 (missed or `unknown`) |
| 38 tuning contacts, abstention | 29 | 0 | 9 (7 side uncertain, 1 `unknown`, 1 missed) |
| 38 tuning contacts, before the stability margin | 32 | 0 | 6 (4 side uncertain, 1 `unknown`, 1 missed) |
| 38 tuning contacts, now (margin 0.2 radii) | 31 | 0 | 7 (42524 f53 lost its side) |
| 42541 list (not used for tuning), now | 2 | 0 | 4 side uncertain, plus misses |
| Five newer clips, first run, committed sides the tester could verify | 7 | 2 | not counted |
| Five newer clips, now (43513 and 43511 sides) | 8 | 2 | 5 |

A side is now also withheld when the other leg's nearest part is within 0.2
ball radii of the winning part. Across nine re-encoded copies of 43487 and
42541 (471 touch pairs) 8 committed sides flipped left/right without this
margin, all with a margin of 0.09 radii or less; with it, none flip.

The 0 wrong on the 38 is a development-set (training) figure. On 42541's
second list the pipeline commits to a side 3 times and is right 3 times,
which is too few to estimate an error rate. On the five newer clips (first run) it was
wrong 2 times in 9 (43513 f146 and f311: left foot reported, right foot
used), so the side error rate on new footage is not zero. The pose model's own side for the side-uncertain
contacts was right in 1 of 7 on the tuning set and 2 of 5 on 42541, worse
than a coin, so it is no longer written to the output. Over all counted
touches in the five clips, 60 of 94 carry a side and 23 are side-uncertain
(the rest are `unknown`, head or chest). Tracking each leg's identity through
time (so a swap by the pose model in one frame is caught from its
neighbours) is not implemented.

### Detection

The detector is COCO-trained. COCO has no football class, only "sports ball"
(class 32), and that class finds the balls in these clips. Rates come from 30
evenly spaced frames per clip. I hand-labelled whether the ball was visible
(even partly) in each frame:

| Clip | Ball visible (hand) | Raw full-frame box on the ball | Accepted by the tracker | Accepted when not visible |
|---|---|---|---|---|
| 42541 | 30/30 | 30/30 | 30/30 | 0 |
| 42524 | 29/30 | 29/29 | 28/29 | 0/1 |
| 43490 | 28/30 (1 ambiguous excluded) | 28/28 | 28/28 | 0/1 |
| 43487 | 30/30 | 30/30 | 30/30 | 0 |
| 42540 | 15/30 | 14/15 | 12/15 | 0/15 |

All of these rates count detector boxes only. Positions predicted by the
tracker are never counted as detections and never enter the physics.
`analysis.json` also gives whole-clip rates. One is the share of frames with
any full-frame ball box above threshold, including false ones. The other is
the share with a box accepted by the tracker.

### Ball size check

The diameter of each detection is the shorter side of the detector box. Motion
blur stretches the box along the motion, so the shorter side is the better
estimate. For a ball cut by the image border, the side along the border is used
instead, and the centre is moved one radius in from the inner edge. I compared
the drawn circle with the ball edge on 10 zoomed crops per clip:

* Ball inside the frame: the circle sits on the visible edge in most crops. In
  some blurred crops it is up to about 5% small. This is a visual judgement,
  not a pixel measurement.
* Ball cut by the border: before the border handling, the diameter was
  underestimated by up to about 45% (42524, 42540). With it, the circle matches.
* Ball moving towards the camera within one arc (42540 f411): one diameter per
  arc underestimates the ball near the camera by about 25%. Such arcs are now
  flagged with `depth_change`.

The ± on heights covers measurement scatter and the ball-size tolerance only.
The detector's box-to-edge bias is not included. The check above suggests it
is a few per cent.

### Scale, slow motion and heights (default settings)

Flights are counted two ways: every fitted ballistic arc (one row of
`flights.csv` each) and the terminated ones, bounded by observed contacts at
both ends. Flight times, apex ranges and the agreement columns use terminated
flights only. The apex median excludes arcs whose apex was not sampled or whose
ball size changed.

| Clip | Associated ball rate | g_rel (median, spread) | k | Flights fitted / terminated | Flight time, median (range), video s | Apex, median (range), m | Heights agree | Depth change |
|---|---|---|---|---|---|---|---|---|
| 42541 | 98% | 0.151 (0.030) | 2.57, flagged | 11 / 8 | 1.24 (1.00-2.00); real 0.48 | 0.29 (0.18-0.68) | 7/8 | 0/8 |
| 42524 | 97% | 0.623 (0.026) | 1.27, flagged | 16 / 13 | 0.68 (0.57-0.81); real 0.53 | 0.30 (0.23-0.56) | 8/11 | 2/13 |
| 43490 | 91% | 0.931 (0.043) | 1.04 | 19 / 11 | 0.54 (0.46-0.57) | 0.29 (0.21-0.35) | 6/11 | 0/11 |
| 42540 | 47% | 0.414 (0.035) | 1.55, flagged | 13 / 2 | 0.61 (0.57-0.66); real 0.40 | 0.24 (0.20-0.28) | 2/2 | 0/2 |
| 43487 | 99% | 0.929 (0.026) | 1.04 | 43 / 39 | 0.54 (0.22-0.91) | 0.34 (0.02-1.29) | 8/35 | 3/39 |

"Heights agree" and the apex columns count the same flights as
`flight_stats` in `analysis.json`: terminated flights with a sampled apex and
no depth change (`heights_used`), of which `heights_methods_agree` agree
within 2 sigma.

How to read this:

* The two night clips (43490, 43487) are presumably real time. They give
  g_rel ≈ 0.93 rather than 1.0, a 7% shortfall. Possible causes include
  detector boxes slightly larger or smaller than the ball, a ball that is not
  exactly 0.2196 m, perspective (the ball is not at the depth of the plane I
  measure in), and lens distortion. I have not separated these causes. The
  tester estimated the scale a third way, from the person box height, and got
  a person-height ratio of 0.79 on 43490 versus 0.91 on 43487. Both clips have
  the same ball and gravity agreement (0.93), so the ball scale is not the
  obvious culprit; the two players' heights and poses are unknown, so the
  person box cannot settle it. The metric scale is therefore verified only to
  the ball/gravity agreement. On the newer standing clips the agreement is
  0.98 (43513) and 0.94 (43511).
* k below 1.15 is not flagged. The k values of 2.57, 1.27 and 1.55 are
  estimates from the footage. The stock site does not state the clips' frame
  rates or slow-motion factors.
* The "heights agree" check compares the ball-size height with a height from
  the rise time and the global k, and passes when they differ by less than
  twice their combined measurement error. On the real-time clips the gravity
  height is systematically about 7% higher (the g_rel ≈ 0.93 above), which is
  more than the per-arc errors of 2-3%, so most 43487 arcs (27 of 35) fail it. This is
  the honest outcome: the two scales disagree by 7%, and
  `apex_height_total_sigma_m` includes half of that disagreement for every
  arc. Earlier versions passed anything within 25% and quoted only the scale
  error (for example the 43487 flight launched at 16.61 s: 1.29 ± 0.02 m,
  with a physics height of 1.56 m; now 1.29 ± 0.14 m and flagged). Because k is estimated from the same
  clip, agreement on slow-motion clips does not validate the scale either.
* Unterminated arcs are common on 42540 (11 of 13) and 43490 (8 of 19): the
  ball leaves the frame or a contact falls in a gap without detections. They
  have no flight time.

### Invariance: the same clip in different encodings

`scripts/eval_invariance.py` re-encodes a clip with ffmpeg and runs the
pipeline on each copy with default settings. The copies are:

* re-timed to 12 fps by dropping frames, and to 30 and 60 fps by duplicating
  frames (motion speed unchanged);
* variable frame rate (2 of every 7 frames dropped, timestamps kept);
* 720p and 480p;
* rotated 90° by metadata only (pixels transposed, then a rotate tag);
* HEVC 10-bit and VP9/WebM;
* a 3 s start offset in the timestamps.

The script then matches contacts (bounces included) between the original and
each copy within 0.1 s.

| Variant | 43487: contacts (ref 42) | matched | dt mean / max ms | label agree | height diff median / max m | 42541: contacts (ref 11) | matched | dt mean / max ms | label agree | height diff median / max m |
|---|---|---|---|---|---|---|---|---|---|---|
| 12 fps (drop) | 38 | 37 | 13.5 / 83.5 | 0.86 | 0.005 / 0.268 | 11 | 11 | 10.4 / 32.5 | 1.00 | 0.003 / 0.028 |
| 30 fps (dup) | 45 | 42 | 5.9 / 69.4 | 0.90 | 0.016 / 0.227 | 11 | 11 | 2.2 / 6.3 | 0.91 | 0.003 / 0.012 |
| 60 fps (dup) | 43 | 42 | 4.8 / 66.4 | 0.83 | 0.005 / 0.251 | 11 | 11 | 2.5 / 8.8 | 0.82 | 0.001 / 0.012 |
| VFR | 41 | 41 | 1.6 / 16.6 | 0.93 | 0.004 / 0.020 | 11 | 11 | 1.8 / 5.3 | 0.91 | 0.002 / 0.010 |
| 720p | 43 | 42 | 2.3 / 69.9 | 0.88 | 0.002 / 0.257 | 11 | 11 | 1.2 / 3.2 | 0.82 | 0.001 / 0.014 |
| 480p | 43 | 42 | 2.4 / 70.0 | 0.86 | 0.003 / 0.256 | 11 | 11 | 0.7 / 1.7 | 0.91 | 0.000 / 0.016 |
| rotate 90° (metadata) | 43 | 42 | 2.0 / 69.7 | 0.95 | 0.001 / 0.255 | 11 | 11 | 0.7 / 2.8 | 0.91 | 0.001 / 0.010 |
| HEVC 10-bit | 42 | 42 | 0.4 / 2.2 | 0.95 | 0.001 / 0.020 | 11 | 11 | 1.8 / 13.0 | 0.82 | 0.001 / 0.017 |
| VP9 WebM | 42 | 42 | 0.4 / 3.7 | 0.93 | 0.001 / 0.014 | 11 | 11 | 2.4 / 13.8 | 0.91 | 0.001 / 0.008 |
| start +3 s | 42 | 42 | 0.0 / 0.0 | 1.00 | 0.000 / 0.000 | 11 | 11 | 0.0 / 0.0 | 1.00 | 0.000 / 0.000 |

Label agreement is an exact string match. With the side check, a label can
switch between `right_foot` and `foot` (side uncertain) when keypoints move by
a few pixels between encodings, and that counts as a disagreement here.
With the current code 43487's agreement is 0.83-0.95 on the re-encoded
copies (it was 0.94-1.00 before the side check); I have not measured how much
of the drop comes from side flips. The table was re-run with the final code
(`outputs/invariance/invariance.json`).

Duplicated frames are detected (148 of about 147 expected at 30 fps, 885 of
about 884 at 60 fps for 43487; 88 and 527 for 42541) and do not become fake samples. The 12 fps copy
is flagged as having an inadequate frame rate for these flights.

Most variants match closely. The large maxima for 43487 (about 70 ms, 0.25 m)
come from one fragile contact at the end of an acrobatic sequence (f555).
There the ball is close to the camera and partly out of frame, and its
position and label change with the encoding. On 43487, the extra contacts in
some variants are short arcs that appear or disappear when samples change. On
42541 one or two labels disagree per variant (agreement 0.82-0.91), and all
are side changes on the same foot touches. The touch at 11.02 s is
`left_foot` in the original and `right_foot` in 7 of the 9 re-encoded copies;
the one at 14.05 s becomes `foot` (side uncertain) in three copies and
`left_foot` in the 60 fps copy. So a committed side can flip with the
encoding alone, which is another reason not to trust the side on new
footage. Contact times and heights are stable.

**50 fps and above are validated only on synthetic data and on re-timed
copies of 24 fps footage.** I could not test native high-frame-rate footage:
the stock sites I tried refused automated download, so there was none to test.

## Changes after review

An independent tester checked the outputs against their own frame-by-frame
counts. What changed, with measurements:

* **Cache.** The detection cache was keyed on the file name only, so a
  different video with the same name reused stale detections. It is now keyed
  on the content fingerprint, the model hashes and the inference settings;
  the log states whether the cache was reused and why not. Analysis and
  rendering always re-run.
* **Left/right**: 27 correct, 9 wrong and 2 without a side out of 38 before;
  now 31 correct, 0 wrong and 7 without a side, on the same (training) set.
  On the five newer clips 2 committed sides are still wrong (43513 f146, f311). See
  [Left and right](#left-and-right).
* **Traps and sole stops**: a flight that runs into a stall is a `trap`
  (counted), timed at the end of the flight rather than at the closest
  approach of two curves that never meet. 43490's sole stop at f149.5 was
  reported at f155.6 as unknown; it is now matched.
* **Short fast arcs**: an arc whose free-fit gravity was out of range was
  called a stall even when the ball moved at 8 diameters/s. Such arcs now
  stay flights when the gravity-constrained fit explains them as well as the
  clip's other flights (within 2.5 times the median rms). The false `launch`
  at 43487 f300.8 is now a thigh `touch`; the tester sees no contact there,
  so it is still counted as an extra above.
* **Hand/arm** is a body part (`handball`, not counted). **Event kinds** are
  defined above; only touches, launches and traps count.
* **Heights**: total uncertainty, 2-sigma agreement, flags; see
  [What it measures](#what-it-measures).
* **Unterminated flights** are marked and excluded from flight statistics.
* **Orientation check** for pictures rotated without metadata.
* **Overlay** (second round): see [Overlay](#overlay) for the current
  behaviour and [Overlay defects](#overlay-defects-still-visible) for the
  frames that are still wrong.
* **Tracker and balls cut by the frame edge**: the tracker measured a
  candidate's size as the shorter box side, so a ball half below the bottom
  edge looked too small and was rejected (42524 f120, f134, f245 had no ball
  ring). It now uses the same border-aware circle as the physics. This
  changed the detections, so all caches were recomputed (cache version 4).
  Contacts against the tester's lists did not get worse on any clip; 42540
  lost its f328.5 extra and gained one unsure match.
* **Orientation**: upside-down pictures are detected as well as sideways ones.
* **`side_guess` removed** from the output (unreliable, see above).
* **Causal landing prediction**, measured on 43487 (39 terminated flights):
  median landing-time error 26 ms in the first 0.1 s after a touch, 19 ms at
  0.1-0.3 s, 8 ms at 0.3-0.4 s and 3 ms later; median horizontal error 0.07,
  0.09-0.12, 0.05 and 0.02 ball diameters. On the slow-motion 42541 (video
  seconds): 160 ms (2 samples), 53-61 ms, 24 ms and 12 ms.
* **Constants**: camera feature-tracking values moved to `CameraConfig`; the
  1080-pixel layout reference, the duplicate-frame comparison size and the
  no-sample time step are documented where they are defined.
* Models are found from any working directory; a missing model names the
  download command; `matplotlib` is an optional extra.

### Overlay defects still visible

Panel overlap is measured on every frame against the convex hull of the
person's confident keypoints (score above 0.35) and against the ball circle.
Frames in which the HUD or the event label overlaps the body hull or the
ball, by my measurement:

| Clip (frames) | HUD over body | HUD over ball | Label over body | Label over ball | Label cut by the edge |
|---|---|---|---|---|---|
| 43490 (310) | 0 | 0 | 0 | 0 | 0 |
| 43487 (589) | 2 (f587-588) | 0 | 0 | 0 | 0 |
| 42524 (268) | 0 | 0 | 2 | 0 | 0 |
| 42540 (432) | 117 | 1 | 31 | 16 | 0 |
| 42541 (351) | 75 | 0 | 29 | 4 | 0 |

The tester's independent measurement of label over body on the landscape
clips gives 0, 1 and 1 frames on 43490, 43487 and 42524; the two
measurements differ in detail, and neither is zero everywhere. In the two
portrait close-ups the body hull covers most of the frame: in 73 frames of
42540 and 68 of 42541 every HUD corner overlaps it, so those overlaps cannot
be avoided at this HUD size. The rest come from the 0.75 s minimum stay in a
corner, which I kept because switching corners every few frames was worse to
watch. Labels in close-ups sit within 20% of the frame's short side of the
contact, which with a ball a third of the frame wide means some overlap with
the ball or body; on 42540 f179 and f338 a label touches the ball ring.

Other defects the tester found in the final review, not fixed:

* **Skeleton**: 43487 f136-137 (the kicking leg in the other leg's colour
  until the touch) and f286; 42540 f36 (the left knee put on the raised right
  knee), f179, f250 (a side-on torso drawn as a fan of lines from one
  shoulder), f338 and f420.
* **Ball ring**: 43490 f45, where the only detection is a low-score (0.10)
  box narrower than the blurred ball; the ring is about 110 px on a ball
  about 175 px wide and off-centre.
* **Stray lines**: a stray line at 43487 f555; a stray yellow trail at 42540
  f60 and f380.
* **Flight arc**: on 42524 around f89 and f150 part of the predicted path is
  drawn solid, as if it had been seen; at 42541 f71 the solid arc's end is
  still not exactly at the ball.
* **HUD over the body** in the portrait clips (table above).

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
    E1 --> E2["Domain check on 460 hand-checked frames<br/>MODEL_CARD.md, SHA-256 pins"]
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
    X3["10 development clips<br/>hand-counted contacts"]
    X4["Blind test, 15 unseen clips<br/>UCF101, Kinetics-600, archive.org"]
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
ball is a projectile, so I fit parabolas to the ball track. A touch is where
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
ball diameter. Some values are heuristics I chose, such as limb thickness in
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
  low-resolution blind clips, but its boxes are 2-3% larger than hand
  readings, so metric heights from it come out about that much short (a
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
  sides were still wrong (see [Left and right](#left-and-right)). A side is
  withheld when the other leg is almost as close (margin below 0.2 radii).
* **Overlay drawing**: implausible limbs are hidden, but wrong joints with a
  plausible geometry are still drawn, and the HUD covers part of the player
  in the portrait close-ups; the frames are listed under
  [Overlay defects](#overlay-defects-still-visible).
* **A false `suspect_orientation`** (fixed): on 42544 the sideways-curvature
  check fired (ratio 0.82, threshold 0.5) although the picture is upright,
  because most of its "flights" were carries with almost no curvature. The
  check now uses short raw-track windows with clear curvature (at least 0.2
  diameters), outside marked ranges, and needs at least 5 of them.
* **Slow motion that cannot be decided**: on 42537 the tester judged the
  footage slow motion by eye. Its arcs give two clusters of g_rel (0.48-0.68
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
  Halpe-26. Their training datasets have their own terms, which I have not
  reviewed.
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
