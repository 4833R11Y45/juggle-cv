# Evaluation

Every test behind the numbers in the [README](../README.md), round by round,
including the runs that went badly. The short version is in
[How well does it work](../README.md#how-well-does-it-work).

1. [Who did the labelling](#who-did-the-labelling)
2. [Blind final test on unseen clips](#blind-final-test-on-unseen-clips)
3. [Guards added after the first blind test](#guards-added-after-the-first-blind-test)
4. [Development clips](#development-clips)
5. [Results on the development clips](#results-on-the-development-clips)
6. [Changes after review](#changes-after-review)

Clip names such as `g16` and `1hE` are short for the test files: `g16` is
UCF101 group 16 (`g16_c02`), `1hE` is the Kinetics-600 clip whose ID starts
with those letters.

## Who did the labelling

AI agents, not people. "The tester" below is an AI agent that worked
separately from the agents that wrote the code and trained the models, and
wrote its labels before seeing the pipeline's output. "The developer" is the
agent that wrote the pipeline. No person has recounted the contacts yet, so
recall and precision measure agreement with an AI labeller.

## Blind final test on unseen clips

After development stopped, the tester collected 17 unseen clips,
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

## Guards added after the first blind test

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

## Development clips

All ten Mixkit clips (42524, 42537, 42540, 42541, 42544, 43487, 43490, 43501,
43511, 43513) are development data: the rules were built and tuned on them,
partly after the tester's frame-by-frame counts, so their figures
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

### History: first run on the five newer development clips

The tester picked five new Mixkit clips, wrote down every contact they
could see frame by frame, and only then ran the pipeline once with default
settings. The table below is that first run. Since then the failures it
exposed have been worked on using these clips, so all ten clips are now
development data and none of the figures in this section is a held-out
result. The [blind final test](#blind-final-test-on-unseen-clips) used a
separate set of unseen internet videos.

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

## Results on the development clips

**These are the clips the pipeline was developed and tuned on, and this
section uses the `pretrained` profile (COCO YOLOX-M, RTMPose-m) unless it
says otherwise.** Unseen footage is covered by the blind test in
[How well does it work](../README.md#how-well-does-it-work); expect new footage to look
more like that.

The first five development clips are 1080p stock clips from Mixkit (see
[Credits](../README.md#credits-and-licences)). The source files are 23.976 fps, H.264, without audio.
Three are landscape 1920x1080, and two (42541, 42540) are portrait 1080x1920. They are not in this repository.

### Contacts and labels against the agents' counts

Two AI agents stepped through the clips frame by frame and wrote down every
contact before looking at the output: the developer for 42541, and the tester
for 43490, 43487, 42524 and 42540 (the tester marked each contact as sure or
unsure). "Matched" means within 2 frames. Part agreement is by part (foot,
shin, thigh, ...) over matched contacts that the pipeline attributed; side is
checked separately below. The counts were written before the output was
seen, but the pipeline was then changed after comparing with them (see
[Changes after review](#changes-after-review)), so the table measures fit to
these clips, not accuracy on new footage.

| Clip | Contacts counted (sure + unsure) | Sure matched | Unsure matched | Extra | Part agreement | Counted touches reported |
|---|---|---|---|---|---|---|
| 42541 (slow motion; developer) | 11 + 1 | 11/11 | 0/1 (soft thigh cushion f252) | 0 | 10/10, plus 1 `unknown` (contact below the frame) | 11 |
| 43490 (tester) | 20 + 3 | 17/20 | 2/3 | 0 | 17/19 | 19 |
| 43487 (tester) | 36 + 11 | 36/36 | 5/11 | 1 | 36/41 | 41 |
| 42524 (tester) | 15 + 2 | 15/15 | 0/2 | 0 | 9/9, plus 6 `unknown` | 15 |
| 42540 (tester) | 6 + 10 | 4/6 | 4/10 | 1 | 4/4, plus 4 `unknown` | 8 |

The tester's 43490 count is 23 including unsure contacts; the earlier README
figure of 20 was the developer's count and did not include the sole stop at f149.5, the
sole landing at f290 or the unsure f163.5. The sure contacts still missed:

* 43490 f2.5: kick-up from a rolling ball in the first frames, merged into
  the first arc;
* 43490 f85.5: a high kick at the top border; the ball leaves the frame;
* 43490 f290: the sole landing after a bounce at f288.5. The pipeline reports
  one `trap` at f287.2 where the tester sees a bounce and then a sole trap;
* 42540 f21.5: thigh at the left edge, ball barely in frame;
* 42540 f275: a header with the ball mostly out of frame (44% of 42540's
  frames have an accepted ball, against 90-98% on the other clips).

Label disagreements and extras, with the developer's reading of the
frames:

* Shin versus foot: 43490 f211, 43487 f327 (sure) and 43487 f285.5 (unsure)
  are labelled shin where the tester sees the foot. The ball centre lies
  beside the lower shin on these instep contacts; the shin/foot split is a
  modelling choice that has not been fixed.
* 43487 f436: labelled `right_thigh`; the tester (unsure) sees the right
  hand/forearm. The wrist keypoint is on the ball and the thigh is also within
  contact range, so the frames do not settle it.
* 43487 f555.5 `right_shin` and f389.9 `right_foot` where the tester (unsure)
  sees a ground bounce.
* 43487 f300.8 (extra): the ball rises past the hip and drops next to the
  thigh at f300-301. The arc before it (f296-300) fits gravity and the one
  after it starts with a different velocity, so the pipeline reports a thigh
  touch. The tester saw no contact. The frames do not show whether the
  thigh brushed the ball; it is counted as an extra.
* 42540 f337.9 (handball): the tester was unsure about a chest contact
  there. The player is a close-up with the ball at the bottom edge; the developer counts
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
output: the 38 contacts used to develop these rules (the developer checked one of them,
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
evenly spaced frames per clip. The developer labelled whether the ball was visible
(even partly) in each frame:

| Clip | Ball visible (developer's label) | Raw full-frame box on the ball | Accepted by the tracker | Accepted when not visible |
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
instead, and the centre is moved one radius in from the inner edge. The developer compared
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
  exactly 0.2196 m, perspective (the ball is not at the depth of the plane being measured), and lens distortion. These causes have not been separated. The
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
copies (it was 0.94-1.00 before the side check); it has not been measured how much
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
copies of 24 fps footage.** Native high-frame-rate footage was not tested:
the stock sites tried refused automated download, so there was none to test.

## Changes after review

The tester checked the outputs against its own frame-by-frame counts. What changed, with measurements:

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
  [What it measures](../README.md#what-it-measures).
* **Unterminated flights** are marked and excluded from flight statistics.
* **Orientation check** for pictures rotated without metadata.
* **Overlay** (second round): see [Overlay](../README.md#overlay) for the current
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
ball, by the developer's measurement:

| Clip (frames) | HUD over body | HUD over ball | Label over body | Label over ball | Label cut by the edge |
|---|---|---|---|---|---|
| 43490 (310) | 0 | 0 | 0 | 0 | 0 |
| 43487 (589) | 2 (f587-588) | 0 | 0 | 0 | 0 |
| 42524 (268) | 0 | 0 | 2 | 0 | 0 |
| 42540 (432) | 117 | 1 | 31 | 16 | 0 |
| 42541 (351) | 75 | 0 | 29 | 4 | 0 |

The tester's separate measurement of label over body on the landscape
clips gives 0, 1 and 1 frames on 43490, 43487 and 42524; the two
measurements differ in detail, and neither is zero everywhere. In the two
portrait close-ups the body hull covers most of the frame: in 73 frames of
42540 and 68 of 42541 every HUD corner overlaps it, so those overlaps cannot
be avoided at this HUD size. The rest come from the 0.75 s minimum stay in a
corner, which was kept because switching corners every few frames was worse to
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
