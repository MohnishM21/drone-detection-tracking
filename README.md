# Drone Detection and Tracking on Real Visible and Infrared Video

[![tests](https://github.com/MohnishM21/drone-detection-tracking/actions/workflows/tests.yml/badge.svg)](https://github.com/MohnishM21/drone-detection-tracking/actions/workflows/tests.yml)

Detecting and tracking drones, and telling them apart from birds, airplanes and
helicopters, in 650 real video clips from a visible-light camera and a thermal
camera. Two Faster R-CNN detectors are fine-tuned, a multi-object tracker
is written from scratch, and both are scored on every frame of held-out
recording sessions.

The project is also written up as a six-page paper:
[paper/paper.pdf](paper/paper.pdf).

The main lesson is about evaluation. Split the same dataset at random and the
same model scores 0.94 mAP50. Hold out whole recording sessions, as a deployed
system would face, and it scores 0.57.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/tracking.gif">
  <img alt="Four test clips (visible and infrared drones, a bird and a helicopter) with tracked boxes, track ids and class labels." src="results/figures/tracking.gif">
</picture>

*ResNet-50 detector plus tracker on test clips from sessions it never saw in
training, played in real time (every third frame). Boxes are confirmed tracks,
labelled with each track's class vote.*

## Findings

Intervals are 95% bootstrap intervals over the 45 test recording sessions
([`scripts/bootstrap.py`](scripts/bootstrap.py)).

1. **A random frame split overstates accuracy by 37 points.** The clips are cut
   from longer recordings, so a random split puts near-copies of each test frame
   in training. The same MobileNetV3 detector, trained the same way, scores 0.940
   mAP50 on random frames and 0.571 on held-out sessions, far outside the
   session result's interval (0.45 to 0.77). A random clip split scores 0.733:
   higher, but inside that interval, so its gap is suggestive rather than proven.
2. **The larger backbone is probably worth it, at half the speed.** ResNet-50
   reaches 0.679 mAP50 against MobileNetV3's 0.571 and is ahead in 94% of session
   resamples. The gain is clear on visible frames (+0.11, interval +0.03 to
   +0.22) and on distant objects (+0.21, +0.07 to +0.24), but not on infrared.
   ResNet-50 runs at 17 frames per second against 36 (20 in half precision) on
   an RTX 4060 Laptop GPU.
3. **The test set is too small for fine-grained claims.** Its infrared part
   holds a single helicopter session and two airplane sessions, so a
   class-averaged infrared score depends heavily on which sessions are drawn.
   Per-sensor and per-distance numbers below come with wide intervals.
4. **Tracking barely changes per-frame accuracy.** On every frame of the test
   clips, ResNet-50's F1 goes from 0.747 with raw detections to 0.752 with
   tracks, a difference of +0.005 (interval −0.016 to +0.029).
5. **Tracking does cut false drone alarms, by a factor of four.** With
   ResNet-50, raising a "drone in this clip" alarm whenever any frame has a
   drone detection fires on 15 of the 48 test clips without a drone. Requiring a
   confirmed track that votes "drone" fires on 4 (a drop of 23 points, interval
   9 to 43), and still catches all 40 drone clips.
6. **The tracker's small-target matching rule turned out to be unnecessary.**
   It was designed for tiny targets that jump more than their own width between
   frames. Standard IoU matching scores the same per-frame F1 (0.752 for both),
   because at 30 fps a target here moves a median of 2% of its size per frame,
   and fewer than 0.15% of consecutive frames overlap too little for IoU
   matching. With ResNet-50 it raised 4 false alarms against IoU matching's 8.
7. **The labels are good, but not in a format Python can read.** Every frame
   of every clip is labelled (203,328 frames, no missing rows, no boxes off the
   image). The labels are MATLAB `groundTruth` objects, which SciPy cannot decode,
   so this repository includes a small parser for MATLAB's serialized object
   format.

## The dataset

The Halmstad multi-sensor drone detection dataset (Svanström, Alonso-Fernandez
and Englund, 2021, public domain): 10-second clips at 30 fps, recorded in Sweden.

| | Clips | Resolution | Median object | Smallest object |
|---|---:|---|---:|---:|
| Visible | 285 | 640 × 512 | 30 px | 11 px |
| Infrared | 365 | 320 × 256 | 14 px | 5 px |

271 clips show drones, 133 airplanes, 130 birds and 116 helicopters. 8,981
frames contain more than one object (flocks of birds, or a drone with a bird).

## Splitting honestly

Consecutive clip numbers usually come from one recording: the same field, sky
and tree line, often the same drone flying the same pattern. A clip-level
random split therefore tests the model on recordings it has trained on.

Here a *session* is a run of consecutive clips with the same sensor, class,
distance bin and drone type in the dataset's description sheet. Whole sessions
go to train, validation or test (474, 88 and 88 clips). To measure the leak,
the same model was also trained on a random frame split and a random clip split,
with the same epochs and settings.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/leakage_dark.png">
  <img alt="Test mAP50 of the same MobileNetV3 detector under three splits: 0.940 for random frames, 0.733 for random clips, 0.571 for whole sessions." src="results/figures/leakage_light.png">
</picture>

## Detection

Both detectors were trained on the 474 training clips and scored on every 5th
frame of the 88 test clips (5,566 frames).

| | MobileNetV3 | ResNet-50 |
|---|---:|---:|
| mAP50, all test frames | 0.571 | **0.679** |
| mAP50:95 | 0.210 | **0.270** |
| mAP50, visible / infrared | 0.699 / 0.487 | **0.795 / 0.619** |
| mAP50, close / medium / distant | **0.785** / 0.509 / 0.510 | 0.736 / **0.592 / 0.704** |
| Frames per second, fp32 / fp16 | **36 / 34** | 17 / 20 |
| Training time (best epoch) | 30 min (3 of 6) | 2.4 h (3 of 5) |

Speed is one 640 × 512 frame at a time on an RTX 4060 Laptop GPU, without
video decoding. Distance bins are the dataset's own labels.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/map_by_sensor_distance_dark.png">
  <img alt="Test mAP50 of MobileNetV3 and ResNet-50 for all frames (0.57, 0.68), by sensor (visible 0.70, 0.80; infrared 0.49, 0.62) and by distance (close 0.78, 0.74; medium 0.51, 0.59; distant 0.51, 0.70)." src="results/figures/map_by_sensor_distance_light.png">
</picture>

### How certain are these numbers?

Clips from one recording session are not independent, so the intervals below
resample whole test sessions (2,000 resamples, 95% percentile intervals), and
the difference column compares both models on the same resampled sessions.
They are computed from detections on the original video frames rather than
the extracted JPEG frames, which alone moves the scores by up to 0.02.

| mAP50 (95% interval) | Sessions | MobileNetV3 | ResNet-50 | Difference |
|---|---:|---:|---:|---:|
| All | 45 | 0.567 (0.45–0.77) | 0.691 (0.61–0.79) | +0.12 (−0.03 to +0.21) |
| Visible | 24 | 0.709 (0.53–0.81) | 0.815 (0.71–0.88) | **+0.11 (+0.03 to +0.22)** |
| Infrared | 21 | 0.478 (0.41–0.79) | 0.622 (0.49–0.78) | +0.15 (−0.23 to +0.21) |
| Close | 14 | 0.786 (0.61–0.85) | 0.718 (0.51–0.84) | −0.07 (−0.21 to +0.05) |
| Medium | 18 | 0.507 (0.39–0.76) | 0.594 (0.46–0.80) | +0.09 (−0.07 to +0.20) |
| Distant | 13 | 0.514 (0.42–0.82) | 0.727 (0.61–0.90) | **+0.21 (+0.07 to +0.24)** |

The intervals are wide. ResNet-50 is clearly better on visible frames and
distant objects, and ahead in 94% of resamples overall. The infrared intervals
are the widest because the infrared test set holds one helicopter session and
two airplane sessions: a resample that leaves out the helicopter session
averages over three classes instead of four.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/ap_per_class_dark.png">
  <img alt="Per-class AP50 on the test sessions, MobileNetV3 then ResNet-50: airplane 0.36, 0.53; bird 0.57, 0.57; drone 0.78, 0.87; helicopter 0.57, 0.75." src="results/figures/ap_per_class_light.png">
</picture>

The larger backbone helps every class except birds, which stay at 0.57.

## Tracking

The tracker runs on every frame of every test clip at 30 fps, using detections
from the full video rather than the extracted frames. The detection score
threshold and the tracker settings (minimum score, gating distance, frames to
confirm and to coast) were tuned for per-frame F1 on the validation clips,
then frozen.

Two questions are scored separately:

- **Per frame:** is each box in the right place (IoU of 0.5 or more) with the
  right class? This gives precision, recall and F1 over all frames.
- **Per clip:** is there a drone in this clip? With raw detections, the alarm
  fires if any frame has a drone detection above the threshold. With tracking,
  it fires only if a confirmed track's class vote is "drone".

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="results/figures/tracking_effect_dark.png">
  <img alt="ResNet-50 on the test clips. Per-frame F1: visible 0.81 raw and 0.83 tracked, infrared 0.69 and 0.69. Per clip: all 40 drone clips flagged in both cases; non-drone clips flagged fall from 31% to 8% with tracking." src="results/figures/tracking_effect_light.png">
</picture>

| ResNet-50, 88 test clips | Detections only | With tracking | Difference (95% interval) |
|---|---:|---:|---:|
| Precision / recall / F1, all frames | 0.758 / 0.736 / 0.747 | 0.766 / 0.738 / 0.752 | F1 +0.005 (−0.016 to +0.029) |
| Clip class correct | 86% | 86% | 0 (−3 to +4 points) |
| Drone clips flagged (of 40) | 40 | 40 | 0 |
| Non-drone clips flagged (of 48) | 15 (10 bird, 5 airplane) | 4 (2 bird, 2 airplane) | **−23 points (−43 to −9)** |

Per-frame scores can barely move with the settings validation chose: a track
is drawn only on frames where it matched a detection (drawing coasted
predictions did not score better on validation), and a new track needs two matched frames. Coasting
still keeps a track's identity and class vote alive through short dropouts.
The clear gain is at the clip level: a bird or airplane that is called a drone in a few
scattered frames no longer raises an alarm, because its track's vote over the
whole clip stays with the right class.

MobileNetV3 shows no such gain: it raises the same 4 false alarms (3 airplane
clips, 1 bird clip) with and without tracking, and its clip class is right
77% of the time without tracking and 78% with it.

All 40 drone clips are flagged by both detectors, with or without tracking.
With 40 clips, that is consistent with a true detection rate anywhere from 91%
to 100% (Clopper–Pearson 95% interval, treating clips as independent).

### Does the small-target matching rule matter?

The tracker matches detections to tracks by centre distance divided by box
size, because a target smaller than its own frame-to-frame motion would never
overlap its predicted box, and IoU matching would lose it. To test whether
that matters, [`scripts/tracker_ablation.py`](scripts/tracker_ablation.py)
reruns the whole protocol with standard SORT matching (cost 1 − IoU), tuned on
the same validation clips over the same grid (IoU threshold 0.1 or 0.3 in
place of the distance gate).

| Test clips | Distance / size | IoU (SORT) | Difference (95% interval) |
|---|---:|---:|---:|
| MobileNetV3, per-frame F1 | 0.690 | 0.693 | −0.003 (−0.017 to +0.015) |
| MobileNetV3, non-drone clips flagged | 4 of 48 | 4 of 48 | 0 |
| ResNet-50, per-frame F1 | 0.752 | 0.752 | 0.000 (−0.006 to +0.005) |
| ResNet-50, non-drone clips flagged | 4 of 48 | 8 of 48 | −8 points (−19 to −2) |

It makes no difference to per-frame accuracy, and the ground truth says why:
in the test clips a target moves a median of 2% of its size between frames
(99th percentile: about 20%), and only 0.04% of infrared and 0.14% of visible
consecutive frame pairs overlap by less than IoU 0.3. At 30 fps the fast, tiny
target the rule was designed for almost never occurs in this dataset. The only
difference is four more false alarms with IoU matching, all on infrared clips
with ResNet-50; the interval excludes zero, but it rests on those four clips.

## How it works

**Labels.** `scipy.io.loadmat` hands MATLAB class objects back as raw bytes in
`__function_workspace__`. Those bytes are an ordinary MAT5 element stream, so
[`matfile.py`](src/dronedet/matfile.py) parses them from the format
specification: each element is a type, a size and a payload, and each matrix
element carries its MATLAB class, shape, name and data. It reads each array's
real class and shape instead of guessing from byte counts. The idea of decoding the
workspace in Python comes from the `mcos-decoder` package; this is an
independent implementation.

**Detectors.** torchvision's Faster R-CNN with MobileNetV3-Large FPN and
ResNet-50 FPN v2 backbones, both starting from COCO weights. Two changes for small
targets: infrared frames are upscaled 2× to 640 × 512, so a 14 px drone becomes
28 px, and the smallest anchor is 16 px instead of 32 px, with the anchor count
per location unchanged so the pretrained proposal head still fits. Training
uses every 10th frame of the training clips (neighbouring frames are nearly
identical), SGD with warm-up and a cosine schedule, mixed precision and
horizontal flips, and keeps the checkpoint with the best validation mAP.

**Metrics.** COCO-style average precision written from scratch
([`metrics.py`](src/dronedet/metrics.py)) and tested against hand-computed
cases: greedy matching by score, monotone precision, 101 recall points.

**Tracker.** SORT-style: a constant-velocity Kalman filter per track on box
centre, size and their rates, and Hungarian assignment. A 10 px drone that
moved more than its own width between frames would never overlap its
prediction, which breaks the usual IoU matching, so the matching cost is the
centre distance divided by the box size. (On this dataset that case turned out
to be rare enough not to matter; see the ablation above.) A track is confirmed
after a few matched frames, coasts on its prediction through short dropouts, and its class is the score-weighted vote of every
detection assigned to it, so one misclassified frame cannot flip it.

**Evaluation protocol.** The detection score threshold and the tracker
settings are tuned on the validation clips only, then applied once to every
frame of every test clip.

## Run it

```bash
git clone https://github.com/MohnishM21/drone-detection-tracking.git
cd drone-detection-tracking
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128   # or the CPU build
pip install -e ".[dev]"
pytest                           # unit tests; the dataset tests skip without data/
python scripts/download_data.py  # the Halmstad dataset, about 300 MB
python scripts/audit_labels.py
python scripts/extract_frames.py
python scripts/train.py --model mobilenet --split sessions             # about 30 min on an RTX 4060 Laptop
python scripts/train.py --model resnet50 --split sessions --epochs 5   # about 2.5 h
python scripts/train.py --model mobilenet --split frames               # the leakage study
python scripts/train.py --model mobilenet --split videos
python scripts/evaluate.py
python scripts/tracker_ablation.py   # CPU only, about 10 min
python scripts/bootstrap.py          # CPU only, about 1 min
python scripts/make_figures.py
```

Trained weights are not in the repository (the ResNet-50 checkpoint is 166 MB);
the commands above reproduce them.

## Layout

```
src/dronedet/
  matfile.py      MAT5 parser for MATLAB's serialized objects
  labels.py       per-frame boxes from the groundTruth label files
  splits.py       frame, clip and session splits
  data.py         frames and boxes as tensors, augmentation
  models.py       the two detectors, with small-object anchors
  metrics.py      COCO-style average precision
  tracker.py      Kalman filter + Hungarian assignment
  video_eval.py   full-frame-rate evaluation of detections and tracks
  plotting.py     figures and the tracking GIF
scripts/          download, audit, frame extraction, training, evaluation,
                  tracker ablation, bootstrap intervals, figures
paper/            the write-up (LaTeX source, figures, PDF; build with tectonic or pdflatex)
tests/            unit tests
results/          metrics, ablation, bootstrap intervals, splits, training logs, figures
```

## Limitations

- **One dataset, a few dozen sessions.** All clips come from the Halmstad
  dataset, recorded at a few sites in Sweden. The test set is 45 sessions, and
  the intervals above show how much that limits the per-sensor, per-distance
  and per-class comparisons.
- **The intervals cover only which sessions were tested.** Each model was
  trained once, so training randomness is not included. The random-split scores
  in the leakage study have no intervals of their own; that would need
  retraining on several random splits.
- **Sessions are approximate.** They are inferred from clip numbering and the
  dataset's metadata, not from recording timestamps. If two adjacent sessions
  share a scene, the session split still leaks a little and the scores here are
  optimistic.
- **Short training, no tuning sweep.** Both models peak on validation at epoch
  3 and decline after it, and their hyperparameters were not searched. Longer
  schedules or stronger augmentation may change the comparison.
- **ResNet-50 is not real time here.** At 17 to 20 frames per second it falls
  short of the cameras' 30 fps at batch size 1. Batching, TensorRT or a
  one-stage detector were not tried.
- **No sensor fusion.** Visible and infrared clips are treated as separate
  videos.

## Data and references

- **Dataset:** F. Svanström, F. Alonso-Fernandez and C. Englund, "A dataset for
  multi-sensor drone detection," *Data in Brief* 39, 107521, 2021. CC0.
  [github.com/DroneDetectionThesis/Drone-detection-dataset](https://github.com/DroneDetectionThesis/Drone-detection-dataset)
- S. Ren, K. He, R. Girshick and J. Sun, "Faster R-CNN: Towards Real-Time
  Object Detection with Region Proposal Networks," NeurIPS 2015.
- A. Howard et al., "Searching for MobileNetV3," ICCV 2019.
- T.-Y. Lin et al., "Feature Pyramid Networks for Object Detection," CVPR 2017.
- A. Bewley, Z. Ge, L. Ott, F. Ramos and B. Upcroft, "Simple Online and
  Realtime Tracking," ICIP 2016.
- T.-Y. Lin et al., "Microsoft COCO: Common Objects in Context," ECCV 2014.

## License

MIT. The dataset is public domain (CC0) and is not included; `scripts/download_data.py` fetches it.
