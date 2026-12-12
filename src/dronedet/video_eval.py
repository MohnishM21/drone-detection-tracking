"""Full-frame-rate evaluation on test videos: raw detections vs tracking, frame by frame and per clip."""

from functools import lru_cache

import cv2
import numpy as np
import torch

from .data import to_tensor
from .labels import CLASSES, load_labels
from .metrics import iou_matrix
from .tracker import Tracker, TrackerConfig

DRONE = CLASSES.index("DRONE")


@torch.no_grad()
def detect_video(model, video_path, batch_size=16, device="cuda", half=True):
    """Detections for every frame of a video: list of (boxes, scores, 0-based labels)."""
    cap = cv2.VideoCapture(str(video_path))
    frames, out = [], []

    def flush():
        imgs = [to_tensor(f).to(device) for f in frames]
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            preds = model(imgs)
        for p in preds:
            out.append((p["boxes"].float().cpu().numpy(), p["scores"].float().cpu().numpy(), p["labels"].cpu().numpy() - 1))
        frames.clear()

    while True:
        ok, img = cap.read()
        if not ok:
            break
        frames.append(img)
        if len(frames) == batch_size:
            flush()
    if frames:
        flush()
    return out


def run_tracker(dets, cfg=None):
    tracker = Tracker(len(CLASSES), cfg or TrackerConfig())
    per_frame, history = [], {}
    for boxes, scores, labels in dets:
        reported = tracker.step(boxes, scores, labels)
        per_frame.append(reported)
        for tid, _, label, score in reported:
            h = history.setdefault(tid, {"frames": 0, "score": 0.0})
            h["frames"] += 1
            h["score"] += score
            h["label"] = label                      # the track's latest (vote-based) class
    return per_frame, history


def frame_counts(pred_boxes, pred_labels, gt_boxes, gt_labels, iou_thr=0.5):
    """True positives (right class, IoU >= thr, one-to-one), false positives, false negatives for one frame."""
    if not len(pred_boxes) or not len(gt_boxes):
        return 0, len(pred_boxes), len(gt_boxes)
    ious = iou_matrix(pred_boxes, gt_boxes)
    ious[pred_labels[:, None] != gt_labels[None, :]] = 0.0
    tp, used = 0, set()
    for k in np.argsort(-ious.max(1)):
        j = int(np.argmax(ious[k]))
        if ious[k, j] >= iou_thr and j not in used:
            used.add(j)
            tp += 1
    return tp, len(pred_boxes) - tp, len(gt_boxes) - tp


@lru_cache(maxsize=None)
def _labels(label_path):
    return load_labels(label_path)            # parsed once: tuning re-evaluates each video ~90 times


def evaluate_video(dets, label_path, score_thr=0.5, cfg=None):
    """Frame-level counts for raw detections and for tracks, plus clip-level class decisions."""
    gt = _labels(str(label_path))
    per_frame, history = run_tracker(dets, cfg)
    raw, trk = np.zeros(3, int), np.zeros(3, int)
    raw_votes = np.zeros(len(CLASSES))
    for f, (boxes, scores, labels) in enumerate(dets[:len(gt)]):
        keep = scores >= score_thr
        raw += frame_counts(boxes[keep], labels[keep], gt.boxes[f], gt.classes[f])
        np.add.at(raw_votes, labels[keep], scores[keep])
        t_boxes = np.array([b for _, b, _, _ in per_frame[f]]).reshape(-1, 4)
        t_labels = np.array([lab for _, _, lab, _ in per_frame[f]], int)
        trk += frame_counts(t_boxes, t_labels, gt.boxes[f], gt.classes[f])
    track_votes = np.zeros(len(CLASSES))
    for h in history.values():
        track_votes[h["label"]] += h["score"]
    return {
        "raw": raw, "tracked": trk,
        "clip_class_raw": int(np.argmax(raw_votes)) if raw_votes.any() else -1,
        "clip_class_tracked": int(np.argmax(track_votes)) if track_votes.any() else -1,
        # "drone alarm": any drone evidence at all in the clip
        "drone_alarm_raw": bool(raw_votes[DRONE] > 0),
        "drone_alarm_tracked": bool(any(h["label"] == DRONE for h in history.values())),
        "n_tracks": len(history),
    }


def prf(counts):
    tp, fp, fn = counts
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, 2 * p * r / max(p + r, 1e-12)
