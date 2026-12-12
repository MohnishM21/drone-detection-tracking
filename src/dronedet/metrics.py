"""Detection metrics, written from scratch: COCO-style average precision.

For each class, detections from all images are sorted by score and matched
greedily to unmatched ground-truth boxes of that class with IoU >= threshold.
Precision is made monotone (the running maximum from the right) and averaged
at 101 recall points, as in the COCO evaluation. mAP50 uses IoU 0.5; mAP50:95
averages IoU 0.50, 0.55, ..., 0.95.
"""

import numpy as np

IOU_THRESHOLDS = np.round(np.arange(0.5, 0.96, 0.05), 2)
RECALL_POINTS = np.linspace(0, 1, 101)


def iou_matrix(a, b):
    """IoU between every box in a (n, 4) and b (m, 4), boxes as x0, y0, x1, y1."""
    a, b = np.asarray(a, float).reshape(-1, 4), np.asarray(b, float).reshape(-1, 4)
    x0 = np.maximum(a[:, None, 0], b[None, :, 0])
    y0 = np.maximum(a[:, None, 1], b[None, :, 1])
    x1 = np.minimum(a[:, None, 2], b[None, :, 2])
    y1 = np.minimum(a[:, None, 3], b[None, :, 3])
    inter = np.clip(x1 - x0, 0, None) * np.clip(y1 - y0, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(area_a[:, None] + area_b[None, :] - inter, 1e-12)


def average_precision(dets, gts, cls, iou_thr):
    """AP for one class at one IoU threshold.

    dets: list over images of (boxes (n, 4), scores (n,), labels (n,))
    gts:  list over images of (boxes (m, 4), labels (m,))
    Returns NaN if the class has no ground truth.
    """
    n_gt = sum(int((g[1] == cls).sum()) for g in gts)
    if n_gt == 0:
        return float("nan")
    scores, tp = [], []
    for (db, ds, dl), (gb, gl) in zip(dets, gts):
        db, ds = db[dl == cls], ds[dl == cls]
        gb = gb[gl == cls]
        order = np.argsort(-ds)
        db, ds = db[order], ds[order]
        matched = np.zeros(len(gb), bool)
        ious = iou_matrix(db, gb) if len(gb) else np.zeros((len(db), 0))
        for k in range(len(db)):
            hit = False
            if len(gb):
                cand = np.where(~matched, ious[k], -1.0)
                j = int(np.argmax(cand))
                if cand[j] >= iou_thr:
                    matched[j] = True
                    hit = True
            scores.append(ds[k])
            tp.append(hit)
    if not scores:
        return 0.0
    order = np.argsort(-np.asarray(scores), kind="stable")
    tp = np.asarray(tp)[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    recall = ctp / n_gt
    precision = ctp / np.maximum(ctp + cfp, 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]       # monotone envelope
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    sampled = np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0)
    return float(sampled.mean())


def evaluate(dets, gts, classes):
    """Per-class AP50 and AP50:95, and their means over classes with ground truth."""
    out = {}
    for c in classes:
        aps = [average_precision(dets, gts, c, t) for t in IOU_THRESHOLDS]
        out[c] = {"ap50": aps[0], "ap50_95": float(np.nanmean(aps)) if not np.isnan(aps[0]) else float("nan")}
    valid = [c for c in classes if not np.isnan(out[c]["ap50"])]
    out["map50"] = float(np.mean([out[c]["ap50"] for c in valid])) if valid else float("nan")
    out["map50_95"] = float(np.mean([out[c]["ap50_95"] for c in valid])) if valid else float("nan")
    return out
