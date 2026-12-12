"""Multi-object tracker, written from scratch: Kalman filter + Hungarian assignment (SORT-style).

Each track is a constant-velocity Kalman filter on the box state
(cx, cy, w, h, vcx, vcy, vw, vh), in pixels and pixels per frame.

Association. Tiny targets break the usual IoU matching: a 10 px drone can move
more than its own width between frames, so its predicted and detected boxes
need not overlap at all. The cost is therefore the centre distance divided
by the box size, and a pair is allowed if that is below `max_distance`
(or the boxes overlap with IoU above `min_iou`). The optimal one-to-one
assignment is found with the Hungarian algorithm (scipy's linear_sum_assignment).
`association="iou"` switches to standard SORT matching (cost 1 - IoU, pairs
below `min_iou` rejected), kept for the ablation in scripts/tracker_ablation.py.

Lifecycle. A track is confirmed after `min_hits` matched frames, survives up to
`max_age` frames without a match (coasting on its prediction), and is reported
only while recently matched. Its class is the score-weighted vote of every
detection assigned to it, so one misclassified frame cannot flip it.
"""

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import linear_sum_assignment

from .metrics import iou_matrix


def to_state(box):
    x0, y0, x1, y1 = box
    return np.array([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0])


def to_box(s):
    cx, cy, w, h = s[:4]
    return np.array([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2])


@dataclass
class TrackerConfig:
    min_score: float = 0.3          # detections below this are ignored
    max_distance: float = 2.0       # centre distance / box size allowed for a match
    min_iou: float = 0.1
    association: str = "distance"   # "distance": size-normalised centre distance; "iou": standard SORT
    min_hits: int = 3
    max_age: int = 15               # frames (0.5 s at 30 fps)
    report_age: int = 2             # report a coasting track for this many frames
    q_pos: float = 1.0              # process noise, px^2 per frame
    q_vel: float = 0.5
    r_meas: float = 4.0             # measurement noise, px^2


class Track:
    _F = np.eye(8) + np.eye(8, k=4)                     # x += v
    _H = np.eye(4, 8)

    def __init__(self, track_id, box, label, score, n_classes, cfg: TrackerConfig):
        self.id = track_id
        self.cfg = cfg
        self.x = np.concatenate([to_state(box), np.zeros(4)])
        size = max(self.x[2], self.x[3], 1.0)
        self.P = np.diag([cfg.r_meas] * 4 + [size ** 2] * 4)
        self.hits, self.age, self.misses = 1, 1, 0
        self.votes = np.zeros(n_classes)
        self.votes[label] += score
        self.score = score

    def predict(self):
        size = max(self.x[2], self.x[3], 1.0)
        Q = np.diag([self.cfg.q_pos] * 4 + [self.cfg.q_vel] * 4) * (size / 20.0)
        self.x = self._F @ self.x
        self.x[2:4] = np.maximum(self.x[2:4], 1.0)
        self.P = self._F @ self.P @ self._F.T + Q
        self.age += 1
        self.misses += 1
        return to_box(self.x)

    def update(self, box, label, score):
        R = np.eye(4) * self.cfg.r_meas
        S = self._H @ self.P @ self._H.T + R
        K = self.P @ self._H.T @ np.linalg.inv(S)
        self.x = self.x + K @ (to_state(box) - self._H @ self.x)
        self.P = (np.eye(8) - K @ self._H) @ self.P
        self.hits += 1
        self.misses = 0
        self.votes[label] += score
        self.score = 0.7 * self.score + 0.3 * score

    @property
    def label(self):
        return int(np.argmax(self.votes))

    @property
    def confirmed(self):
        return self.hits >= self.cfg.min_hits


@dataclass
class Tracker:
    n_classes: int
    cfg: TrackerConfig = field(default_factory=TrackerConfig)

    def __post_init__(self):
        self.tracks, self.next_id = [], 1

    def _cost(self, predicted, boxes):
        if not len(predicted) or not len(boxes):
            return np.zeros((len(predicted), len(boxes)))
        pc = (predicted[:, :2] + predicted[:, 2:]) / 2
        dc = (boxes[:, :2] + boxes[:, 2:]) / 2
        size = np.maximum(np.maximum(predicted[:, 2] - predicted[:, 0], predicted[:, 3] - predicted[:, 1]), 4.0)
        dist = np.linalg.norm(pc[:, None] - dc[None], axis=-1) / size[:, None]
        iou = iou_matrix(predicted, boxes)
        if self.cfg.association == "iou":
            return np.where(iou >= self.cfg.min_iou, 1.0 - iou, 1e6)
        allowed = (dist <= self.cfg.max_distance) | (iou >= self.cfg.min_iou)
        return np.where(allowed, dist, 1e6)

    def step(self, boxes, scores, labels):
        """Advance one frame. Returns reported tracks as (id, box, label, score)."""
        keep = scores >= self.cfg.min_score
        boxes, scores, labels = boxes[keep], scores[keep], labels[keep]
        predicted = np.array([t.predict() for t in self.tracks]).reshape(-1, 4)
        cost = self._cost(predicted, boxes)
        matched_det = set()
        if cost.size:
            rows, cols = linear_sum_assignment(cost)
            for r, c in zip(rows, cols):
                if cost[r, c] < 1e6:
                    self.tracks[r].update(boxes[c], labels[c], scores[c])
                    matched_det.add(c)
        for d in range(len(boxes)):
            if d not in matched_det:
                self.tracks.append(Track(self.next_id, boxes[d], labels[d], scores[d], self.n_classes, self.cfg))
                self.next_id += 1
        self.tracks = [t for t in self.tracks if t.misses <= self.cfg.max_age]
        return [(t.id, to_box(t.x), t.label, t.score) for t in self.tracks
                if t.confirmed and t.misses <= self.cfg.report_age]
