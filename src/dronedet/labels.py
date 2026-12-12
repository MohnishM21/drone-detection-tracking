"""Per-frame bounding boxes from the dataset's MATLAB groundTruth label files.

Each label file holds, inside its MCOS workspace, a struct array with one
element per video frame and the fields Time, AIRPLANE, BIRD, DRONE and
HELICOPTER. A class field is empty when that class is absent and a k-by-4
double [x y w h] otherwise (k up to 7, e.g. a flock of birds), in MATLAB's
1-based pixel coordinates.
"""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import scipy.io

from .matfile import MX_STRUCT, parse_workspace, walk

CLASSES = ("AIRPLANE", "BIRD", "DRONE", "HELICOPTER")


@dataclass
class VideoLabels:
    boxes: list          # per frame: (k, 4) float array, x0, y0, x1, y1 in 0-based pixels
    classes: list        # per frame: (k,) int array, index into CLASSES

    def __len__(self):
        return len(self.boxes)


def _label_struct(tops):
    for top in tops:
        for _, arr in walk(top):
            if arr.cls == MX_STRUCT and arr.data and set(CLASSES) <= set(arr.data):
                return arr
    raise ValueError("no per-frame label struct found")


def load_labels(mat_path):
    raw = scipy.io.loadmat(str(mat_path))
    tops = parse_workspace(raw["__function_workspace__"].tobytes())
    table = _label_struct(tops)
    fields = list(table.data)
    n_frames = table.dims[0] * table.dims[1]
    boxes, classes = [], []
    for f in range(n_frames):
        values = table.cells[f * len(fields):(f + 1) * len(fields)]
        frame_boxes, frame_classes = [], []
        for name, v in zip(fields, values):
            if name not in CLASSES or not v.size:
                continue
            if v.cls == MX_STRUCT:
                # One frame in the dataset stores its box as a struct with a Position field.
                k = v.data.index("Position")
                xywh = np.concatenate([np.asarray(v.cells[i].data, float).reshape(-1, 4)
                                       for i in range(k, len(v.cells), len(v.data))])
            else:
                xywh = np.asarray(v.data, float).reshape(-1, 4)
            x0 = xywh[:, 0] - 1.0                     # MATLAB pixel (1, 1) is our (0, 0)
            y0 = xywh[:, 1] - 1.0
            frame_boxes.append(np.column_stack([x0, y0, x0 + xywh[:, 2], y0 + xywh[:, 3]]))
            frame_classes.append(np.full(len(xywh), CLASSES.index(name)))
        boxes.append(np.concatenate(frame_boxes) if frame_boxes else np.zeros((0, 4)))
        classes.append(np.concatenate(frame_classes) if frame_classes else np.zeros(0, int))
    return VideoLabels(boxes, classes)


def video_index(root):
    """All (video path, label path, sensor, class name) in the dataset folder."""
    root = Path(root)
    out = []
    for sensor, folder in (("visible", "Video_V"), ("infrared", "Video_IR")):
        for mp4 in sorted((root / folder).glob("*.mp4")):
            label = mp4.with_name(mp4.stem + "_LABELS.mat")
            cls = mp4.stem.split("_")[1]
            out.append({"video": mp4, "labels": label, "sensor": sensor, "class": cls, "name": mp4.stem})
    return out
