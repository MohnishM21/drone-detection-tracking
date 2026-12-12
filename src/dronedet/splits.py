"""Train/validation/test splits, and why the obvious ones leak.

The dataset's 10-second clips are cut from longer recordings: consecutive clip
numbers of a class usually show the same scene (same field, sky and tree line).
Three ways to split, from leakiest to most honest:

    frames    random frames: a test frame's neighbours, a few milliseconds
              apart, are in training
    videos    random clips: the test clip's own recording session is in training
    sessions  whole recording sessions are assigned to one split

A session is approximated as a run of consecutive clip numbers within one
sensor and class that share the distance bin and drone type in the dataset's
description spreadsheet. Training on each split (scripts/train.py --split ...) measures how much the first
two inflate the score.
"""

from pathlib import Path

import numpy as np
import openpyxl

from .labels import video_index

SPLIT_FRACTIONS = (0.7, 0.15, 0.15)


def load_metadata(root):
    """Distance bin and drone type for every video, keyed by video name."""
    wb = openpyxl.load_workbook(Path(root) / "Video_dataset_description.xlsx", read_only=True, data_only=True)
    meta = {}
    for row in list(wb.worksheets[0].iter_rows(values_only=True))[1:]:
        sensor, cls, number, distance, _, drone_type = row[:6]
        if sensor is None:
            continue
        prefix = "IR" if str(sensor).strip().upper() == "IR" else "V"
        name = f"{prefix}_{str(cls).strip().upper()}_{int(number):03d}"
        meta[name] = {"distance": str(distance).strip().lower(), "drone_type": (drone_type or "").strip()}
    return meta


def videos_with_metadata(root):
    meta = load_metadata(root)
    videos = video_index(root)
    for v in videos:
        v.update(meta.get(v["name"], {"distance": "unknown", "drone_type": ""}))
        v["number"] = int(v["name"].rsplit("_", 1)[1])
    return videos


def sessions(videos):
    """Group consecutive clips with the same sensor, class, distance bin and drone type."""
    groups, current, key_prev, num_prev = [], [], None, None
    for v in sorted(videos, key=lambda v: (v["sensor"], v["class"], v["number"])):
        key = (v["sensor"], v["class"], v["distance"], v["drone_type"])
        if current and (key != key_prev or v["number"] != num_prev + 1):
            groups.append(current)
            current = []
        current.append(v["name"])
        key_prev, num_prev = key, v["number"]
    if current:
        groups.append(current)
    return groups


def _assign(units, sizes, rng, fractions=SPLIT_FRACTIONS):
    """Shuffle units and fill train, val, test in order until each holds its share of `sizes`."""
    order = rng.permutation(len(units))
    total = sum(sizes)
    targets = np.cumsum(fractions) * total
    out, filled = {}, 0
    for k in order:
        split = "train" if filled < targets[0] else "val" if filled < targets[1] else "test"
        out[units[k]] = split
        filled += sizes[k]
    return out


def video_split(videos, strategy, seed=0):
    """Map video name -> split for the 'videos' and 'sessions' strategies.

    Stratified by sensor and class, so every split has every class in both sensors.
    """
    rng = np.random.default_rng(seed)
    out = {}
    for sensor in ("visible", "infrared"):
        for cls in ("AIRPLANE", "BIRD", "DRONE", "HELICOPTER"):
            vs = [v for v in videos if v["sensor"] == sensor and v["class"] == cls]
            if strategy == "videos":
                units = [[v["name"]] for v in vs]
            elif strategy == "sessions":
                units = sessions(vs)
            else:
                raise ValueError(strategy)
            assigned = _assign([tuple(u) for u in units], [len(u) for u in units], rng)
            for unit, split in assigned.items():
                for name in unit:
                    out[name] = split
    return out


def frame_split(frame_keys, seed=0):
    """The leaky baseline: frames assigned at random, ignoring which video they come from."""
    rng = np.random.default_rng(seed)
    return _assign(list(frame_keys), [1] * len(frame_keys), rng)
