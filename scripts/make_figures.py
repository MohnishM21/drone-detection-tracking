"""README figures from the saved results, in light and dark versions, plus the paper's PDF figures.

    python scripts/make_figures.py

Needs results/evaluation.json and the cached test-video detections from scripts/evaluate.py,
the per-split test scores from scripts/train.py, and the videos (for the GIF).
"""

import json
import pickle
from pathlib import Path

import numpy as np

from dronedet import plotting
from dronedet.labels import CLASSES
from dronedet.splits import videos_with_metadata
from dronedet.tracker import TrackerConfig
from dronedet.video_eval import prf, run_tracker

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "results" / "figures"
GIF_MODEL = "resnet50"
# one example clip per row of the montage: (sensor, class)
GIF_CLIPS = (("visible", "DRONE"), ("infrared", "DRONE"), ("visible", "BIRD"), ("infrared", "HELICOPTER"))


def main():
    ev = json.loads((ROOT / "results" / "evaluation.json").read_text())
    leak = {split: json.loads((ROOT / "results" / "training" / f"mobilenet_{split}_test.json").read_text())["map50"]
            for split in ("frames", "videos", "sessions")}
    model = GIF_MODEL if GIF_MODEL in ev else next(iter(ev))
    split = json.loads((ROOT / "results" / "splits" / "sessions.json").read_text())
    videos = {v["name"]: v for v in videos_with_metadata(ROOT / "data" / "halmstad") if split[v["name"]] == "test"}
    n_drone = sum(v["class"] == "DRONE" for v in videos.values())
    for theme in ("light", "dark"):
        plotting.leakage(leak, FIG, theme)
        plotting.by_distance(ev, FIG, theme)
        plotting.per_class(ev, FIG, theme)
        plotting.tracking_effect(ev, model, FIG, theme, n_drone=n_drone)
    paper = ROOT / "paper" / "figures"   # same figures, larger text, as PDF for paper/paper.tex
    plotting.leakage(leak, paper, "paper")
    plotting.by_distance(ev, paper, "paper")
    plotting.per_class(ev, paper, "paper")
    plotting.tracking_effect(ev, model, paper, "paper", n_drone=n_drone)

    # Tracking montage: for each (sensor, class), the test clip with the best tracked F1 whose
    # clip-level class is right. These are examples; the metrics cover every test clip.
    with open(ROOT / "results" / "raw" / f"video_detections_{model}_test.pkl", "rb") as fh:
        dets = pickle.load(fh)
    per_video = json.loads((ROOT / "results" / "raw" / f"per_video_{model}.json").read_text())
    cfg = TrackerConfig(**ev[model]["video"]["tuned_on_validation"]["tracker"])
    clips = []
    for sensor, cls in GIF_CLIPS:
        cands = [n for n, v in videos.items() if v["sensor"] == sensor and v["class"] == cls
                 and per_video[n]["clip_class_tracked"] == CLASSES.index(cls)]
        if not cands:
            continue
        name = max(cands, key=lambda n: prf(np.asarray(per_video[n]["tracked"]))[2])
        per_frame, _ = run_tracker(dets[name], cfg)
        clips.append((f"{sensor} {cls.lower()} ({name})", videos[name]["video"], per_frame))
        print("gif clip", name)
    plotting.tracking_gif(clips, FIG / "tracking.gif", seconds=5.0, fps=10, tile=(368, 294))
    print("figures written to", FIG)


if __name__ == "__main__":
    main()
