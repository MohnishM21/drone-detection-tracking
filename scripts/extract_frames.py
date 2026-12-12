"""Extract every N-th frame of every video as JPEG, with its boxes, into data/frames/.

    python scripts/extract_frames.py            # every 5th frame (about 40,000 images)

Writes data/frames/<video>/<frame>.jpg and data/frames/annotations.json.
Tracking is evaluated on full-rate video, decoded directly from the mp4 files.
"""

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2

from dronedet.labels import load_labels
from dronedet.splits import videos_with_metadata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def extract(job):
    v, every = job
    out_dir = DATA / "frames" / v["name"]
    out_dir.mkdir(parents=True, exist_ok=True)
    labels = load_labels(v["labels"])
    cap = cv2.VideoCapture(str(v["video"]))
    records, f = [], 0
    while True:
        ok, img = cap.read()
        if not ok:
            break
        if f % every == 0 and f < len(labels):
            path = out_dir / f"{f:04d}.jpg"
            if not path.exists():
                cv2.imwrite(str(path), img, [cv2.IMWRITE_JPEG_QUALITY, 92])
            records.append({"file": str(path.relative_to(DATA)).replace("\\", "/"), "video": v["name"], "frame": f,
                            "sensor": v["sensor"], "distance": v["distance"], "width": img.shape[1],
                            "height": img.shape[0], "boxes": labels.boxes[f].round(2).tolist(),
                            "classes": labels.classes[f].tolist()})
        f += 1
    return records


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--every", type=int, default=5)
    args = ap.parse_args()
    videos = videos_with_metadata(DATA / "halmstad")
    with ProcessPoolExecutor(max_workers=8) as pool:
        records = [r for rs in pool.map(extract, [(v, args.every) for v in videos], chunksize=4) for r in rs]
    with open(DATA / "frames" / "annotations.json", "w") as fh:
        json.dump(records, fh)
    print(f"{len(records)} frames from {len(videos)} videos")


if __name__ == "__main__":
    main()
