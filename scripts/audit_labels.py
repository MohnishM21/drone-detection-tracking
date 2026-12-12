"""Check every label file against its video before training on anything.

    python scripts/audit_labels.py

Reports, per sensor: frame counts vs label rows, boxes outside the image,
labels whose class disagrees with the file name, frames with several objects,
and the distribution of object sizes. Writes results/label_audit.csv.
"""

import csv
from pathlib import Path

import cv2
import numpy as np

from dronedet.labels import CLASSES, load_labels, video_index

ROOT = Path(__file__).resolve().parents[1]


def main():
    rows = []
    for v in video_index(ROOT / "data" / "halmstad"):
        cap = cv2.VideoCapture(str(v["video"]))
        n_video = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        lab = load_labels(v["labels"])
        boxes = [b for b in lab.boxes if len(b)]
        allb = np.concatenate(boxes) if boxes else np.zeros((0, 4))
        cls = np.concatenate([c for c in lab.classes if len(c)]) if boxes else np.zeros(0, int)
        bw, bh = allb[:, 2] - allb[:, 0], allb[:, 3] - allb[:, 1]
        rows.append({
            "name": v["name"], "sensor": v["sensor"], "class": v["class"], "width": w, "height": h, "fps": round(fps, 2),
            "video_frames": n_video, "label_rows": len(lab), "labelled_frames": len(boxes),
            "multi_object_frames": sum(len(b) > 1 for b in lab.boxes),
            "wrong_class_boxes": int((cls != CLASSES.index(v["class"])).sum()),
            "out_of_bounds_boxes": int(((allb[:, 0] < -1) | (allb[:, 1] < -1) | (allb[:, 2] > w + 1) |
                                        (allb[:, 3] > h + 1)).sum()),
            "median_box_px": float(np.median(np.sqrt(bw * bh))) if len(allb) else float("nan"),
            "min_box_px": float(np.min(np.sqrt(bw * bh))) if len(allb) else float("nan"),
        })
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    with open(out / "label_audit.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    for sensor in ("visible", "infrared"):
        r = [x for x in rows if x["sensor"] == sensor]
        sizes = sorted({(x["width"], x["height"]) for x in r})
        diff = [x["label_rows"] - x["video_frames"] for x in r]
        print(f"\n{sensor}: {len(r)} videos, frame sizes {sizes}, fps {sorted({x['fps'] for x in r})}")
        print(f"  label rows - video frames: min {min(diff)}, max {max(diff)}, mismatched videos {sum(d != 0 for d in diff)}")
        print(f"  frames labelled: {sum(x['labelled_frames'] for x in r)} of {sum(x['label_rows'] for x in r)}")
        print(f"  multi-object frames: {sum(x['multi_object_frames'] for x in r)}; wrong-class boxes: "
              f"{sum(x['wrong_class_boxes'] for x in r)}; out-of-bounds boxes: {sum(x['out_of_bounds_boxes'] for x in r)}")
        for c in CLASSES:
            rc = [x for x in r if x["class"] == c]
            med = np.nanmedian([x["median_box_px"] for x in rc])
            print(f"  {c:10s}: {len(rc):3d} videos, median object size {med:5.1f} px, smallest {np.nanmin([x['min_box_px'] for x in rc]):4.1f} px")


if __name__ == "__main__":
    main()
