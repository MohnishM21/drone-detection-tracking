"""Evaluate trained detectors on the held-out test sessions.

    python scripts/evaluate.py

For each model trained on the session split:
1. frame-level average precision on test frames, by sensor, distance and class;
2. every frame of every test video at 30 fps: raw detections vs tracking
   (precision, recall, F1) and per-clip decisions (class, and "is there a drone?").
   The detection score threshold and the tracker settings are each tuned on the
   validation videos first, then applied once to the test videos;
3. inference speed on this GPU.
Writes results/evaluation.json, and per-model results, per-clip results and cached detections in
results/raw/ (delete results/raw/evaluation_<model>.json to re-evaluate a model).
"""

import itertools
import json
import pickle
import time
from dataclasses import asdict
from pathlib import Path

import numpy as np
import torch

from dronedet.data import load_records, to_tensor
from dronedet.inference import ground_truth, predict_records
from dronedet.labels import CLASSES
from dronedet.metrics import evaluate
from dronedet.models import load
from dronedet.splits import videos_with_metadata
from dronedet.tracker import TrackerConfig
from dronedet.video_eval import DRONE, detect_video, evaluate_video, prf

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = ROOT / "results" / "raw"
MODELS = ["mobilenet", "resnet50"]
CLASS_IDS = list(range(len(CLASSES)))
SCORE_GRID = (0.3, 0.4, 0.5, 0.6, 0.7)


def frame_level(model, test):
    preds = predict_records(model, test, DATA)
    gts = ground_truth(test)
    out = {"all": evaluate(preds, gts, CLASS_IDS)}
    for key in ("sensor", "distance"):
        for value in sorted({r[key] for r in test}):
            idx = [k for k, r in enumerate(test) if r[key] == value]
            out[f"{key}={value}"] = evaluate([preds[k] for k in idx], [gts[k] for k in idx], CLASS_IDS)
    return out


def cached_detections(model, name, part, videos):
    cache = RAW / f"video_detections_{name}_{part}.pkl"
    if cache.exists():
        with open(cache, "rb") as fh:
            return pickle.load(fh)
    dets = {v["name"]: detect_video(model, v["video"]) for v in videos}
    cache.parent.mkdir(parents=True, exist_ok=True)
    with open(cache, "wb") as fh:
        pickle.dump(dets, fh)
    return dets


def tune(dets, videos):
    """Pick the raw-detection score threshold and the tracker settings that maximise F1 on validation videos."""
    def f1(results, mode):
        return prf(sum(r[mode] for r in results))[2]

    best_thr = max(SCORE_GRID, key=lambda t: f1([evaluate_video(dets[v["name"]], v["labels"], score_thr=t,
                                                                cfg=TrackerConfig(min_score=1.1)) for v in videos], "raw"))
    best_cfg, best_f1 = None, -1.0
    for min_score, min_hits, report_age, max_distance in itertools.product(SCORE_GRID, (2, 3, 5), (0, 2, 5), (1.5, 2.5)):
        cfg = TrackerConfig(min_score=min_score, min_hits=min_hits, report_age=report_age, max_distance=max_distance)
        score = f1([evaluate_video(dets[v["name"]], v["labels"], score_thr=best_thr, cfg=cfg) for v in videos], "tracked")
        if score > best_f1:
            best_cfg, best_f1 = cfg, score
    return best_thr, best_cfg


def video_level(model, name, test_videos, val_videos):
    val_dets = cached_detections(model, name, "val", val_videos)
    score_thr, cfg = tune(val_dets, val_videos)
    dets = cached_detections(model, name, "test", test_videos)
    per_video = {v["name"]: evaluate_video(dets[v["name"]], v["labels"], score_thr=score_thr, cfg=cfg)
                 for v in test_videos}
    out = {}
    for sensor in ("visible", "infrared", "all"):
        vs = [v for v in test_videos if sensor == "all" or v["sensor"] == sensor]
        res = [per_video[v["name"]] for v in vs]
        truth = [CLASSES.index(v["class"]) for v in vs]
        drone = np.array([t == DRONE for t in truth])
        row = {"clips": len(vs)}
        for mode in ("raw", "tracked"):
            p, r, f1 = prf(sum(x[mode] for x in res))
            alarm = np.array([x[f"drone_alarm_{mode}"] for x in res])
            row[mode] = {"precision": p, "recall": r, "f1": f1,
                         "clip_accuracy": float(np.mean([x[f"clip_class_{mode}"] == t for x, t in zip(res, truth)])),
                         "drone_detection_rate": float(alarm[drone].mean()),
                         "false_alarm_rate": float(alarm[~drone].mean())}
        out[sensor] = row
    out["tuned_on_validation"] = {"raw_score_threshold": score_thr, "tracker": asdict(cfg)}
    return out, per_video


@torch.no_grad()
def speed(model, sizes=((512, 640, 3),), runs=100):
    out = {}
    for half in (False, True):
        img = to_tensor(np.random.randint(0, 255, sizes[0], np.uint8)).cuda()
        for _ in range(10):
            with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                model([img])
        torch.cuda.synchronize()
        tic = time.perf_counter()
        for _ in range(runs):
            with torch.autocast("cuda", dtype=torch.float16, enabled=half):
                model([img])
        torch.cuda.synchronize()
        out["fp16" if half else "fp32"] = runs / (time.perf_counter() - tic)
    return out


def main():
    split = json.load(open(ROOT / "results" / "splits" / "sessions.json"))
    test = [r for r in load_records(DATA) if split[r["video"]] == "test"]
    all_videos = videos_with_metadata(DATA / "halmstad")
    test_videos = [v for v in all_videos if split[v["name"]] == "test"]
    val_videos = [v for v in all_videos if split[v["name"]] == "val"]
    results = {}
    for name in MODELS:
        path = ROOT / "models" / f"{name}_sessions.pt"
        if not path.exists():
            continue
        done = RAW / f"evaluation_{name}.json"  # per-model results, so an interrupted run resumes
        if done.exists():
            results[name] = json.loads(done.read_text())
            print(f"{name}: reusing {done.name}", flush=True)
            continue
        model, ckpt = load(path)
        tic = time.time()
        results[name] = {"epoch": ckpt["epoch"], "frames": frame_level(model, test)}
        results[name]["video"], per_video = video_level(model, name, test_videos, val_videos)
        results[name]["fps"] = speed(model)
        print(f"{name}: evaluated in {time.time() - tic:.0f} s; test mAP50 {results[name]['frames']['all']['map50']:.3f}; "
              f"fps {results[name]['fps']}", flush=True)
        with open(RAW / f"per_video_{name}.json", "w") as fh:
            json.dump(per_video, fh, default=lambda o: o.tolist() if hasattr(o, "tolist") else o)
        with open(done, "w") as fh:
            json.dump(results[name], fh, indent=1, default=float)
        del model
        torch.cuda.empty_cache()
    with open(ROOT / "results" / "evaluation.json", "w") as fh:
        json.dump(results, fh, indent=1, default=float)
    print(json.dumps({m: {"map50": r["frames"]["all"]["map50"], "video_all": r["video"]["all"]} for m, r in results.items()},
                     indent=1, default=float))


if __name__ == "__main__":
    main()
