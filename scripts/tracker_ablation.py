"""Ablation: size-normalised centre-distance association against standard SORT IoU association.

    python scripts/tracker_ablation.py [--workers 6]

Runs on the CPU from the cached video detections written by scripts/evaluate.py. Each
association method gets the same protocol as the main evaluation: its settings are tuned for
per-frame F1 on the validation clips over the same grid (its own gate parameter in place of the
other's), then applied once to every frame of every test clip.

    distance   max_distance in {1.5, 2.5} box sizes (IoU >= 0.1 also admits a pair)
    iou        min_iou in {0.1, 0.3} (SORT uses 0.3)

Writes results/tracker_ablation.json and per-clip results in results/raw/per_video_<model>_<method>.json.
"""

import argparse
import itertools
import json
import pickle
from dataclasses import asdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np

from dronedet.labels import CLASSES
from dronedet.splits import videos_with_metadata
from dronedet.tracker import TrackerConfig
from dronedet.video_eval import evaluate_video, prf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
MODELS = ["mobilenet", "resnet50"]
SCORE_GRID = (0.3, 0.4, 0.5, 0.6, 0.7)
GATES = {"distance": ("max_distance", (1.5, 2.5)), "iou": ("min_iou", (0.1, 0.3))}
DRONE = CLASSES.index("DRONE")

_DETS, _LABELS = {}, {}


def _init(part, names, labels):
    for m in MODELS:
        with open(RAW / f"video_detections_{m}_{part}.pkl", "rb") as fh:
            dets = pickle.load(fh)
        _DETS[m] = {n: dets[n] for n in names}
    _LABELS.update(labels)


def _config(method, min_score, min_hits, report_age, gate):
    key, _ = GATES[method]
    return TrackerConfig(min_score=min_score, min_hits=min_hits, report_age=report_age, association=method,
                         **{key: gate})


def _val_f1(job):
    model, method, params = job
    cfg = _config(method, *params)
    res = [evaluate_video(d, _LABELS[n], score_thr=1.1, cfg=cfg) for n, d in _DETS[model].items()]
    return job, prf(sum(r["tracked"] for r in res))[2]


def _test_clip(job):
    model, name, score_thr, cfg = job
    r = evaluate_video(_DETS[model][name], _LABELS[name], score_thr=score_thr, cfg=cfg)
    return model, cfg.association, name, {k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in r.items()}


def summarise(per_video, videos):
    out = {}
    for sensor in ("visible", "infrared", "all"):
        vs = [v for v in videos if sensor == "all" or v["sensor"] == sensor]
        res = [per_video[v["name"]] for v in vs]
        truth = np.array([CLASSES.index(v["class"]) for v in vs])
        alarm = np.array([r["drone_alarm_tracked"] for r in res])
        p, r, f1 = prf(sum(np.asarray(x["tracked"]) for x in res))
        out[sensor] = {"clips": len(vs), "precision": p, "recall": r, "f1": f1,
                       "clip_accuracy": float(np.mean([x["clip_class_tracked"] == t for x, t in zip(res, truth)])),
                       "drone_clips_flagged": int(alarm[truth == DRONE].sum()), "drone_clips": int((truth == DRONE).sum()),
                       "other_clips_flagged": int(alarm[truth != DRONE].sum()), "other_clips": int((truth != DRONE).sum()),
                       "tracks_per_clip": float(np.mean([x["n_tracks"] for x in res]))}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    args = ap.parse_args()
    split = json.loads((ROOT / "results" / "splits" / "sessions.json").read_text())
    meta = {v["name"]: v for v in videos_with_metadata(ROOT / "data" / "halmstad")}
    labels = {n: v["labels"] for n, v in meta.items()}
    val = sorted(n for n, s in split.items() if s == "val")
    test_videos = [meta[n] for n in sorted(n for n, s in split.items() if s == "test")]
    evaluation = json.loads((ROOT / "results" / "evaluation.json").read_text())

    # 1. tune each (model, method) on validation, over the same grid as scripts/evaluate.py
    jobs = [(m, method, (s, h, a, g)) for m in MODELS for method, (_, gates) in GATES.items()
            for s, h, a, g in itertools.product(SCORE_GRID, (2, 3, 5), (0, 2, 5), gates)]
    with Pool(args.workers, initializer=_init, initargs=("val", val, labels)) as pool:
        scores = dict(pool.map(_val_f1, jobs, chunksize=4))
    tuned = {}
    for m in MODELS:
        for method in GATES:
            cands = [j for j in jobs if j[0] == m and j[1] == method]       # grid order: first maximum wins
            best = max(cands, key=lambda j: (scores[j], -cands.index(j)))
            tuned[(m, method)] = (_config(method, *best[2]), scores[best])
            print(f"{m:9s} {method:8s} validation F1 {scores[best]:.3f} with {best[2]}", flush=True)

    # 2. apply once to the test clips
    jobs = [(m, v["name"], evaluation[m]["video"]["tuned_on_validation"]["raw_score_threshold"], tuned[(m, method)][0])
            for m in MODELS for method in GATES for v in test_videos]
    with Pool(args.workers, initializer=_init, initargs=("test", [v["name"] for v in test_videos], labels)) as pool:
        rows = pool.map(_test_clip, jobs, chunksize=4)
    out = {}
    for m in MODELS:
        out[m] = {}
        for method in GATES:
            per_video = {name: r for mm, meth, name, r in rows if mm == m and meth == method}
            with open(RAW / f"per_video_{m}_{method}.json", "w") as fh:
                json.dump(per_video, fh)
            cfg, val_f1 = tuned[(m, method)]
            out[m][method] = {"tuned_on_validation": asdict(cfg), "validation_f1": val_f1,
                              "test": summarise(per_video, test_videos)}
            t = out[m][method]["test"]["all"]
            print(f"{m:9s} {method:8s} test F1 {t['f1']:.3f} (visible {out[m][method]['test']['visible']['f1']:.3f}, "
                  f"infrared {out[m][method]['test']['infrared']['f1']:.3f}), other clips flagged "
                  f"{t['other_clips_flagged']}/{t['other_clips']}, drone clips {t['drone_clips_flagged']}/{t['drone_clips']}, "
                  f"tracks/clip {t['tracks_per_clip']:.1f}", flush=True)
    (ROOT / "results" / "tracker_ablation.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
