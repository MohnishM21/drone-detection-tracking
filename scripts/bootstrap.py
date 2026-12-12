"""95% confidence intervals by resampling whole test sessions (a cluster bootstrap).

    python scripts/bootstrap.py [--resamples 2000]

Clips of one recording session are not independent, so the unit of resampling is the session:
each resample draws the 45 test sessions (or the sessions of one sensor or distance bin) with
replacement and recomputes every metric. Differences between models or methods are paired: both
sides are computed on the same resampled sessions. Intervals are the 2.5th and 97.5th percentiles.

Frame-level AP50 is recomputed from the cached full-video detections at every 5th frame, the same
frames as the extracted test images. (The main table scores the extracted JPEG frames, so the
point estimates here can differ from it in the third decimal.)

Needs the cached detections and per-clip results from scripts/evaluate.py and
scripts/tracker_ablation.py. Runs on the CPU. Writes results/bootstrap.json.
"""

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.stats import beta

from dronedet.labels import CLASSES, load_labels
from dronedet.metrics import RECALL_POINTS, evaluate, iou_matrix
from dronedet.splits import sessions, videos_with_metadata
from dronedet.video_eval import prf

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "results" / "raw"
MODELS = ["mobilenet", "resnet50"]
DRONE = CLASSES.index("DRONE")
SUBSETS = {"all": lambda v: True, "visible": lambda v: v["sensor"] == "visible",
           "infrared": lambda v: v["sensor"] == "infrared", "close": lambda v: v["distance"] == "close",
           "medium": lambda v: v["distance"] == "medium", "distant": lambda v: v["distance"] == "distant"}


def match_image(dets, gt, cls, iou_thr=0.5):
    """Scores and true-positive flags of one image's detections of one class (as in metrics.average_precision)."""
    (db, ds, dl), (gb, gl) = dets, gt
    db, ds, gb = db[dl == cls], ds[dl == cls], gb[gl == cls]
    order = np.argsort(-ds)
    db, ds = db[order], ds[order]
    matched, tp = np.zeros(len(gb), bool), np.zeros(len(db), bool)
    ious = iou_matrix(db, gb) if len(gb) and len(db) else np.zeros((len(db), len(gb)))
    for k in range(len(db)):
        if len(gb):
            cand = np.where(~matched, ious[k], -1.0)
            j = int(np.argmax(cand))
            if cand[j] >= iou_thr:
                matched[j] = tp[k] = True
    return ds, tp, len(gb)


def ap_from(scores, tp, n_gt):
    if n_gt == 0:
        return np.nan
    if len(scores) == 0:
        return 0.0
    order = np.argsort(-scores, kind="stable")
    tp = tp[order]
    ctp, cfp = np.cumsum(tp), np.cumsum(~tp)
    recall, precision = ctp / n_gt, ctp / np.maximum(ctp + cfp, 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    idx = np.searchsorted(recall, RECALL_POINTS, side="left")
    return float(np.where(idx < len(precision), precision[np.minimum(idx, len(precision) - 1)], 0.0).mean())


def map50(session_stats, picks):
    """mAP50 over classes with ground truth, pooling the detections of the picked sessions."""
    aps = []
    for c in range(len(CLASSES)):
        s = np.concatenate([session_stats[k][c][0] for k in picks])
        t = np.concatenate([session_stats[k][c][1] for k in picks])
        n = sum(session_stats[k][c][2] for k in picks)
        aps.append(ap_from(s, t, n))
    return float(np.nanmean(aps))


def ci(samples):
    lo, hi = np.percentile(samples, [2.5, 97.5])
    return [float(lo), float(hi)]


def clopper_pearson(k, n, alpha=0.05):
    lo = beta.ppf(alpha / 2, k, n - k + 1) if k > 0 else 0.0
    hi = beta.ppf(1 - alpha / 2, k + 1, n - k) if k < n else 1.0
    return [float(lo), float(hi)]


def clip_metrics(per_video, names, truth, mode):
    """Per-frame F1 and clip-level rates over the given clips (names may repeat)."""
    res = [per_video[n] for n in names]
    t = np.array([truth[n] for n in names])
    alarm = np.array([r[f"drone_alarm_{mode}"] for r in res])
    return {"f1": prf(sum(np.asarray(r[mode]) for r in res))[2],
            "other_flagged": float(alarm[t != DRONE].mean()),
            "drone_flagged": float(alarm[t == DRONE].mean()),
            "clip_accuracy": float(np.mean([r[f"clip_class_{mode}"] == tt for r, tt in zip(res, t)])),
            "tracks_per_clip": float(np.mean([r["n_tracks"] for r in res]))}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--resamples", type=int, default=2000)
    args = ap.parse_args()
    rng = np.random.default_rng(0)
    split = json.loads((ROOT / "results" / "splits" / "sessions.json").read_text())
    meta = {v["name"]: v for v in videos_with_metadata(ROOT / "data" / "halmstad")}
    test_sessions = [s for s in sessions(list(meta.values())) if split[s[0]] == "test"]
    first = [meta[s[0]] for s in test_sessions]                    # sensor and distance are constant in a session
    truth = {n: CLASSES.index(meta[n]["class"]) for s in test_sessions for n in s}
    print(f"{len(test_sessions)} test sessions, {len(truth)} clips, {args.resamples} resamples", flush=True)

    # ---- frame-level AP50 at every 5th frame, per session
    gts = {n: load_labels(meta[n]["labels"]) for n in truth}
    stats, checks = {}, {}
    for m in MODELS:
        with open(RAW / f"video_detections_{m}_test.pkl", "rb") as fh:
            dets = pickle.load(fh)
        stats[m], all_dets, all_gts = [], [], []
        for s in test_sessions:
            per_class = [[[], [], 0] for _ in CLASSES]
            for n in s:
                g = gts[n]
                for f in range(0, min(len(g.boxes), len(dets[n])), 5):
                    gt = (np.asarray(g.boxes[f], float).reshape(-1, 4), np.asarray(g.classes[f], int))
                    all_dets.append(dets[n][f])
                    all_gts.append(gt)
                    for c in range(len(CLASSES)):
                        sc, tp, ng = match_image(dets[n][f], gt, c)
                        per_class[c][0].append(sc)
                        per_class[c][1].append(tp)
                        per_class[c][2] += ng
            stats[m].append([(np.concatenate(sc) if sc else np.zeros(0), np.concatenate(tp) if tp else np.zeros(0, bool), ng)
                             for sc, tp, ng in per_class])
        checks[m] = (evaluate(all_dets, all_gts, list(range(len(CLASSES))))["map50"], len(all_dets))
        print(f"{m}: {len(all_dets)} frames; mAP50 {map50(stats[m], range(len(test_sessions))):.4f} "
              f"(metrics.evaluate on the same frames: {checks[m][0]:.4f})", flush=True)

    detection = {m: {} for m in MODELS + ["resnet50_minus_mobilenet"]}
    for subset, keep in SUBSETS.items():
        idx = [k for k, v in enumerate(first) if keep(v)]
        point = {m: map50(stats[m], idx) for m in MODELS}
        boot = {m: [] for m in MODELS}
        for _ in range(args.resamples):
            picks = rng.choice(idx, size=len(idx), replace=True)
            for m in MODELS:
                boot[m].append(map50(stats[m], picks))
        for m in MODELS:
            detection[m][subset] = {"map50": point[m], "ci": ci(boot[m]), "sessions": len(idx)}
        diff = np.array(boot["resnet50"]) - np.array(boot["mobilenet"])
        detection["resnet50_minus_mobilenet"][subset] = {"map50": point["resnet50"] - point["mobilenet"], "ci": ci(diff),
                                                         "share_positive": float((diff > 0).mean())}
        print(f"  {subset:8s} " + "  ".join(f"{m} {point[m]:.3f} [{ci(boot[m])[0]:.3f}, {ci(boot[m])[1]:.3f}]" for m in MODELS)
              + f"  diff {point['resnet50'] - point['mobilenet']:+.3f} [{ci(diff)[0]:+.3f}, {ci(diff)[1]:+.3f}]", flush=True)

    # ---- clip-level metrics: detections only vs tracking, and distance vs IoU association
    def per_video(path):
        return json.loads(path.read_text())

    comparisons = {}
    for m in MODELS:
        main_pv = per_video(RAW / f"per_video_{m}.json")
        comparisons[f"{m}: tracking vs detections only"] = (main_pv, "tracked", main_pv, "raw")
        abl = {meth: RAW / f"per_video_{m}_{meth}.json" for meth in ("distance", "iou")}
        if all(p.exists() for p in abl.values()):
            comparisons[f"{m}: distance vs IoU association"] = (per_video(abl["distance"]), "tracked",
                                                               per_video(abl["iou"]), "tracked")
    video = {}
    for label, (pv_a, mode_a, pv_b, mode_b) in comparisons.items():
        video[label] = {}
        for subset in ("all", "visible", "infrared"):
            sess = [s for s, v in zip(test_sessions, first) if SUBSETS[subset](v)]
            names = [n for s in sess for n in s]
            a, b = clip_metrics(pv_a, names, truth, mode_a), clip_metrics(pv_b, names, truth, mode_b)
            boot = {k: [] for k in a}
            for _ in range(args.resamples):
                picks = rng.integers(0, len(sess), len(sess))
                ns = [n for k in picks for n in sess[k]]
                if not any(truth[n] != DRONE for n in ns) or not any(truth[n] == DRONE for n in ns):
                    continue
                ra, rb = clip_metrics(pv_a, ns, truth, mode_a), clip_metrics(pv_b, ns, truth, mode_b)
                for k in a:
                    boot[k].append(ra[k] - rb[k])
            video[label][subset] = {k: {"first": a[k], "second": b[k], "difference": a[k] - b[k], "ci": ci(boot[k])}
                                    for k in a}
        r = video[label]["all"]
        print(f"{label}: F1 {r['f1']['first']:.3f} vs {r['f1']['second']:.3f}, diff {r['f1']['difference']:+.3f} "
              f"{np.round(r['f1']['ci'], 3).tolist()}; other clips flagged {r['other_flagged']['first']:.3f} vs "
              f"{r['other_flagged']['second']:.3f}, diff {np.round(r['other_flagged']['ci'], 3).tolist()}", flush=True)

    n_drone = sum(t == DRONE for t in truth.values())
    out = {"unit": "test recording session", "sessions": len(test_sessions), "resamples": args.resamples,
           "detection_map50": detection, "video": video,
           "frame_level_check": {m: {"frames": checks[m][1], "map50_metrics_evaluate": checks[m][0]} for m in MODELS},
           "all_drone_clips_flagged_exact_95ci": {"flagged": n_drone, "of": n_drone,
                                                  "clopper_pearson": clopper_pearson(n_drone, n_drone)}}
    (ROOT / "results" / "bootstrap.json").write_text(json.dumps(out, indent=1))
    print("wrote results/bootstrap.json")


if __name__ == "__main__":
    main()
