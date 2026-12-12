import numpy as np

from dronedet.tracker import Tracker, TrackerConfig


def moving_box(t, size=10.0, speed=(6.0, 2.0), start=(50.0, 80.0)):
    cx, cy = start[0] + speed[0] * t, start[1] + speed[1] * t
    return np.array([cx - size / 2, cy - size / 2, cx + size / 2, cy + size / 2])


def run(frames):
    tracker = Tracker(n_classes=4)
    return [tracker.step(*f) for f in frames]


def det(boxes, scores, labels):
    return np.array(boxes, float).reshape(-1, 4), np.array(scores, float), np.array(labels, int)


def test_small_fast_target_keeps_one_identity():
    # A 10 px target moving 6.3 px per frame: consecutive boxes barely overlap.
    out = run([det([moving_box(t)], [0.9], [2]) for t in range(60)])
    ids = {tid for frame in out for tid, *_ in frame}
    assert ids == {1}
    assert len(out[-1]) == 1


def test_coasts_through_missed_detections():
    frames = [det([moving_box(t)], [0.9], [2]) if not 20 <= t < 22 else det([], [], []) for t in range(40)]
    out = run(frames)
    assert len(out[21]) == 1                      # reported while coasting through a 2-frame gap
    np.testing.assert_allclose(out[21][0][1], moving_box(21), atol=3.0)
    assert {tid for frame in out for tid, *_ in frame} == {1}


def test_occasional_wrong_class_is_outvoted():
    frames = [det([moving_box(t)], [0.9], [1 if t % 7 == 3 else 2]) for t in range(50)]
    out = run(frames)
    assert out[-1][0][2] == 2                     # DRONE, despite periodic BIRD detections


def test_one_off_false_positive_is_never_reported():
    frames = [det([moving_box(t)], [0.9], [2]) for t in range(30)]
    boxes, scores, labels = frames[10]
    frames[10] = (np.vstack([boxes, [[400, 300, 410, 310]]]), np.append(scores, 0.95), np.append(labels, 0))
    out = run(frames)
    assert all(len(f) <= 1 for f in out)


def test_two_crossing_targets_keep_their_identities():
    a = [moving_box(t, speed=(4.0, 0.0), start=(50.0, 100.0)) for t in range(40)]
    b = [moving_box(t, speed=(-4.0, 0.0), start=(210.0, 130.0)) for t in range(40)]
    out = run([det([a[t], b[t]], [0.9, 0.9], [2, 1]) for t in range(40)])
    final = {tid: label for tid, _, label, _ in out[-1]}
    assert final == {1: 2, 2: 1}


def test_low_score_detections_are_ignored():
    cfg = TrackerConfig(min_score=0.5)
    tracker = Tracker(n_classes=4, cfg=cfg)
    out = [tracker.step(*det([moving_box(t)], [0.3], [2])) for t in range(10)]
    assert all(len(f) == 0 for f in out)


def test_iou_association_fragments_a_fast_small_target():
    # The ablation's premise: a new track starts with zero velocity, so its prediction does not
    # overlap a 10 px box that has moved 12 px. IoU matching (standard SORT) never links the
    # detections into a confirmed track; the size-normalised distance keeps one identity.
    frames = [det([moving_box(t, speed=(12.0, 0.0))], [0.9], [2]) for t in range(30)]
    ids = {}
    for association in ("distance", "iou"):
        tracker = Tracker(n_classes=4, cfg=TrackerConfig(association=association, min_iou=0.3))
        out = [tracker.step(*f) for f in frames]
        ids[association] = {tid for frame in out for tid, *_ in frame}
    assert ids["distance"] == {1}
    assert ids["iou"] != {1}
