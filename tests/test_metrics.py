import numpy as np
import pytest

from dronedet.metrics import average_precision, evaluate, iou_matrix


def test_iou_known_values():
    a = np.array([[0, 0, 10, 10]])
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]])
    np.testing.assert_allclose(iou_matrix(a, b)[0], [1.0, 50 / 150, 0.0])


def gt_and_perfect_dets(n=20):
    rng = np.random.default_rng(0)
    gts, dets = [], []
    for _ in range(n):
        x, y = rng.uniform(0, 500, 2)
        box = np.array([[x, y, x + 20, y + 15]])
        gts.append((box, np.array([1])))
        dets.append((box.copy(), np.array([0.9]), np.array([1])))
    return gts, dets


def test_perfect_detections_score_one():
    gts, dets = gt_and_perfect_dets()
    assert average_precision(dets, gts, 1, 0.5) == pytest.approx(1.0)
    assert evaluate(dets, gts, [1])["map50_95"] == pytest.approx(1.0)


def test_missing_half_the_objects_caps_ap_at_half():
    gts, dets = gt_and_perfect_dets()
    for k in range(0, 20, 2):
        dets[k] = (np.zeros((0, 4)), np.zeros(0), np.zeros(0, int))
    # Precision stays 1 up to recall 0.5, then nothing: 51 of 101 recall points.
    assert average_precision(dets, gts, 1, 0.5) == pytest.approx(51 / 101)


def test_confident_false_positives_lower_ap():
    gts, dets = gt_and_perfect_dets()
    dets[0] = (np.vstack([dets[0][0], [[900, 900, 920, 915]]]), np.array([0.9, 0.99]), np.array([1, 1]))
    assert average_precision(dets, gts, 1, 0.5) < 1.0


def test_duplicate_detections_count_once():
    gts, dets = gt_and_perfect_dets(1)
    dets[0] = (np.vstack([dets[0][0]] * 2), np.array([0.9, 0.8]), np.array([1, 1]))
    # The second copy is a false positive after full recall, so AP stays 1.
    assert average_precision(dets, gts, 1, 0.5) == pytest.approx(1.0)


def test_shifted_box_passes_iou_50_but_not_90():
    gts, dets = gt_and_perfect_dets(5)
    dets = [(b + [3, 0, 3, 0], s, l) for b, s, l in dets]       # IoU = 17*15 / (23*15) = 0.74
    assert average_precision(dets, gts, 1, 0.5) == pytest.approx(1.0)
    assert average_precision(dets, gts, 1, 0.9) == 0.0


def test_wrong_class_is_not_a_match():
    gts, dets = gt_and_perfect_dets(5)
    dets = [(b, s, l + 1) for b, s, l in dets]
    assert average_precision(dets, gts, 1, 0.5) == 0.0
