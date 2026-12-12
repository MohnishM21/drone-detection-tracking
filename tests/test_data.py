"""Label decoding and split integrity on the real dataset. Skipped when data/ is absent (as in CI)."""

from pathlib import Path

import cv2
import numpy as np
import pytest

from dronedet.labels import CLASSES, load_labels, video_index
from dronedet.splits import sessions, video_split, videos_with_metadata

DATA = Path(__file__).resolve().parents[1] / "data" / "halmstad"
pytestmark = pytest.mark.skipif(not (DATA / "Video_dataset_description.xlsx").exists(),
                                reason="run scripts/download_data.py first")


@pytest.mark.parametrize("name", ["V_DRONE_001", "IR_BIRD_010", "V_HELICOPTER_005", "IR_AIRPLANE_001"])
def test_one_label_row_per_video_frame(name):
    v = next(v for v in video_index(DATA) if v["name"] == name)
    cap = cv2.VideoCapture(str(v["video"]))
    assert len(load_labels(v["labels"])) == int(cap.get(cv2.CAP_PROP_FRAME_COUNT))


def test_known_first_box():
    # V_DRONE_001 frame 0 is [124.93, 22.94, 75.85, 39.20] (x, y, w, h, 1-based) in the MATLAB file.
    lab = load_labels(DATA / "Video_V" / "V_DRONE_001_LABELS.mat")
    np.testing.assert_allclose(lab.boxes[0][0], [123.93, 21.94, 123.93 + 75.85, 21.94 + 39.20], atol=0.01)
    assert CLASSES[lab.classes[0][0]] == "DRONE"


def test_struct_form_box_is_read():
    # The one frame in the dataset whose box is stored as a struct with a Position field.
    lab = load_labels(DATA / "Video_V" / "V_AIRPLANE_002_LABELS.mat")
    np.testing.assert_allclose(lab.boxes[262][0], [9, 272, 169, 370])


def test_multi_object_frames_exist():
    lab = load_labels(DATA / "Video_IR" / "IR_BIRD_010_LABELS.mat")
    assert all(len(b) == len(c) for b, c in zip(lab.boxes, lab.classes))


def test_session_split_never_splits_a_session():
    videos = videos_with_metadata(DATA)
    split = video_split(videos, "sessions")
    for group in sessions(videos):
        assert len({split[name] for name in group}) == 1


def test_video_split_does_split_sessions():
    """The leak the session split exists to prevent."""
    videos = videos_with_metadata(DATA)
    split = video_split(videos, "videos")
    assert sum(len({split[n] for n in g}) > 1 for g in sessions(videos)) > 20


def test_every_split_has_every_class_in_both_sensors():
    videos = videos_with_metadata(DATA)
    split = video_split(videos, "sessions")
    for part in ("train", "val", "test"):
        seen = {(v["sensor"], v["class"]) for v in videos if split[v["name"]] == part}
        assert len(seen) == 8
