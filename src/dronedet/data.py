"""Frames and boxes as tensors for torchvision detectors."""

import json
from pathlib import Path

import cv2
import numpy as np
import torch

from .labels import CLASSES

NUM_CLASSES = len(CLASSES) + 1          # + background


def load_records(data_dir):
    with open(Path(data_dir) / "frames" / "annotations.json") as fh:
        return json.load(fh)


def to_tensor(img_bgr):
    """BGR uint8 image -> RGB float tensor (3, H, W) in [0, 1]. Infrared frames are already 3-channel gray."""
    return torch.from_numpy(np.ascontiguousarray(img_bgr[:, :, ::-1])).permute(2, 0, 1).float() / 255.0


class FrameDataset(torch.utils.data.Dataset):
    def __init__(self, records, data_dir, train=False):
        self.records = records
        self.data_dir = Path(data_dir)
        self.train = train

    def __len__(self):
        return len(self.records)

    def __getitem__(self, i):
        r = self.records[i]
        img = cv2.imread(str(self.data_dir / r["file"]))
        boxes = np.asarray(r["boxes"], np.float32).reshape(-1, 4)
        labels = np.asarray(r["classes"], np.int64) + 1
        if self.train:
            if np.random.rand() < 0.5:                      # horizontal flip
                img = img[:, ::-1]
                w = img.shape[1]
                boxes = boxes[:, [2, 1, 0, 3]] * [-1, 1, -1, 1] + [w, 0, w, 0]
            if np.random.rand() < 0.5:                      # brightness and contrast
                img = np.clip(img.astype(np.float32) * np.random.uniform(0.8, 1.2)
                              + np.random.uniform(-20, 20), 0, 255).astype(np.uint8)
        target = {"boxes": torch.from_numpy(np.ascontiguousarray(boxes)), "labels": torch.from_numpy(labels)}
        return to_tensor(img), target, i


def collate(batch):
    return tuple(zip(*batch))
