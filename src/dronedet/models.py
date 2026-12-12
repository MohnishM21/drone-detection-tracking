"""Faster R-CNN detectors from torchvision, adapted to small aerial targets.

Two backbones, both fine-tuned from COCO weights:
    mobilenet   MobileNetV3-Large FPN: fast
    resnet50    ResNet-50 FPN v2: accurate

Adaptations for this dataset:
- Every frame is scaled to 640 x 512. Visible frames are already that size;
  infrared frames (320 x 256) are doubled, so a 14 px drone becomes 28 px.
- The smallest anchor is 16 px instead of 32 px. Median objects are 14 to 30 px
  and the smallest are 5 px. The number of anchors per location is unchanged,
  so the pretrained region-proposal head still fits.
"""

import torch
from torchvision.models.detection import (FasterRCNN_MobileNet_V3_Large_FPN_Weights,
                                          FasterRCNN_ResNet50_FPN_V2_Weights,
                                          fasterrcnn_mobilenet_v3_large_fpn, fasterrcnn_resnet50_fpn_v2)
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor

from .data import NUM_CLASSES

MIN_SIZE, MAX_SIZE = 512, 640


def build(name, pretrained=True):
    """pretrained=True loads COCO detector weights; False builds an empty model (for loading a checkpoint).
    weights_backbone=None stops torchvision fetching ImageNet backbone weights we never use."""
    if name == "mobilenet":
        model = fasterrcnn_mobilenet_v3_large_fpn(
            weights=FasterRCNN_MobileNet_V3_Large_FPN_Weights.COCO_V1 if pretrained else None,
            weights_backbone=None, min_size=MIN_SIZE, max_size=MAX_SIZE)
        sizes = ((16, 32, 64, 128, 256),) * 3
        ratios = ((0.5, 1.0, 2.0),) * 3
    elif name == "resnet50":
        model = fasterrcnn_resnet50_fpn_v2(
            weights=FasterRCNN_ResNet50_FPN_V2_Weights.COCO_V1 if pretrained else None,
            weights_backbone=None, min_size=MIN_SIZE, max_size=MAX_SIZE)
        sizes = ((16,), (32,), (64,), (128,), (256,))
        ratios = ((0.5, 1.0, 2.0),) * 5
    else:
        raise ValueError(name)
    model.rpn.anchor_generator = AnchorGenerator(sizes, ratios)
    in_features = model.roi_heads.box_predictor.cls_score.in_features
    model.roi_heads.box_predictor = FastRCNNPredictor(in_features, NUM_CLASSES)
    model.roi_heads.detections_per_img = 20
    return model


def load(path, device="cuda"):
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build(ckpt["model"], pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    return model.to(device).eval(), ckpt
