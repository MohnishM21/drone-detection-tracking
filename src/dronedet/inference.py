"""Batched inference over frames, and the inputs the metrics expect."""

import numpy as np
import torch

from .data import FrameDataset, collate


@torch.no_grad()
def predict_records(model, records, data_dir, batch_size=16, device="cuda", half=True, workers=2):
    """Detections for each record: (boxes (n, 4), scores (n,), labels (n,) as 0-based class indices)."""
    loader = torch.utils.data.DataLoader(FrameDataset(records, data_dir), batch_size=batch_size, shuffle=False,
                                         collate_fn=collate, num_workers=workers)
    model.eval()
    out = [None] * len(records)
    for imgs, _, idx in loader:
        imgs = [i.to(device, non_blocking=True) for i in imgs]
        with torch.autocast("cuda", dtype=torch.float16, enabled=half):
            preds = model(imgs)
        for k, p in zip(idx, preds):
            out[k] = (p["boxes"].float().cpu().numpy(), p["scores"].float().cpu().numpy(),
                      p["labels"].cpu().numpy() - 1)
    return out


def ground_truth(records):
    return [(np.asarray(r["boxes"], float).reshape(-1, 4), np.asarray(r["classes"], int)) for r in records]
