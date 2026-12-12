"""Fine-tune a detector on one split strategy, keep the best validation checkpoint, score its test set.

    python scripts/train.py --model mobilenet --split sessions
    python scripts/train.py --model resnet50 --split sessions --epochs 5

Training uses every 10th video frame of the training videos (consecutive
extracted frames are 1/6 s apart and nearly identical). Validation and test use
every 5th frame. Writes models/<model>_<split>.pt, results/splits/<split>.json
and results/training/<model>_<split>.csv.
"""

import argparse
import csv
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from dronedet.data import FrameDataset, collate, load_records
from dronedet.inference import ground_truth, predict_records
from dronedet.labels import CLASSES
from dronedet.metrics import evaluate
from dronedet.models import build
from dronedet.splits import frame_split, video_split, videos_with_metadata

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"


def split_records(records, strategy, seed=0):
    if strategy == "frames":
        assignment = frame_split([f"{r['video']}/{r['frame']}" for r in records], seed)
        split_of = [assignment[f"{r['video']}/{r['frame']}"] for r in records]
    else:
        assignment = video_split(videos_with_metadata(DATA / "halmstad"), strategy, seed)
        split_of = [assignment[r["video"]] for r in records]
    out = {"train": [], "val": [], "test": []}
    for r, s in zip(records, split_of):
        out[s].append(r)
    out["train"] = [r for r in out["train"] if r["frame"] % 10 == 0]
    return out, assignment


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["mobilenet", "resnet50"], default="mobilenet")
    ap.add_argument("--split", choices=["frames", "videos", "sessions"], default="sessions")
    ap.add_argument("--epochs", type=int, default=6)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=0.01)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    run = f"{args.model}_{args.split}"

    splits, assignment = split_records(load_records(DATA), args.split, args.seed)
    (ROOT / "results" / "splits").mkdir(parents=True, exist_ok=True)
    with open(ROOT / "results" / "splits" / f"{args.split}.json", "w") as fh:
        json.dump(assignment, fh)
    val = splits["val"][::2]
    print(f"{run}: train {len(splits['train'])} frames, val {len(val)}, test {len(splits['test'])}", flush=True)

    model = build(args.model).cuda()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.SGD(params, lr=args.lr, momentum=0.9, weight_decay=1e-4)
    loader = torch.utils.data.DataLoader(FrameDataset(splits["train"], DATA, train=True), batch_size=args.batch,
                                         shuffle=True, collate_fn=collate, num_workers=4, drop_last=True,
                                         persistent_workers=True)
    total = args.epochs * len(loader)
    warmup = min(500, total // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: (s + 1) / warmup if s < warmup else 0.5 * (1 + math.cos(math.pi * (s - warmup) / (total - warmup))))
    scaler = torch.amp.GradScaler()
    log, best = [], -1.0
    classes = list(range(len(CLASSES)))
    ckpt_path = ROOT / "models" / f"{run}.pt"
    ckpt_path.parent.mkdir(exist_ok=True)
    tic = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for imgs, targets, _ in loader:
            imgs = [i.cuda(non_blocking=True) for i in imgs]
            targets = [{k: v.cuda(non_blocking=True) for k, v in t.items()} for t in targets]
            with torch.autocast("cuda", dtype=torch.float16):
                loss = sum(model(imgs, targets).values())
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(params, 10.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            losses.append(loss.item())
        m = evaluate(predict_records(model, val, DATA), ground_truth(val), classes)
        row = {"epoch": epoch, "train_loss": float(np.mean(losses)), "val_map50": m["map50"],
               "val_map50_95": m["map50_95"], "minutes": (time.time() - tic) / 60}
        log.append(row)
        print(f"  epoch {epoch}: loss {row['train_loss']:.3f}  val mAP50 {m['map50']:.3f}  mAP50:95 {m['map50_95']:.3f}"
              f"  ({row['minutes']:.0f} min)", flush=True)
        if m["map50"] > best:
            best = m["map50"]
            torch.save({"model": args.model, "split": args.split, "epoch": epoch, "state_dict": model.state_dict(),
                        "val": m}, ckpt_path)

    model.load_state_dict(torch.load(ckpt_path, weights_only=False)["state_dict"])
    test = evaluate(predict_records(model, splits["test"], DATA), ground_truth(splits["test"]), classes)
    print(f"  test ({len(splits['test'])} frames): mAP50 {test['map50']:.3f}  mAP50:95 {test['map50_95']:.3f}  " +
          "  ".join(f"{CLASSES[c]} {test[c]['ap50']:.3f}" for c in classes), flush=True)
    out = ROOT / "results" / "training"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / f"{run}.csv", "w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(log[0].keys()))
        writer.writeheader()
        writer.writerows(log)
    with open(out / f"{run}_test.json", "w") as fh:
        json.dump({"test_frames": len(splits["test"]), **{k: v for k, v in test.items()}}, fh, default=str)


if __name__ == "__main__":
    main()
