"""Evaluate a SCBS-Net checkpoint using global pixel counts."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data import build_dataset
from inference import load_model, predict_u8, save_png


def prediction_keys(dataset):
    """Match each window to its final-frame annotation."""
    keys = []
    seen = set()
    for images, masks, start in dataset.samples:
        end = start + dataset.seq_len
        if any(images[i].stem != masks[i].stem for i in range(start, end)):
            raise ValueError(f"Image and mask frame names differ: {images[end - 1]}")
        frame = images[end - 1]
        folder = frame.parent.parent if frame.parent.name == "images" else frame.parent
        key = folder.name, frame.stem
        if key in seen:
            raise ValueError(f"Duplicate evaluation frame: {key}")
        keys.append(key)
        seen.add(key)
    return keys


def pixel_counts(prediction, target):
    """Return true positive, false positive, and false negative pixel counts."""
    return (
        int(np.count_nonzero(prediction & target)),
        int(np.count_nonzero(prediction & ~target)),
        int(np.count_nonzero(~prediction & target)),
    )


def compute_metrics(tp, fp, fn):
    eps = 1e-8
    precision = tp / (tp + fp + eps)
    recall = tp / (tp + fn + eps)
    return {
        "precision": precision,
        "recall": recall,
        "iou": tp / (tp + fp + fn + eps),
        "f1": 2 * precision * recall / (precision + recall + eps),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--base", type=int, default=16)
    parser.add_argument("--threshold", type=int, default=128, choices=range(256), metavar="0-255")
    parser.add_argument("--save-dir", type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    dataset = build_dataset(args.data, args.split, sequence_length=args.frames,
                            stride=1, resize=args.resize or None, augment=False)
    keys = prediction_keys(dataset)
    loader = DataLoader(dataset, batch_size=1, shuffle=False, num_workers=0)
    model = load_model(args.checkpoint, device, args.frames, args.base, auxiliary=True)
    if args.save_dir is not None and args.save_dir.exists() and any(args.save_dir.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {args.save_dir}")

    tp = fp = fn = 0
    with torch.inference_mode():
        for index, (frames, masks) in enumerate(loader):
            probability = predict_u8(model, frames.to(device))[0]
            prediction = probability >= args.threshold
            target = masks[0, 0].numpy() > 0
            a, b, c = pixel_counts(prediction, target)
            tp += a
            fp += b
            fn += c
            if args.save_dir is not None:
                seq, stem = keys[index]
                save_png(args.save_dir / "predictions" / seq / (stem + ".png"), probability)
            if (index + 1) % 500 == 0:
                print(f"Evaluated {index + 1}/{len(keys)} frames", flush=True)

    report = {"split": args.split, "frames": len(keys), "threshold": args.threshold,
              "tp": tp, "fp": fp, "fn": fn, **compute_metrics(tp, fp, fn)}
    rendered = json.dumps(report, indent=2)
    if args.save_dir is not None:
        (args.save_dir / "metrics.json").write_text(rendered + "\n", encoding="utf-8")
    print(rendered, flush=True)


if __name__ == "__main__":
    main()
