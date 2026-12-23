"""Generate final-frame probability maps for one sequence."""

import argparse
from collections import deque
from pathlib import Path

import numpy as np
import torch

from data import _files
from inference import load_model, predict_u8, read_frame, save_png


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sequence-dir", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--resize", type=int, default=256)
    parser.add_argument("--base", type=int, default=16)
    parser.add_argument("--device", choices=("cpu", "cuda"))
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be positive.")
    files = _files(args.sequence_dir)
    if len(files) < args.frames:
        parser.error(f"Expected at least {args.frames} frames in {args.sequence_dir}.")
    if len({p.stem for p in files}) != len(files):
        parser.error("Frame stems must be unique.")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Choose an empty output directory: {args.output_dir}")
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = load_model(args.checkpoint, device, args.frames, args.base)
    window = deque(maxlen=args.frames)
    count = 0
    with torch.inference_mode():
        for path in files:
            window.append(read_frame(path, args.resize))
            if len(window) == args.frames:
                frames = torch.from_numpy(np.stack(window))[None, None].to(device)
                probability = predict_u8(model, frames)[0]
                save_png(args.output_dir / (path.stem + ".png"), probability)
                count += 1
    print(f"Saved {count} probability maps to {args.output_dir}")


if __name__ == "__main__":
    main()
