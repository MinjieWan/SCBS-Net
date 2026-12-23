"""Shared model loading and prediction utilities."""

from pathlib import Path

import cv2
import numpy as np
import torch

from model import SCBSNet


def load_model(checkpoint, device, frames=5, base=16, auxiliary=False):
    """Load a SCBS-Net state dictionary onto the selected device."""
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = saved.get("model", saved)
    model = SCBSNet(base=base, timesteps=frames, return_aux=auxiliary)
    model.load_state_dict(state, strict=True)
    return model.to(device).eval()


def predict_u8(model, images):
    output = model(images)
    logits = output[0] if isinstance(output, tuple) else output
    return (logits.sigmoid()[:, 0].cpu().numpy() * 255).astype(np.uint8)


def read_frame(path, size):
    gray = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if gray is None:
        raise OSError(f"Cannot read frame: {path}")
    if size:
        gray = cv2.resize(gray, (size, size), interpolation=cv2.INTER_LINEAR)
    return gray.astype(np.float32) / 255.0


def save_png(path, image):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    ok, encoded = cv2.imencode(".png", image)
    if not ok:
        raise OSError(f"Cannot encode prediction: {path}")
    encoded.tofile(path)
