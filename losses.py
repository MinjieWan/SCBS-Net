"""Losses and metrics for highly imbalanced infrared masks."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class BackgroundAwareLoss(nn.Module):
    """Positive weighted BCE + focal Tversky + boundary consistency.

    The boundary term compares gradients of the target mask and predicted
    probabilities.
    """

    def __init__(self, pos_weight: float = 4.0, bce_weight: float = 0.45,
                 tversky_weight: float = 0.50, boundary_weight: float = 0.05,
                 focal_gamma: float = 2.0, hard_negative_weight: float = 3.0,
                 bright_negative_weight: float = 2.0, bright_threshold: float = 0.75):
        super().__init__()
        self.register_buffer("pos_weight", torch.tensor(float(pos_weight)))
        self.bce_weight = bce_weight
        self.tversky_weight = tversky_weight
        self.boundary_weight = boundary_weight
        self.focal_gamma = focal_gamma
        self.hard_negative_weight = hard_negative_weight
        self.bright_negative_weight = bright_negative_weight
        self.bright_threshold = bright_threshold

    @staticmethod
    def _boundary(x):
        dx = F.pad(x[:, :, :, 1:] - x[:, :, :, :-1], (0, 1, 0, 0))
        dy = F.pad(x[:, :, 1:, :] - x[:, :, :-1, :], (0, 0, 0, 1))
        return (dx.abs() + dy.abs()).clamp(0, 1)

    def forward(self, logits: torch.Tensor, target: torch.Tensor, image: torch.Tensor | None = None) -> torch.Tensor:
        if target.dim() == 3:
            target = target.unsqueeze(1)
        # Normalize foreground and background independently. Infrared targets often occupy <1% of the image, so a plain mean BCE favors predicting background everywhere.
        pos = target
        neg = 1.0 - target
        prob = torch.sigmoid(logits)
        pos_loss = F.softplus(-logits) * ((1.0 - prob).detach() ** self.focal_gamma) * pos
        # Hard negatives are bright/background pixels with high predicted probability.
        hard_weight = 1.0 + self.hard_negative_weight * (prob.detach() ** self.focal_gamma)
        if image is not None:
            if image.dim() == 3:
                image = image.unsqueeze(1)
            if image.shape[-2:] != logits.shape[-2:]:
                image = F.interpolate(image.float(), size=logits.shape[-2:], mode="bilinear", align_corners=False)
            bright = ((image.float() - self.bright_threshold) /
                      max(1.0 - self.bright_threshold, 1e-6)).clamp(0.0, 1.0)
            hard_weight = hard_weight + self.bright_negative_weight * bright.detach()
        neg_loss = F.softplus(logits) * hard_weight * neg
        pos_count = pos.sum().clamp_min(1.0)
        neg_count = neg.sum().clamp_min(1.0)
        bce = 0.5 * neg_loss.sum() / neg_count
        bce = bce + 0.5 * self.pos_weight.to(logits.device) * pos_loss.sum() / pos_count
        dims = (1, 2, 3)
        tp = (prob * target).sum(dims)
        fp = (prob * (1 - target)).sum(dims)
        fn = ((1 - prob) * target).sum(dims)
        tversky = (tp + 1e-5) / (tp + 0.7 * fp + 0.3 * fn + 1e-5)
        focal_tversky = (1.0 - tversky).pow(0.75).mean()
        boundary = F.l1_loss(self._boundary(prob), self._boundary(target))
        return self.bce_weight * bce + self.tversky_weight * focal_tversky + self.boundary_weight * boundary


@torch.no_grad()
def segmentation_metrics(logits: torch.Tensor, target: torch.Tensor, threshold: float = 0.5):
    prob = torch.sigmoid(logits)
    pred = prob >= threshold
    target = target >= 0.5
    tp = (pred & target).sum().item()
    fp = (pred & ~target).sum().item()
    fn = (~pred & target).sum().item()
    union = tp + fp + fn
    return {
        "precision": tp / max(tp + fp, 1),
        "recall": tp / max(tp + fn, 1),
        "iou": tp / max(union, 1),
        "f1": 2 * tp / max(2 * tp + fp + fn, 1),
        "false_alarm_pixels": fp,
    }


def merge_metrics(total, current):
    for key in total:
        total[key] += current[key]
    return total

