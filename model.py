"""SCBS-Net model and its spatiotemporal building blocks."""


from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ConvNormAct(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, stride: int = 1, groups: int = 1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_ch, out_ch, 3, stride=stride, padding=1, groups=groups, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.SiLU(inplace=True),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class SeparableResidual(nn.Module):
    """Depthwise-separable residual block used in the spatial path."""

    def __init__(self, channels: int, expansion: int = 2):
        super().__init__()
        hidden = channels * expansion
        self.pw1 = nn.Conv2d(channels, hidden, 1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden)
        self.dw = nn.Conv2d(hidden, hidden, 3, padding=1, groups=hidden, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden)
        self.pw2 = nn.Conv2d(hidden, channels, 1, bias=False)
        self.bn3 = nn.BatchNorm2d(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = F.silu(self.bn1(self.pw1(x)), inplace=True)
        y = F.silu(self.bn2(self.dw(y)), inplace=True)
        return F.silu(x + self.bn3(self.pw2(y)), inplace=True)


class TemporalContrastBackgroundSuppression(nn.Module):
    """Learnable local-contrast and temporal-contrast background filtering.

    A temporal median is more robust than a single adjacent-frame difference
    when the camera or the background is moving. A confidence gate learns
    when the temporal and local contrasts are reliable, which prevents
    background clutter from being blindly amplified.
    """

    def __init__(self, out_channels: int = 16):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Conv2d(2, 8, 3, padding=1, bias=False),
            nn.BatchNorm2d(8),
            nn.SiLU(inplace=True),
            nn.Conv2d(8, 1, 1),
            nn.Sigmoid(),
        )
        self.proj = nn.Sequential(
            ConvNormAct(2, out_channels),
            SeparableResidual(out_channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, 1, T, H, W], output: [B, T, C, H, W]
        b, _, t, h, w = x.shape
        frames = x[:, 0].unsqueeze(2)  # [B, T, 1, H, W]
        median = frames.median(dim=1, keepdim=True).values
        temporal_contrast = frames - median
        local_background = F.avg_pool2d(
            frames.flatten(0, 1), kernel_size=7, stride=1, padding=3
        ).view(b, t, 1, h, w)
        local_residual = frames - local_background
        gate_in = torch.cat([
            temporal_contrast.abs().flatten(0, 1),
            local_residual.abs().flatten(0, 1),
        ], dim=1)
        confidence = self.gate(gate_in).view(b, t, 1, h, w)
        enhanced = frames + confidence * temporal_contrast + 0.5 * local_residual
        features = torch.cat([enhanced, local_residual], dim=2).flatten(0, 1)
        return self.proj(features).view(b, t, -1, h, w)


class ConvGRUCell(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.gates = nn.Conv2d(channels * 2, channels * 2, 3, padding=1, bias=True)
        self.candidate = nn.Conv2d(channels * 2, channels, 3, padding=1, bias=True)

    def forward(self, x: torch.Tensor, h: torch.Tensor | None) -> torch.Tensor:
        if h is None:
            h = torch.zeros_like(x)
        z, r = self.gates(torch.cat([x, h], dim=1)).chunk(2, dim=1)
        z, r = torch.sigmoid(z), torch.sigmoid(r)
        n = torch.tanh(self.candidate(torch.cat([x, r * h], dim=1)))
        return (1.0 - z) * h + z * n


class TemporalVariationGuidedFusion(nn.Module):
    """Parallel temporal branches fused using normalized temporal variance."""

    def __init__(self, channels: int):
        super().__init__()
        self.fast = nn.Sequential(
            nn.Conv3d(channels, channels, (3, 1, 1), padding=(1, 0, 0), groups=channels, bias=False),
            nn.BatchNorm3d(channels),
            nn.SiLU(inplace=True),
            nn.Conv3d(channels, channels, 1, bias=False),
        )
        self.gru = ConvGRUCell(channels)
        self.fuse = nn.Sequential(
            nn.Conv2d(channels + 1, channels, 1, bias=False),
            nn.BatchNorm2d(channels),
            nn.SiLU(inplace=True),
        )
        self.selector = nn.Sequential(
            nn.Conv2d(channels * 2 + 1, channels // 4 if channels >= 4 else 1, 1),
            nn.SiLU(inplace=True),
            nn.Conv2d(channels // 4 if channels >= 4 else 1, 1, 1),
            nn.Sigmoid(),
        )

    def forward(self, sequence: torch.Tensor) -> torch.Tensor:
        # sequence: [B, T, C, H, W]
        b, t, c, h, w = sequence.shape
        x = sequence.permute(0, 2, 1, 3, 4)
        fast = self.fast(x).mean(dim=2)
        hidden = None
        for i in range(t):
            hidden = self.gru(sequence[:, i], hidden)
        stable = hidden
        uncertainty = sequence.var(dim=1, unbiased=False).mean(dim=1, keepdim=True)
        uncertainty = uncertainty / (uncertainty.mean(dim=(-2, -1), keepdim=True) + 1e-6)
        joint = torch.cat([fast, stable, uncertainty], dim=1)
        selector = self.selector(joint)
        fused = selector * stable + (1.0 - selector) * fast
        return self.fuse(torch.cat([fused, uncertainty], dim=1))


class GatedSkip(nn.Module):
    def __init__(self, skip_ch: int, decoder_ch: int):
        super().__init__()
        self.skip_proj = nn.Conv2d(skip_ch, decoder_ch, 1, bias=False)
        self.gate = nn.Sequential(
            nn.Conv2d(decoder_ch * 2, decoder_ch, 1, bias=False),
            nn.BatchNorm2d(decoder_ch),
            nn.Sigmoid(),
        )

    def forward(self, decoder: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        skip = self.skip_proj(skip)
        gate = self.gate(torch.cat([decoder, skip], dim=1))
        return decoder + gate * skip


class SCBSNet(nn.Module):
    """Compact complex-background robust detector.

    Input is ``[B, 1, T, H, W]`` and output is a single-frame logit map
    ``[B, 1, H, W]`` for the last frame in the temporal window.
    """

    def __init__(self, in_channels: int = 1, base: int = 16, timesteps: int = 5,
                 return_aux: bool = False):
        super().__init__()
        self.timesteps = timesteps
        self.return_aux = return_aux
        self.suppressor = TemporalContrastBackgroundSuppression(base)
        self.stem = nn.Sequential(ConvNormAct(base, base), SeparableResidual(base))
        self.down1 = nn.Sequential(ConvNormAct(base, base * 2, stride=2), SeparableResidual(base * 2))
        self.down2 = nn.Sequential(ConvNormAct(base * 2, base * 4, stride=2), SeparableResidual(base * 4))
        self.mix0 = TemporalVariationGuidedFusion(base)
        self.mix1 = TemporalVariationGuidedFusion(base * 2)
        self.mix2 = TemporalVariationGuidedFusion(base * 4)
        self.up1 = nn.Sequential(ConvNormAct(base * 4, base * 2), SeparableResidual(base * 2))
        self.skip1 = GatedSkip(base * 2, base * 2)
        self.up2 = nn.Sequential(ConvNormAct(base * 2, base), SeparableResidual(base))
        self.skip0 = GatedSkip(base, base)
        # Project the original final frame for gated detail compensation.
        self.raw_proj = nn.Sequential(
            nn.Conv2d(in_channels, base, 3, padding=1, bias=False),
            nn.BatchNorm2d(base),
            nn.SiLU(inplace=True),
        )
        self.raw_gate = nn.Sequential(
            nn.Conv2d(base * 2, base, 1, bias=False),
            nn.BatchNorm2d(base),
            nn.Sigmoid(),
        )
        self.head = nn.Sequential(
            ConvNormAct(base, base),
            nn.Conv2d(base, 1, 1),
        )
        self.edge_refine = nn.Sequential(
            nn.Conv2d(2, base, 3, padding=1, bias=False),
            nn.BatchNorm2d(base),
            nn.SiLU(inplace=True),
            nn.Conv2d(base, 1, 1),
        )
        # Auxiliary outputs supervise intermediate fused features.
        self.aux1_head = nn.Conv2d(base * 2, 1, 1)
        self.aux2_head = nn.Conv2d(base * 4, 1, 1)

    @staticmethod
    def _edge(x: torch.Tensor) -> torch.Tensor:
        dx = F.pad(x[:, :, :, 1:] - x[:, :, :, :-1], (0, 1, 0, 0))
        dy = F.pad(x[:, :, 1:, :] - x[:, :, :-1, :], (0, 0, 0, 1))
        return (dx.abs() + dy.abs()).clamp(0.0, 1.0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:  # Single-frame input: [B,1,H,W].
            x = x.unsqueeze(2)
        if x.dim() != 5:
            raise ValueError(f"Expected [B,1,T,H,W], got {tuple(x.shape)}")
        b, c, t, h, w = x.shape
        if c != 1:
            raise ValueError("SCBSNet currently expects one grayscale channel")

        enhanced = self.suppressor(x)
        f0_seq = self.stem(enhanced.flatten(0, 1)).view(b, t, -1, h, w)
        f1_seq = self.down1(f0_seq.flatten(0, 1))
        h1, w1 = f1_seq.shape[-2:]
        f1_seq = f1_seq.view(b, t, -1, h1, w1)
        f2_seq = self.down2(f1_seq.flatten(0, 1))
        h2, w2 = f2_seq.shape[-2:]
        f2_seq = f2_seq.view(b, t, -1, h2, w2)

        f0 = self.mix0(f0_seq)
        f1 = self.mix1(f1_seq)
        f2 = self.mix2(f2_seq)

        y = F.interpolate(f2, size=f1.shape[-2:], mode="bilinear", align_corners=False)
        y = self.up1(y)
        y = self.skip1(y, f1)
        y = F.interpolate(y, size=f0.shape[-2:], mode="bilinear", align_corners=False)
        y = self.up2(y)
        y = self.skip0(y, f0)
        raw = self.raw_proj(x[:, :, -1])
        y = y + self.raw_gate(torch.cat([y, raw], dim=1)) * raw
        y = F.interpolate(y, size=(h, w), mode="bilinear", align_corners=False)
        logits = self.head(y)
        edge = self._edge(x[:, :, -1])
        logits = logits + 0.15 * self.edge_refine(torch.cat([logits, edge], dim=1))
        if self.return_aux:
            aux1 = F.interpolate(self.aux1_head(f1), size=(h, w), mode="bilinear", align_corners=False)
            aux2 = F.interpolate(self.aux2_head(f2), size=(h, w), mode="bilinear", align_corners=False)
            return logits, (aux1, aux2)
        return logits


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


if __name__ == "__main__":
    net = SCBSNet()
    inp = torch.randn(2, 1, 5, 128, 128)
    out = net(inp)
    print("output:", tuple(out.shape), "params:", count_parameters(net))
