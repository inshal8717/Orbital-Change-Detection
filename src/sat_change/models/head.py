"""A small supervised change head on top of a frozen encoder, and the model that joins the two.

The head sees only the absolute difference between the before and after feature maps at each of the encoder's five
scales. It decodes them from coarse to fine, upsampling and adding the next finer difference, and ends in one logit
per pixel. Apply a sigmoid to get a change probability.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from sat_change.models.inference import tile_starts
from sat_change.models.pretrained import FEATURE_CHANNELS, STRIDE, PretrainedEncoder, prepare


def _conv_bn_relu(channels: int) -> nn.Sequential:
    return nn.Sequential(nn.Conv2d(channels, channels, 3, padding=1, bias=False), nn.BatchNorm2d(channels), nn.ReLU(inplace=True))


class ChangeHead(nn.Module):
    """Feature pyramids of two dates -> one change logit per pixel."""

    def __init__(self, channels: tuple[int, ...] = FEATURE_CHANNELS, width: int = 64) -> None:
        super().__init__()
        self.reduce = nn.ModuleList(
            nn.Sequential(nn.Conv2d(c, width, 1, bias=False), nn.BatchNorm2d(width)) for c in channels
        )
        self.refine = nn.ModuleList(_conv_bn_relu(width) for _ in channels[:-1])
        self.out = nn.Conv2d(width, 1, 1)

    def forward(self, before: list[torch.Tensor], after: list[torch.Tensor], size: tuple[int, int]) -> torch.Tensor:
        """``before`` and ``after`` are the encoder's feature maps; ``size`` is the output (height, width)."""
        diffs = [self.reduce[i]((a - b).abs()) for i, (a, b) in enumerate(zip(before, after))]
        x = diffs[-1]
        for i in reversed(range(len(diffs) - 1)):
            x = F.interpolate(x, size=diffs[i].shape[-2:], mode="bilinear", align_corners=False)
            x = self.refine[i](x + diffs[i])
        x = F.interpolate(x, size=size, mode="bilinear", align_corners=False)
        return self.out(x)


def pad_to_stride(x: torch.Tensor) -> tuple[torch.Tensor, tuple[int, int]]:
    """Pad bottom and right (reflect) so height and width are multiples of the encoder stride."""
    h, w = x.shape[-2:]
    ph, pw = (-h) % STRIDE, (-w) % STRIDE
    if ph or pw:
        mode = "reflect" if h > ph and w > pw else "replicate"
        x = F.pad(x, (0, pw, 0, ph), mode=mode)
    return x, (h, w)


class SiameseChange(nn.Module):
    """Frozen encoder plus trainable head. ``forward`` takes prepared before/after tensors (B x 13 x H x W)."""

    default_threshold: float | None = None  # the probability cut a release recommends; None until one is set

    def __init__(self, encoder: PretrainedEncoder, head: ChangeHead | None = None) -> None:
        super().__init__()
        self.encoder = encoder
        self.head = head if head is not None else ChangeHead()

    def pyramid(self, x: torch.Tensor) -> list[torch.Tensor]:
        """Encoder feature maps for an image whose sides are multiples of the stride."""
        with torch.no_grad():
            return self.encoder(x)

    def forward(self, before: torch.Tensor, after: torch.Tensor) -> torch.Tensor:
        before, size = pad_to_stride(before)
        after, _ = pad_to_stride(after)
        with torch.no_grad():
            fa, fb = self.encoder(before), self.encoder(after)
        return self.head(fa, fb, before.shape[-2:])[..., : size[0], : size[1]]

    @torch.no_grad()
    def score_full(self, before_dn: np.ndarray, after_dn: np.ndarray, device: str = "cpu") -> np.ndarray:
        """Change probability (H x W) with the whole scene encoded at once.

        The feature maps are rounded to float16 exactly as in the training cache, so the scores match the
        out-of-fold scores the threshold was fitted on. Use ``score`` for scenes too large to encode whole.
        """
        if before_dn.shape != after_dn.shape:
            raise ValueError(f"before/after shapes differ: {before_dn.shape} vs {after_dn.shape}")
        self.eval()
        padded = []
        for image in (before_dn, after_dn):
            x, size = pad_to_stride(torch.from_numpy(prepare(image))[None].to(device))
            padded.append([f.half().float() for f in self.encoder(x)])
        out = torch.sigmoid(self.head(padded[0], padded[1], (padded[0][0].shape[-2] * 2, padded[0][0].shape[-1] * 2)))
        return out[0, 0, : size[0], : size[1]].cpu().numpy()

    @torch.no_grad()
    def score(
        self,
        before_dn: np.ndarray,
        after_dn: np.ndarray,
        device: str = "cpu",
        tile_size: int = 512,
        overlap: int = 32,
    ) -> np.ndarray:
        """Change probability (H x W) for a registered pair of raw digital-number scenes, scored tile by tile."""
        if tile_size < STRIDE or tile_size <= overlap:
            raise ValueError("tile_size must be at least the encoder stride and greater than overlap")
        if before_dn.shape != after_dn.shape:
            raise ValueError(f"before/after shapes differ: {before_dn.shape} vs {after_dn.shape}")
        self.eval()
        a = torch.from_numpy(prepare(before_dn))
        b = torch.from_numpy(prepare(after_dn))
        h, w = a.shape[-2:]
        total, weights = np.zeros((h, w), np.float32), np.zeros((h, w), np.float32)
        step = tile_size - overlap
        for y in tile_starts(h, tile_size, step):
            for x in tile_starts(w, tile_size, step):
                window = (slice(None), slice(y, min(y + tile_size, h)), slice(x, min(x + tile_size, w)))
                prob = torch.sigmoid(self(a[window][None].to(device), b[window][None].to(device)))[0, 0].cpu().numpy()
                th, tw = prob.shape
                total[y:y + th, x:x + tw] += prob
                weights[y:y + th, x:x + tw] += 1
        return total / np.maximum(weights, 1)
