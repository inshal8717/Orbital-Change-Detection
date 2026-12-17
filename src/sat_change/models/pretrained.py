"""The SSL4EO-S12 ResNet-50 encoder (MoCo, 13 Sentinel-2 bands), used frozen.

Source of the weights: Wang et al., "SSL4EO-S12" (https://arxiv.org/abs/2211.07044), converted for TorchGeo and hosted
on Hugging Face. Licence of the weights: CC-BY-4.0, so any release that includes them must credit the authors.

What the weights expect was read from TorchGeo's weight definition (``ResNet50_Weights.SENTINEL2_ALL_MOCO``):

- 13 channels in the order ``SSL4EO_BANDS`` (top-of-atmosphere, Sentinel-2 L1C),
- raw digital numbers divided by 10 000, with no mean or standard deviation.

The weights file is pinned by revision and SHA-256 and is read with ``torch.load(weights_only=True)``, so a swapped
or tampered file is refused and cannot run code.
"""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from pathlib import Path

import numpy as np
import torch
from torch import nn

SSL4EO_BANDS = ("B1", "B2", "B3", "B4", "B5", "B6", "B7", "B8", "B8A", "B9", "B10", "B11", "B12")
DN_SCALE = 10_000.0
# Output channels of the five feature maps, at strides 2, 4, 8, 16 and 32.
FEATURE_CHANNELS = (64, 256, 512, 1024, 2048)
STRIDE = 32  # input sizes must be a multiple of this

WEIGHTS_FILE = "resnet50_sentinel2_all_moco-df8b932e.pth"
WEIGHTS_REVISION = "da4f3c9dbe09272eb902f3b37f46635fa4726879"
WEIGHTS_SHA256 = "df8b932e2a23a0773febedf3f650aa7d342b805f7876ca5ed6b139d7245d7c09"
WEIGHTS_URL = f"https://huggingface.co/torchgeo/resnet50_sentinel2_all_moco/resolve/{WEIGHTS_REVISION}/{WEIGHTS_FILE}"
WEIGHTS_LICENSE = "CC-BY-4.0"


def prepare(image: np.ndarray) -> np.ndarray:
    """Raw Sentinel-2 digital numbers (bands x H x W) -> the scale the weights were trained on. NaN becomes 0."""
    if image.ndim != 3 or image.shape[0] != len(SSL4EO_BANDS):
        raise ValueError(f"expected {len(SSL4EO_BANDS)} bands x H x W, got shape {image.shape}")
    return np.nan_to_num(image.astype(np.float32) / DN_SCALE)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def fetch_weights(directory: str | Path) -> Path:
    """Return the pinned weights file in ``directory``, downloading it first if needed. Refuses a wrong hash."""
    target = Path(directory) / WEIGHTS_FILE
    if not target.exists():
        target.parent.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(WEIGHTS_URL) as response, target.open("wb") as fh:
            shutil.copyfileobj(response, fh)
    actual = _sha256(target)
    if actual != WEIGHTS_SHA256:
        raise SystemExit(f"{target}: SHA-256 is {actual}, expected {WEIGHTS_SHA256}. Delete the file and retry.")
    return target


class PretrainedEncoder(nn.Module):
    """ResNet-50 that returns its five feature maps (strides 2, 4, 8, 16, 32). Always in eval mode, never trained."""

    def __init__(self, weights: str | Path | None) -> None:
        super().__init__()
        from torchvision.models import resnet50

        net = resnet50(weights=None)
        net.conv1 = nn.Conv2d(len(SSL4EO_BANDS), 64, kernel_size=7, stride=2, padding=3, bias=False)
        if weights is not None:
            state = torch.load(weights, map_location="cpu", weights_only=True)
            state = {k: v for k, v in state.items() if not k.startswith("fc.")}
            net.load_state_dict(state, strict=False)  # only the unused classifier layer is absent
        self.stem = nn.Sequential(net.conv1, net.bn1, net.relu)
        self.pool = net.maxpool
        self.stages = nn.ModuleList([net.layer1, net.layer2, net.layer3, net.layer4])
        self.pretrained = weights is not None
        for p in self.parameters():
            p.requires_grad_(False)
        self.eval()

    def train(self, mode: bool = True) -> PretrainedEncoder:
        return super().train(False)  # keep the batch-norm statistics fixed

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        if x.shape[-1] % STRIDE or x.shape[-2] % STRIDE:
            raise ValueError(f"input height and width must be multiples of {STRIDE}, got {tuple(x.shape[-2:])}")
        features = [self.stem(x)]
        x = self.pool(features[0])
        for stage in self.stages:
            x = stage(x)
            features.append(x)
        return features
