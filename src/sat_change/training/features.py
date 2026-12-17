"""Cached encoder feature maps for the frozen-encoder experiments.

The encoder never changes, so each scene is encoded once and the head trains on the stored maps. That makes the
head cheap to fit even on a CPU. The price is that image-space augmentation (flips, colour jitter) is not available;
the head sees random crops of the stored maps instead.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from sat_change.data.io import read_image
from sat_change.data.scenes import Scene
from sat_change.models.head import SiameseChange, pad_to_stride
from sat_change.models.pretrained import prepare

STRIDES = (2, 4, 8, 16, 32)


@dataclass
class SceneFeatures:
    """Feature pyramids (float16, one tensor per scale, C x h x w) of both dates, plus the label mask."""

    key: str
    size: tuple[int, int]  # original height and width
    before: list[torch.Tensor]
    after: list[torch.Tensor]
    mask: np.ndarray  # H x W, 0/1


def encode_scene(model: SiameseChange, scene: Scene, device: str = "cpu") -> SceneFeatures:
    """Encode one scene whole (not tiled). The mask must exist."""
    if scene.mask is None:
        raise ValueError(f"scene {scene.key} has no mask")
    before, _ = read_image(scene.before)
    after, _ = read_image(scene.after)
    mask, _ = read_image(scene.mask)
    height, width = mask.shape[-2:]
    mask = mask.reshape(height, width).astype(np.uint8)
    if before.shape[1:] != mask.shape or after.shape != before.shape:
        raise ValueError(f"{scene.key}: image {before.shape}, {after.shape} and mask {mask.shape} disagree")
    pyramids = []
    for image in (before, after):
        x, _ = pad_to_stride(torch.from_numpy(prepare(image))[None].to(device))
        pyramids.append([f[0].half().cpu() for f in model.pyramid(x)])
    return SceneFeatures(scene.key, (height, width), pyramids[0], pyramids[1], mask)


def save_features(features: SceneFeatures, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({
        "key": features.key, "size": list(features.size), "mask": torch.from_numpy(features.mask),
        "before": features.before, "after": features.after,
    }, path)


def load_features(path: Path) -> SceneFeatures:
    payload = torch.load(path, map_location="cpu", weights_only=True)
    return SceneFeatures(payload["key"], (payload["size"][0], payload["size"][1]), payload["before"], payload["after"],
                         payload["mask"].numpy())


def scene_features(model: SiameseChange, scene: Scene, cache_dir: Path, device: str = "cpu") -> SceneFeatures:
    """Load a scene's cached features, encoding and caching them first if absent."""
    path = cache_dir / f"{scene.key}.features"  # not .pt: the dashboard lists every .pt as a model
    if path.exists():
        return load_features(path)
    features = encode_scene(model, scene, device)
    save_features(features, path)
    return features
