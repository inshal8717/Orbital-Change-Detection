"""Change detection on one registered before/after pair.

This is the one place that turns a checkpoint and two image files into a change score, a mask and a
summary. The dashboard and the tests both call it, so the interface and the command line share one path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from sat_change.data.io import read_image
from sat_change.evaluation.metrics import rank_auc, segmentation_metrics
from sat_change.evaluation.postprocess import binary_mask
from sat_change.models import baselines
from sat_change.models.encoder import SatelliteEncoder
from sat_change.models.head import SiameseChange
from sat_change.models.inference import score_pair
from sat_change.models.pretrained import SSL4EO_BANDS

MAX_MAP_POINTS = 5000
WHOLE_SCENE_PIXELS = 2_000_000  # up to this size a head scores the scene in one piece, as it was fitted
DEFAULT_HEAD_THRESHOLD = 0.5


@dataclass(frozen=True)
class Detection:
    """Everything the dashboard shows for one pair. Arrays are C x H x W (images) or H x W (score, mask)."""

    before: np.ndarray
    after: np.ndarray
    score: np.ndarray
    mask: np.ndarray
    threshold: float
    profile: dict[str, Any] = field(default_factory=dict)

    @property
    def changed_fraction(self) -> float:
        return float(self.mask.mean())

    def summary(self) -> dict[str, float]:
        return {"threshold": self.threshold, "changed_fraction": self.changed_fraction}


def run_detection(
    model: SatelliteEncoder | SiameseChange,
    before_path: str | Path,
    after_path: str | Path,
    *,
    tile_size: int = 512,
    overlap: int = 32,
    threshold: float | None = None,
) -> Detection:
    """Score a pair and threshold it. ``threshold=None`` uses Otsu's method on an encoder's score, and the release
    threshold (else 0.5) on a head's probability."""
    if isinstance(model, SiameseChange):
        return _run_head(model, before_path, after_path, tile_size, overlap, threshold)
    score, profile = score_pair(model, before_path, after_path, tile_size=tile_size, overlap=overlap)
    mask, used = binary_mask(score, threshold)
    before, _ = read_image(before_path)
    after, _ = read_image(after_path)
    return Detection(before=before, after=after, score=score, mask=mask, threshold=used, profile=profile)


def _run_head(model: SiameseChange, before_path, after_path, tile_size: int, overlap: int, threshold: float | None) -> Detection:
    before, profile = read_image(before_path)
    after, _ = read_image(after_path)
    if before.shape[0] != len(SSL4EO_BANDS):
        raise ValueError(f"this model needs the {len(SSL4EO_BANDS)} Sentinel-2 bands in the order {', '.join(SSL4EO_BANDS)}; "
                         f"the image has {before.shape[0]} bands")
    device = next(model.parameters()).device.type
    if before.shape[1] * before.shape[2] <= WHOLE_SCENE_PIXELS:
        score = model.score_full(before, after, device)
    else:
        score = model.score(before, after, device, tile_size, overlap)
    if threshold is None:
        threshold = model.default_threshold if model.default_threshold is not None else DEFAULT_HEAD_THRESHOLD
    mask, used = binary_mask(score, threshold)
    return Detection(before=before, after=after, score=score, mask=mask, threshold=used, profile=profile)


def run_difference_detection(before_path: str | Path, after_path: str | Path, *, threshold: float | None = None) -> Detection:
    """The classical fallback, no network: per-pixel distance between the raw values. ``None`` uses Otsu's method."""
    before, profile = read_image(before_path)
    after, _ = read_image(after_path)
    if before.shape != after.shape:
        raise ValueError(f"before/after shapes differ: {before.shape} vs {after.shape}; coregister first")
    score = baselines.raw_difference(before, after)
    mask, used = binary_mask(score, threshold)
    return Detection(before=before, after=after, score=score, mask=mask, threshold=used, profile=profile)


def evaluate_against(detection: Detection, truth: np.ndarray) -> dict[str, float]:
    """IoU, F1, precision, recall, accuracy and AUROC against a boolean truth mask of the same shape."""
    if truth.shape != detection.mask.shape:
        raise ValueError(f"mask shape {truth.shape} does not match the image {detection.mask.shape}")
    metrics = segmentation_metrics(detection.mask, truth)
    metrics["auroc"] = rank_auc(detection.score, truth)
    return metrics


def display_rgb(arr: np.ndarray) -> np.ndarray:
    """The first three bands (or one band repeated) stretched to [0, 1] for display."""
    image = arr[:3] if arr.shape[0] >= 3 else np.repeat(arr[:1], 3, axis=0)
    image = np.moveaxis(image, 0, -1)
    lo, hi = np.nanpercentile(image, [2, 98])
    return np.clip((image - lo) / max(float(hi - lo), 1e-6), 0, 1)


def has_geo(profile: dict[str, Any]) -> bool:
    return bool(profile) and "transform" in profile and "crs" in profile


def geotiff_bytes(arr: np.ndarray, profile: dict[str, Any]) -> bytes | None:
    """A single-band GeoTIFF in memory, or None when there is no georeferencing or rasterio is missing."""
    if not has_geo(profile):
        return None
    try:
        from rasterio.io import MemoryFile
    except ImportError:
        return None
    output = {k: v for k, v in profile.items() if k in ("crs", "transform")}
    output.update(driver="GTiff", count=1, dtype="float32", height=arr.shape[0], width=arr.shape[1], compress="deflate")
    with MemoryFile() as memory:
        with memory.open(**output) as dataset:
            dataset.write(arr.astype(np.float32), 1)
        return memory.read()


def changed_points(mask: np.ndarray, transform, crs, max_points: int = MAX_MAP_POINTS) -> tuple[np.ndarray, np.ndarray]:
    """Latitude and longitude of changed pixels, evenly subsampled to at most ``max_points``.

    Subsampling picks positions in the flat list of changed pixels, so each row and column still refers
    to the same pixel.
    """
    from rasterio.transform import xy
    from rasterio.warp import transform as warp_transform

    flat = np.flatnonzero(mask > 0)
    step = max(1, flat.size // max_points)
    rows, cols = np.unravel_index(flat[::step], mask.shape)
    xs, ys = xy(transform, rows, cols)
    lon, lat = warp_transform(crs, "EPSG:4326", xs, ys)
    return np.asarray(lat), np.asarray(lon)
