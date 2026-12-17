"""Checkpoint loading and device choice."""

from __future__ import annotations

from pathlib import Path

import torch

from sat_change.models.encoder import SatelliteEncoder
from sat_change.models.head import ChangeHead, SiameseChange
from sat_change.models.pretrained import PretrainedEncoder, fetch_weights
from sat_change.paths import ROOT

DEFAULT_WEIGHTS_DIR = ROOT / "data" / "pretrained"


def default_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def load_model(checkpoint: str | Path, device: str = "cpu") -> SatelliteEncoder:
    """Load an encoder from a checkpoint written by ``sat_change.training.pretrain``.

    Only tensors and plain Python values are read (``weights_only=True``), so a downloaded checkpoint cannot run code.
    """
    payload = torch.load(checkpoint, map_location=device, weights_only=True)
    config = payload.get("config", {})
    model = SatelliteEncoder(config.get("bands", 4), config.get("width", 32), config.get("projection_dim", 128))
    model.load_state_dict(payload["model"])
    return model.to(device).eval()


def load_head_model(checkpoint: str | Path, weights_dir: str | Path, device: str = "cpu") -> SiameseChange:
    """Rebuild a model written by ``training.fit_head``: the frozen encoder, then the fitted head.

    A ``pretrained`` checkpoint fetches (and hash-checks) the public SSL4EO-S12 weights; a ``random`` one carries its own
    encoder. Only tensors and plain values are read (``weights_only=True``).
    """
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if payload["encoder"]["variant"] == "pretrained":
        encoder = PretrainedEncoder(fetch_weights(weights_dir))
    else:
        encoder = PretrainedEncoder(None)
        encoder.load_state_dict(payload["encoder_state"])
    head = ChangeHead(width=payload["config"]["width"])
    head.load_state_dict(payload["head"])
    model = SiameseChange(encoder, head).to(device).eval()
    model.default_threshold = payload.get("threshold")  # set by export-head; None for a raw fit-head checkpoint
    return model


def load_detector(checkpoint: str | Path, weights_dir: str | Path = DEFAULT_WEIGHTS_DIR, device: str = "cpu"):
    """Load whichever kind of checkpoint this is: a self-supervised encoder or a frozen-encoder change head."""
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if "head" in payload:
        return load_head_model(checkpoint, weights_dir, device)
    return load_model(checkpoint, device)
