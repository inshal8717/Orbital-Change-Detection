"""Streamlit dashboard: upload a registered before/after pair and see the change map.

Start it from the repo root with ``python -m sat_change dashboard``. It lists every ``.pt`` checkpoint found under
``outputs/`` (train one first with ``python -m sat_change train``). The uploaded files are written to temporary
files, because the scoring code reads paths; they are deleted after each run.

All the computation is in ``sat_change.detect``. This module only lays out the page.
"""

from __future__ import annotations

import io
import json
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

import numpy as np
import streamlit as st

from sat_change.data.io import read_image
from sat_change.detect import (
    Detection,
    changed_points,
    display_rgb,
    evaluate_against,
    geotiff_bytes,
    has_geo,
    run_detection,
    run_difference_detection,
)
from sat_change.models.checkpoint import load_detector
from sat_change.paths import OUTPUTS, ROOT

IMAGE_TYPES = ["npy", "tif", "tiff"]
METHOD_MODEL = "Trained checkpoint"
METHOD_DIFFERENCE = "Colour difference (no model)"


@st.cache_resource(show_spinner=False)
def cached_model(checkpoint: str):
    return load_detector(checkpoint)


@contextmanager
def uploaded_as_file(uploaded) -> Iterator[Path]:
    """Write an upload to a temporary file for the duration of the block, then delete it."""
    suffix = Path(uploaded.name).suffix or ".npy"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as handle:
        handle.write(uploaded.getvalue())
        path = Path(handle.name)
    try:
        yield path
    finally:
        path.unlink(missing_ok=True)


def npy_bytes(arr: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, arr)
    return buffer.getvalue()


def show_evaluation(detection: Detection, truth: np.ndarray) -> None:
    metrics = evaluate_against(detection, truth)
    st.subheader("Evaluation against the mask")
    cols = st.columns(5)
    for column, name in zip(cols, ("iou", "f1", "precision", "recall", "auroc")):
        column.metric(name.upper(), f"{metrics[name]:.3f}")


def show_map(detection: Detection) -> None:
    st.subheader("Geospatial layer")
    if not has_geo(detection.profile):
        st.info("The map needs a GeoTIFF input with coordinate reference system (CRS) metadata.")
        return
    try:
        import pandas as pd

        lat, lon = changed_points(detection.mask, detection.profile["transform"], detection.profile["crs"])
        st.map(pd.DataFrame({"lat": lat, "lon": lon}), latitude="lat", longitude="lon", size=5, color="#ef4444")
    except (ImportError, ValueError, TypeError) as exc:
        st.warning(f"Could not render the map layer: {exc}")


def show_downloads(detection: Detection) -> None:
    st.download_button(
        "Download metadata (.json)", json.dumps(detection.summary(), indent=2).encode(), "change_detection.json", "application/json"
    )
    score_geo = geotiff_bytes(detection.score, detection.profile)
    st.download_button(
        "Download score (.tif)" if score_geo else "Download score (.npy)",
        score_geo or npy_bytes(detection.score),
        "change_score.tif" if score_geo else "change_score.npy",
    )
    mask_geo = geotiff_bytes(detection.mask.astype(np.float32), detection.profile)
    st.download_button(
        "Download mask (.tif)" if mask_geo else "Download mask (.npy)",
        mask_geo or npy_bytes(detection.mask),
        "change_mask.tif" if mask_geo else "change_mask.npy",
    )


def show_results(detection: Detection, truth: np.ndarray | None = None) -> None:
    """Everything the page shows after a run: summary numbers, the images, the optional evaluation, map and downloads."""
    st.success("Change detection complete.")
    cards = st.columns(4)
    cards[0].metric("Threshold", f"{detection.threshold:.4f}")
    cards[1].metric("Changed area", f"{detection.changed_fraction:.2%}")
    cards[2].metric("Image size", f"{detection.score.shape[1]} x {detection.score.shape[0]}")
    cards[3].metric("Changed pixels", f"{int(detection.mask.sum()):,}")

    if truth is not None:
        show_evaluation(detection, truth)

    import plotly.graph_objects as go

    st.subheader("Results")
    columns = st.columns(4)
    columns[0].image(display_rgb(detection.before), caption="Before")
    columns[1].image(display_rgb(detection.after), caption="After")
    heatmap = go.Figure(go.Heatmap(z=detection.score, colorscale="Turbo")).update_layout(
        height=300, margin=dict(l=0, r=0, t=20, b=0)
    )
    columns[2].plotly_chart(heatmap, use_container_width=True)
    columns[3].image((detection.mask * 255).astype(np.uint8), caption="Binary change mask")

    show_map(detection)
    show_downloads(detection)


def sidebar_inputs(checkpoints: list[Path]):
    with st.sidebar:
        st.header("Inputs")
        method = st.radio("Method", [METHOD_MODEL, METHOD_DIFFERENCE])
        checkpoint = None
        if method == METHOD_MODEL and checkpoints:
            checkpoint = st.selectbox("Model checkpoint", checkpoints, format_func=lambda p: str(p.relative_to(ROOT)))
        before = st.file_uploader("Before image", type=IMAGE_TYPES)
        after = st.file_uploader("After image", type=IMAGE_TYPES)
        truth = st.file_uploader("Ground-truth mask (optional)", type=IMAGE_TYPES)
        tile_size = int(st.number_input("Tile size", min_value=16, value=512, step=16))
        overlap = int(st.number_input("Tile overlap", min_value=0, value=32, step=8))
        threshold = st.number_input("Threshold (0 = Otsu)", min_value=0.0, value=0.0, step=0.01)
        run = st.button("Run detection", type="primary", use_container_width=True)
    fixed = None if threshold == 0 else float(threshold)
    return method, checkpoint, before, after, truth, tile_size, overlap, fixed, run


def main() -> None:
    st.set_page_config(page_title="Satellite Change Detection", page_icon=":satellite:", layout="wide")
    st.title("Satellite Change Detection")
    st.caption("Change detection for registered before/after imagery: a trained model, or a plain colour difference.")

    checkpoints = sorted(OUTPUTS.glob("**/*.pt"))
    method, checkpoint, before_up, after_up, truth_up, tile_size, overlap, fixed, run = sidebar_inputs(checkpoints)

    if not run:
        st.info("Choose a method and upload a registered before/after pair to begin.")
        return
    if method == METHOD_MODEL and checkpoint is None:
        st.error("No checkpoint was found under outputs/. Train a model first: python -m sat_change train --help")
        return
    if before_up is None or after_up is None:
        st.error("Upload both a before and an after image.")
        return

    try:
        with uploaded_as_file(before_up) as before_path, uploaded_as_file(after_up) as after_path:
            with st.spinner("Running change detection..."):
                if method == METHOD_DIFFERENCE:
                    detection = run_difference_detection(before_path, after_path, threshold=fixed)
                else:
                    detection = run_detection(
                        cached_model(str(checkpoint)), before_path, after_path,
                        tile_size=tile_size, overlap=overlap, threshold=fixed,
                    )
            truth = None
            if truth_up is not None:
                with uploaded_as_file(truth_up) as truth_path:
                    truth = read_image(truth_path)[0][0] > 0.5
    except ValueError as exc:
        st.error(str(exc))
        return

    if truth is not None and truth.shape != detection.mask.shape:
        st.error(f"Mask shape {truth.shape} does not match the image {detection.mask.shape}.")
        return
    show_results(detection, truth)


if __name__ == "__main__":
    main()
