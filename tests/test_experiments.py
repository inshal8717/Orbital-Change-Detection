"""Tests for the helper functions in the experiment, table, figure, case-study and OSCD modules.

These cover the pure logic (no network, no training): argument building, aggregation, formatting, label decoding.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("torch")

from sat_change.data import oscd  # noqa: E402
from sat_change.evaluation import experiment as evaluate  # noqa: E402
from sat_change.evaluation import tables  # noqa: E402
from sat_change.training import experiment as training  # noqa: E402


def test_run_dir_and_train_args():
    config = {"name": "baseline", "train": {"epochs": 3, "pair_weight": 0.5}}
    assert training.run_dir(config, 42, Path("runs")) == Path("runs/baseline/seed42")
    args = training.train_args(config, 42, Path("data"), Path("out"))
    assert args[:2] == ["--data", str(Path("data/train"))]
    assert args[args.index("--pair-weight") + 1] == "0.5"
    assert args[args.index("--seed") + 1] == "42"
    assert args[args.index("--device") + 1] == "cpu"


def test_across_variants_mean_and_std():
    results = {"seed1": {"a": {"b": 1.0}}, "seed2": {"a": {"b": 3.0}}}
    stat = evaluate.across_variants(results, ["a", "b"])
    assert stat == {"mean": 2.0, "std": 1.0, "n": 2}


def test_paired_needs_a_trained_method():
    assert evaluate.paired({"diff_shared": {}}, "val_threshold") == {}


def test_cell_formats_single_and_multiple_runs():
    assert tables.cell({"mean": 0.1234, "std": 0.0, "n": 1}) == "0.123"
    assert tables.cell({"mean": 0.1234, "std": 0.0049, "n": 3}) == "0.123 ± 0.005"


def test_table_alignment_row():
    text = tables.table(["Method", "F1"], [["a", "0.1"]])
    lines = text.splitlines()
    assert lines[1] == "| --- | ---: |"
    assert lines[2] == "| a | 0.1 |"


def test_oscd_read_dates(tmp_path):
    path = tmp_path / "dates.txt"
    path.write_text("date_1: 20150101\ndate_2: 20160202\n")
    assert oscd.read_dates(path) == ("20150101", "20160202")


def test_oscd_read_mask_decodes_one_and_two(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    folder = tmp_path / f"{oscd.PREFIX}X Labels" / "scene" / "cm"
    folder.mkdir(parents=True)
    label = np.array([[1, 2], [2, 1]], dtype=np.uint8)
    with rasterio.open(folder / "scene-cm.tif", "w", driver="GTiff", height=2, width=2, count=1, dtype="uint8") as dst:
        dst.write(label, 1)
    mask = oscd.read_mask(tmp_path, "scene")
    assert mask.tolist() == [[0.0, 1.0], [1.0, 0.0]]


def test_oscd_read_mask_rejects_unexpected_values(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    folder = tmp_path / f"{oscd.PREFIX}X Labels" / "scene" / "cm"
    folder.mkdir(parents=True)
    with rasterio.open(folder / "scene-cm.tif", "w", driver="GTiff", height=1, width=2, count=1, dtype="uint8") as dst:
        dst.write(np.array([[0, 2]], dtype=np.uint8), 1)
    with pytest.raises(SystemExit):
        oscd.read_mask(tmp_path, "scene")


def test_figure_helpers():
    pytest.importorskip("matplotlib")
    from sat_change.evaluation import figures

    pred = np.array([[True, True], [False, False]])
    truth = np.array([[True, False], [True, False]])
    assert figures.f1(pred, truth) == pytest.approx(0.5)
    image = figures.outcome_image(pred, truth)
    assert image.shape == (2, 2, 3)
    assert tuple(image[0, 0]) == tuple(figures.HIT)
    assert tuple(image[0, 1]) == tuple(figures.FALSE_ALARM)
    assert tuple(image[1, 0]) == tuple(figures.MISS)


def test_case_study_helpers():
    pytest.importorskip("matplotlib")
    from sat_change import case_studies

    site = {"center": [55.1, 25.2], "size_km": 6, "before": "2020-01-01/2020-03-31", "after": "2024-01-01/2024-03-31",
            "key": "demo"}
    fetch = {"cloud_max": 25, "limit": 3, "scl_mask": False}
    command = case_studies.fetch_command(site, fetch, Path("data/real"))
    assert "fetch-sentinel2" in command
    assert "--center=55.1,25.2" in command and "--no-scl" in command
    photo = np.zeros((2, 2, 3))
    mask = np.array([[True, False], [False, False]])
    marked = case_studies.overlay(photo, mask, (255, 0, 0), alpha=1.0)
    assert marked[0, 0].tolist() == [1.0, 0.0, 0.0] and marked[1, 1].tolist() == [0.0, 0.0, 0.0]
