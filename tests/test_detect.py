"""Change detection on one pair, with a small untrained checkpoint (the pipeline, not the accuracy)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from sat_change.detect import Detection, changed_points, display_rgb, evaluate_against, geotiff_bytes, run_detection  # noqa: E402
from sat_change.models.checkpoint import load_model
from sat_change.models.encoder import SatelliteEncoder  # noqa: E402

SIZE = 40


@pytest.fixture
def checkpoint(tmp_path):
    """A tiny encoder saved in the same format ``sat_change.training.pretrain`` writes."""
    torch.manual_seed(0)
    config = {"bands": 4, "width": 8, "projection_dim": 16}
    model = SatelliteEncoder(config["bands"], config["width"], config["projection_dim"])
    path = tmp_path / "best.pt"
    torch.save({"model": model.state_dict(), "config": config}, path)
    return path


@pytest.fixture
def pair(tmp_path):
    rng = np.random.default_rng(0)
    before = rng.random((4, SIZE, SIZE), dtype=np.float32)
    after = before.copy()
    after[:, 10:20, 10:20] = rng.random((4, 10, 10), dtype=np.float32)  # a changed square
    np.save(tmp_path / "before.npy", before)
    np.save(tmp_path / "after.npy", after)
    truth = np.zeros((SIZE, SIZE), dtype=bool)
    truth[10:20, 10:20] = True
    return tmp_path / "before.npy", tmp_path / "after.npy", truth


def test_run_detection_returns_score_mask_and_threshold(checkpoint, pair):
    before, after, _ = pair
    result = run_detection(load_model(checkpoint), before, after, tile_size=32, overlap=8)
    assert isinstance(result, Detection)
    assert result.score.shape == (SIZE, SIZE) and result.mask.shape == (SIZE, SIZE)
    assert set(np.unique(result.mask)) <= {0, 1}
    assert np.isfinite(result.threshold)
    assert 0.0 <= result.changed_fraction <= 1.0
    assert result.summary() == {"threshold": result.threshold, "changed_fraction": result.changed_fraction}


def test_fixed_threshold_is_used_as_given(checkpoint, pair):
    before, after, _ = pair
    model = load_model(checkpoint)
    # Cosine distance is never negative, so threshold 0 marks everything and a threshold above 2 marks nothing.
    assert run_detection(model, before, after, tile_size=32, overlap=8, threshold=0.0).mask.all()
    assert not run_detection(model, before, after, tile_size=32, overlap=8, threshold=2.5).mask.any()


def test_evaluate_against_reports_metrics_and_rejects_wrong_shape(checkpoint, pair):
    before, after, truth = pair
    result = run_detection(load_model(checkpoint), before, after, tile_size=32, overlap=8)
    metrics = evaluate_against(result, truth)
    assert {"iou", "f1", "precision", "recall", "accuracy", "auroc"} <= set(metrics)
    assert all(0.0 <= metrics[k] <= 1.0 for k in ("iou", "f1", "precision", "recall", "auroc"))
    with pytest.raises(ValueError, match="does not match"):
        evaluate_against(result, truth[:5])


def test_display_rgb_is_unit_range_and_hwc():
    rgb = display_rgb(np.random.default_rng(1).random((4, SIZE, SIZE)) * 1000)  # any scale is stretched to [0, 1]
    assert rgb.shape == (SIZE, SIZE, 3)
    assert rgb.min() >= 0.0 and rgb.max() <= 1.0


def test_no_georeferencing_means_no_geotiff_and_no_map():
    assert geotiff_bytes(np.zeros((4, 4), np.float32), {}) is None
    rasterio = pytest.importorskip("rasterio")
    from rasterio.transform import from_origin

    profile = {"crs": rasterio.crs.CRS.from_epsg(32640), "transform": from_origin(500000, 2600000, 10, 10)}
    data = geotiff_bytes(np.zeros((4, 4), np.float32), profile)
    assert data[:2] in (b"II", b"MM")  # TIFF byte-order mark


def test_map_points_are_subsampled_to_the_limit():
    pytest.importorskip("rasterio")
    from rasterio.crs import CRS
    from rasterio.transform import from_origin

    mask = np.ones((20, 20), dtype=np.uint8)
    lat, lon = changed_points(mask, from_origin(500000, 2600000, 10, 10), CRS.from_epsg(32640), max_points=50)
    assert len(lat) == len(lon) == 50
    assert np.all((lat > 20) & (lat < 30))  # northing 2600 km in UTM zone 40N is about 23.5 degrees north


# --- the frozen-encoder head and the colour-difference fallback ---------------------------------------------------

def _head_checkpoint(tmp_path, threshold=None):
    pytest.importorskip("torchvision")
    from sat_change.models.head import ChangeHead
    from sat_change.models.pretrained import PretrainedEncoder
    from sat_change.training.fit_head import TrainConfig, save_final

    torch.manual_seed(0)
    cfg = TrainConfig(steps=1, batch_size=1, crop=32, lr=1e-3, weight_decay=0.0, pos_weight=1.0, dice_weight=1.0,
                      folds=2, width=8, positive_fraction=0.5)
    encoder = PretrainedEncoder(None)
    path = tmp_path / "final.pt"
    save_final(ChangeHead(width=8), path, cfg, "random", 0, encoder)
    if threshold is not None:
        payload = torch.load(path, weights_only=True)
        payload["threshold"] = threshold
        torch.save(payload, path)
    return path


@pytest.fixture
def pair13(tmp_path):
    rng = np.random.default_rng(1)
    before = rng.uniform(500, 3000, (13, 64, 64)).astype(np.float32)
    after = before.copy()
    after[:, 10:30, 10:30] += 2000
    np.save(tmp_path / "b13.npy", before)
    np.save(tmp_path / "a13.npy", after)
    return tmp_path / "b13.npy", tmp_path / "a13.npy"


def test_load_detector_picks_the_head_loader_for_a_head_checkpoint(tmp_path):
    from sat_change.models.checkpoint import load_detector
    from sat_change.models.head import SiameseChange

    assert isinstance(load_detector(_head_checkpoint(tmp_path)), SiameseChange)


def test_a_head_detection_gives_probabilities_and_the_default_threshold(tmp_path, pair13):
    from sat_change.detect import DEFAULT_HEAD_THRESHOLD
    from sat_change.models.checkpoint import load_detector

    detection = run_detection(load_detector(_head_checkpoint(tmp_path)), *pair13)
    assert detection.score.shape == (64, 64) and 0 <= detection.score.min() <= detection.score.max() <= 1
    assert detection.threshold == DEFAULT_HEAD_THRESHOLD


def test_a_release_threshold_is_used_when_the_caller_gives_none(tmp_path, pair13):
    from sat_change.models.checkpoint import load_detector

    model = load_detector(_head_checkpoint(tmp_path, threshold=0.3))
    assert run_detection(model, *pair13).threshold == pytest.approx(0.3)
    assert run_detection(model, *pair13, threshold=0.7).threshold == pytest.approx(0.7)


def test_a_head_refuses_an_image_with_the_wrong_band_count(tmp_path, pair):
    from sat_change.models.checkpoint import load_detector

    with pytest.raises(ValueError, match="13 Sentinel-2 bands"):
        run_detection(load_detector(_head_checkpoint(tmp_path)), pair[0], pair[1])


def test_the_colour_difference_needs_no_model_and_finds_the_change(pair):
    from sat_change.detect import run_difference_detection

    detection = run_difference_detection(pair[0], pair[1])
    assert detection.score.shape == (SIZE, SIZE)
    assert detection.mask[10:20, 10:20].mean() > 0.8 and detection.mask[25:, 25:].mean() < 0.2
