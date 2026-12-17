"""The 13-band, train-mask OSCD path used by the pretrained-encoder experiments."""

import numpy as np
import pytest

from sat_change.data import oscd
from sat_change.data.io import write_image
from sat_change.data.scenes import development_scenes
from sat_change.models import pretrained


def _canonical(band: str) -> str:
    return "B" + band[1:].lstrip("0") if band[1:2] == "0" else band


def test_oscd_band_order_matches_the_pretrained_weights():
    assert tuple(_canonical(b) for b in oscd.ALL_BANDS) == pretrained.SSL4EO_BANDS


def test_prepare_scales_digital_numbers_and_zeroes_nan():
    image = np.full((13, 4, 4), 5000.0, np.float32)
    image[0, 0, 0] = np.nan
    out = pretrained.prepare(image)
    assert out.dtype == np.float32 and out[1, 1, 1] == pytest.approx(0.5) and out[0, 0, 0] == 0


def test_prepare_rejects_the_wrong_band_count():
    with pytest.raises(ValueError, match="13 bands"):
        pretrained.prepare(np.zeros((4, 8, 8), np.float32))


def _fake_scene(root, split, key, masks):
    for date in ("20170101", "20180101"):
        write_image(root / split / key / "images" / f"{key}_{date}.npy", np.ones((13, 8, 8), np.float32))
    if masks:
        write_image(root / split / key / "masks" / f"{key}.npy", np.zeros((8, 8), np.float32))


def test_development_scenes_are_train_plus_val_with_masks(tmp_path):
    _fake_scene(tmp_path, "train", "a", True)
    _fake_scene(tmp_path, "val", "b", True)
    _fake_scene(tmp_path, "test", "c", True)
    scenes = development_scenes(tmp_path, {"train": ["a"], "val": ["b"], "test": ["c"]})
    assert [s.key for s in scenes] == ["a", "b"] and all(s.mask is not None for s in scenes)


def test_development_scenes_refuse_a_train_scene_without_a_mask(tmp_path):
    _fake_scene(tmp_path, "train", "a", False)
    _fake_scene(tmp_path, "val", "b", True)
    with pytest.raises(ValueError, match="fetch-oscd --supervised"):
        development_scenes(tmp_path)


def test_convert_writes_train_masks_only_when_asked(tmp_path):
    rasterio = pytest.importorskip("rasterio")
    raw = tmp_path / "raw"
    images = raw / f"{oscd.PREFIX}Images" / "s1"
    for folder in ("imgs_1_rect", "imgs_2_rect"):
        (images / folder).mkdir(parents=True)
        for band in oscd.ALL_BANDS:
            with rasterio.open(images / folder / f"{band}.tif", "w", driver="GTiff", height=6, width=5, count=1, dtype="uint16") as dst:
                dst.write(np.full((1, 6, 5), 100, np.uint16))
    (images / "dates.txt").write_text("date_1: 20170101\ndate_2: 20180101\n")
    label = raw / f"{oscd.PREFIX}Train Labels" / "s1" / "cm"
    label.mkdir(parents=True)
    with rasterio.open(label / "s1-cm.tif", "w", driver="GTiff", height=6, width=5, count=1, dtype="uint8") as dst:
        dst.write(np.full((1, 6, 5), 2, np.uint8))
    splits = {"train": ["s1"], "val": [], "test": []}

    plain = oscd.convert(raw, tmp_path / "plain", splits, oscd.BANDS)
    assert "changed_fraction" not in plain[0]
    assert not list((tmp_path / "plain").glob("train/s1/masks/*"))

    supervised = oscd.convert(raw, tmp_path / "sup", splits, oscd.ALL_BANDS, train_masks=True)
    assert supervised[0]["changed_fraction"] == 1.0
    stack = np.load(next((tmp_path / "sup" / "train" / "s1" / "images").glob("*.npy")))
    assert stack.shape == (13, 6, 5)
