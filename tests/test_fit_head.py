"""Scene-grouped cross-validation of the change head, on tiny synthetic scenes and a random encoder."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from sat_change.data.io import write_image  # noqa: E402
from sat_change.training import fit_head as fh  # noqa: E402

CFG = fh.TrainConfig(steps=2, batch_size=2, crop=32, lr=1e-3, weight_decay=1e-4, pos_weight=10.0, dice_weight=1.0,
                     folds=2, width=8, positive_fraction=0.5)


def test_folds_cover_every_scene_once_and_are_deterministic():
    keys = [f"s{i}" for i in range(14)]
    folds = fh.make_folds(keys, 7, seed=42)
    assert sorted(k for f in folds for k in f) == sorted(keys) and {len(f) for f in folds} == {2}
    assert folds == fh.make_folds(list(reversed(keys)), 7, seed=42)
    assert folds != fh.make_folds(keys, 7, seed=43)


def test_folds_reject_a_bad_count():
    with pytest.raises(ValueError):
        fh.make_folds(["a", "b"], 3, seed=0)


def _write_dataset(root, splits_path):
    rng = np.random.default_rng(0)
    names = {"train": ["a", "b", "c"], "val": ["d"], "test": ["t"]}
    for split, keys in names.items():
        for key in keys:
            for date in ("20170101", "20180101"):
                write_image(root / split / key / "images" / f"{key}_{date}.npy", rng.uniform(0, 4000, (13, 64, 96)))
            mask = np.zeros((64, 96), np.float32)
            mask[10:30, 20:50] = 1
            write_image(root / split / key / "masks" / f"{key}.npy", mask)
    splits_path.write_text(json.dumps({"splits": names}))


def test_run_seed_writes_out_of_fold_scores_for_every_development_scene_and_a_loadable_final_head(tmp_path):
    _write_dataset(tmp_path / "data", tmp_path / "splits.json")
    out = tmp_path / "out"
    fh.run_seed("random", 1, CFG, tmp_path / "data", out, tmp_path / "weights", tmp_path / "splits.json", "cpu")
    oof = sorted(p.stem for p in (out / "seed1" / "oof").glob("*.npy"))
    assert oof == ["a", "b", "c", "d"]  # the test scene is never scored here
    assert np.load(out / "seed1" / "oof" / "a.npy").shape == (64, 96)
    payload = torch.load(out / "seed1" / "final.pt", weights_only=True)
    assert set(payload) == {"head", "config", "encoder", "encoder_state"}


def test_a_finished_run_is_not_repeated(tmp_path, monkeypatch):
    _write_dataset(tmp_path / "data", tmp_path / "splits.json")
    args = ("random", 1, CFG, tmp_path / "data", tmp_path / "out", tmp_path / "weights", tmp_path / "splits.json", "cpu")
    fh.run_seed(*args)
    monkeypatch.setattr(fh, "train_head", lambda *a, **k: pytest.fail("a finished run trained again"))
    fh.run_seed(*args)


def test_the_loss_falls_when_the_head_fits_a_fixed_target():
    from sat_change.training.features import SceneFeatures

    rng = np.random.default_rng(0)
    mask = np.zeros((64, 64), np.uint8)
    mask[:, 32:] = 1
    maps = [torch.from_numpy(rng.normal(size=(c, 64 // s, 64 // s)).astype(np.float16)) for c, s in zip((64, 256, 512, 1024, 2048), fh.STRIDES)]
    after = [m.clone() for m in maps]
    for m, s in zip(after, fh.STRIDES):
        m[:, :, 32 // s:] += 3  # the right half differs between dates
    scene = SceneFeatures("x", (64, 64), maps, after, mask)
    cfg = fh.TrainConfig(steps=60, batch_size=4, crop=32, lr=3e-3, weight_decay=0.0, pos_weight=1.0, dice_weight=1.0,
                         folds=2, width=8, positive_fraction=0.5)
    head = fh.train_head([scene], cfg, seed=0)
    prob = fh.predict_scene(head, scene)
    assert prob[:, 40:].mean() > prob[:, :24].mean() + 0.3
