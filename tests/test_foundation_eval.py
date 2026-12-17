"""The development and test phases of the frozen-encoder evaluation, on tiny synthetic scenes."""

import json

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from sat_change.evaluation import foundation  # noqa: E402
from sat_change.training import fit_head as fh  # noqa: E402

CFG = fh.TrainConfig(steps=2, batch_size=2, crop=32, lr=1e-3, weight_decay=1e-4, pos_weight=10.0, dice_weight=1.0,
                     folds=2, width=8, positive_fraction=0.5)
SPLITS = {"train": ["a", "b", "c"], "val": ["d"], "test": ["t"]}
CONFIG = {"name": "tiny", "seeds": [1], "head": {"width": 8}, "success_rule": {"bar": "diff_raw"}}


def _write_dataset(root):
    from sat_change.data.io import write_image

    rng = np.random.default_rng(0)
    for split, keys in SPLITS.items():
        for key in keys:
            before = rng.uniform(500, 3000, (13, 64, 96)).astype(np.float32)
            after = before.copy()
            after[:, 10:30, 20:50] += 1500  # a changed block
            write_image(root / split / key / "images" / f"{key}_20170101.npy", before)
            write_image(root / split / key / "images" / f"{key}_20180101.npy", after)
            mask = np.zeros((64, 96), np.float32)
            mask[10:30, 20:50] = 1
            write_image(root / split / key / "masks" / f"{key}.npy", mask)


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.setattr(foundation, "LEARNED", {"head_random": "random"})  # no weights download in tests
    _write_dataset(tmp_path / "data")
    config_path = tmp_path / "config.json"
    config_path.write_text(json.dumps(CONFIG))
    out = tmp_path / "out"
    fh.run_seed("random", 1, CFG, tmp_path / "data", out / "random", tmp_path / "w", _splits_file(tmp_path), "cpu")
    return tmp_path, config_path, out


def _splits_file(tmp_path):
    path = tmp_path / "splits.json"
    path.write_text(json.dumps({"splits": SPLITS}))
    return path


def test_verdict_applies_the_success_rule():
    ci = lambda low, high: {"pooled_f1_diff_ci95": [low, high]}  # noqa: E731
    assert foundation.verdict({"s1": ci(0.01, 0.1), "s2": ci(0.02, 0.2)}) == "better"
    assert foundation.verdict({"s1": ci(0.01, 0.1), "s2": ci(-0.02, 0.2)}) == "inconclusive"
    assert foundation.verdict({"s1": ci(-0.2, -0.01), "s2": ci(-0.3, -0.02)}) == "worse"


def test_dev_phase_never_needs_a_test_scene(workspace):
    tmp_path, config_path, out = workspace
    import shutil

    shutil.rmtree(tmp_path / "data" / "test")  # the dev phase must not look for it
    dev = foundation.run_dev(CONFIG, config_path, tmp_path / "data", SPLITS, out)
    assert dev["scenes"] == ["a", "b", "c", "d"]
    assert set(dev["methods"]) == {"diff_raw", "diff_shared", "head_random"}
    run = dev["methods"]["head_random"]["seed1"]
    assert len(run["loso"]["per_scene"]) == 4 and 0 <= run["ranking"]["pooled"]["auroc"] <= 1
    assert run["oracle"]["f1"] >= run["loso"]["pooled"]["f1"] - 1e-9  # the oracle is an upper bound
    assert "head_random vs diff_raw" in dev["comparisons"]


def test_the_colour_difference_finds_the_synthetic_change(workspace):
    tmp_path, config_path, out = workspace
    dev = foundation.run_dev(CONFIG, config_path, tmp_path / "data", SPLITS, out)
    assert dev["methods"]["diff_raw"]["-"]["loso"]["pooled"]["f1"] > 0.9


def test_test_phase_uses_the_development_threshold_and_is_refused_twice(workspace):
    tmp_path, config_path, out = workspace
    results, ledger = tmp_path / "results.json", tmp_path / "ledger.json"
    args = ["--config", str(config_path), "--data", str(tmp_path / "data"), "--splits", str(_splits_file(tmp_path)),
            "--runs", str(out), "--results", str(results), "--ledger", str(ledger), "--weights-dir", str(tmp_path / "w"),
            "--device", "cpu"]
    foundation.main(args + ["--split", "dev"])
    foundation.main(args + ["--split", "test"])
    report = json.loads(results.read_text())
    dev_threshold = report["dev"]["methods"]["diff_raw"]["-"]["threshold"]
    assert report["test"]["methods"]["diff_raw"]["-"]["threshold"] == dev_threshold
    assert report["test"]["scenes"] == ["t"] and len(json.loads(ledger.read_text())) == 1
    with pytest.raises(SystemExit, match="already scored"):
        foundation.main(args + ["--split", "test"])
    foundation.main(args + ["--split", "test", "--rerun-reason", "unit test"])
    assert json.loads(ledger.read_text())[-1]["rerun_reason"] == "unit test"


def test_a_changed_configuration_blocks_the_test_phase(workspace):
    tmp_path, config_path, out = workspace
    results = tmp_path / "results.json"
    args = ["--config", str(config_path), "--data", str(tmp_path / "data"), "--splits", str(_splits_file(tmp_path)),
            "--runs", str(out), "--results", str(results), "--ledger", str(tmp_path / "ledger.json"), "--device", "cpu"]
    foundation.main(args + ["--split", "dev"])
    config_path.write_text(json.dumps({**CONFIG, "head": {"width": 16}}))
    with pytest.raises(SystemExit, match="configuration changed"):
        foundation.main(args + ["--split", "test"])


def test_export_keeps_the_head_adds_the_threshold_and_refuses_a_random_encoder(workspace, tmp_path):
    from sat_change import release
    _, _, out = workspace
    final = out / "random" / "seed1" / "final.pt"
    with pytest.raises(SystemExit, match="pretrained"):
        release.export(final, tmp_path / "x.pt", 0.4, {})
    payload = torch.load(final, weights_only=True)
    payload["encoder"]["variant"] = "pretrained"  # pretend, to exercise the writer without downloading weights
    fake = tmp_path / "fake_final.pt"
    torch.save(payload, fake)
    release.export(fake, tmp_path / "release.pt", 0.37, {"seed": "seed1"})
    saved = torch.load(tmp_path / "release.pt", weights_only=True)
    assert saved["threshold"] == pytest.approx(0.37) and saved["release"] == {"seed": "seed1"}


def test_the_release_seed_comes_from_the_development_results():
    from sat_change import release

    results = {"dev": {"methods": {"head_pretrained": {
        "seed42": {"loso": {"pooled": {"f1": 0.35}}}, "seed44": {"loso": {"pooled": {"f1": 0.39}}}}}}}
    assert release.best_dev_seed(results) == "seed44"
