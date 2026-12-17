"""The frozen pretrained encoder and the change head, tested with random weights so nothing is downloaded."""

from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")

from sat_change.models import pretrained  # noqa: E402
from sat_change.models.head import ChangeHead, SiameseChange  # noqa: E402

REAL_WEIGHTS = Path(__file__).resolve().parents[1] / "data" / "pretrained" / pretrained.WEIGHTS_FILE


@pytest.fixture(scope="module")
def encoder():
    return pretrained.PretrainedEncoder(None)


def test_encoder_returns_five_scales(encoder):
    feats = encoder(torch.rand(1, 13, 64, 64))
    assert [tuple(f.shape) for f in feats] == [(1, 64, 32, 32), (1, 256, 16, 16), (1, 512, 8, 8), (1, 1024, 4, 4), (1, 2048, 2, 2)]
    assert tuple(f.shape[1] for f in feats) == pretrained.FEATURE_CHANNELS


def test_encoder_is_frozen_and_stays_in_eval_mode(encoder):
    assert not any(p.requires_grad for p in encoder.parameters())
    encoder.train()
    assert not encoder.training and not any(m.training for m in encoder.modules())


def test_encoder_rejects_sizes_that_are_not_a_multiple_of_the_stride(encoder):
    with pytest.raises(ValueError, match="multiples of 32"):
        encoder(torch.rand(1, 13, 40, 64))


def test_only_the_head_is_trainable(encoder):
    model = SiameseChange(encoder)
    trainable = [n for n, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(n.startswith("head.") for n in trainable)


def test_forward_keeps_any_input_size(encoder):
    model = SiameseChange(encoder).eval()
    out = model(torch.rand(1, 13, 50, 70), torch.rand(1, 13, 50, 70))
    assert tuple(out.shape) == (1, 1, 50, 70)


def test_head_is_symmetric_in_the_two_dates(encoder):
    model = SiameseChange(encoder).eval()
    a, b = torch.rand(1, 13, 64, 64), torch.rand(1, 13, 64, 64)
    assert torch.allclose(model(a, b), model(b, a), atol=1e-5)


def test_head_trains_on_a_cached_pyramid(encoder):
    model = SiameseChange(encoder)
    fa, fb = model.pyramid(torch.rand(2, 13, 64, 64)), model.pyramid(torch.rand(2, 13, 64, 64))
    head = ChangeHead()
    loss = head(fa, fb, (64, 64)).mean()
    loss.backward()
    assert all(p.grad is not None for p in head.parameters())


def test_score_returns_probabilities_for_the_whole_scene(encoder):
    model = SiameseChange(encoder).eval()
    rng = np.random.default_rng(0)
    before, after = (rng.uniform(0, 4000, (13, 90, 100)).astype(np.float32) for _ in range(2))
    prob = model.score(before, after, tile_size=64, overlap=32)
    assert prob.shape == (90, 100) and prob.min() >= 0 and prob.max() <= 1


def test_a_file_with_the_wrong_hash_is_refused(tmp_path):
    (tmp_path / pretrained.WEIGHTS_FILE).write_bytes(b"not the real weights")
    with pytest.raises(SystemExit, match="SHA-256"):
        pretrained.fetch_weights(tmp_path)


@pytest.mark.skipif(not REAL_WEIGHTS.exists(), reason="pretrained weights not downloaded")
def test_real_weights_load_and_produce_finite_features():
    path = pretrained.fetch_weights(REAL_WEIGHTS.parent)
    encoder = pretrained.PretrainedEncoder(path)
    feats = encoder(torch.rand(1, 13, 64, 64) * 0.3)
    assert encoder.pretrained and all(torch.isfinite(f).all() for f in feats)
    assert not torch.equal(feats[-1], pretrained.PretrainedEncoder(None)(torch.rand(1, 13, 64, 64) * 0.3)[-1])
