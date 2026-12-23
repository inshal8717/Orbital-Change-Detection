"""The HTTP service, run in-process with a small untrained head so nothing is downloaded."""

import io
import tempfile

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
pytest.importorskip("fastapi")
pytest.importorskip("httpx")

from fastapi.testclient import TestClient  # noqa: E402
from PIL import Image  # noqa: E402

from sat_change import api  # noqa: E402
from sat_change.api import Settings, create_app, settings_from_env  # noqa: E402

SIZE = 64


@pytest.fixture
def head_checkpoint(tmp_path):
    from sat_change.models.head import ChangeHead
    from sat_change.models.pretrained import PretrainedEncoder
    from sat_change.training.fit_head import TrainConfig, save_final

    torch.manual_seed(0)
    cfg = TrainConfig(steps=1, batch_size=1, crop=32, lr=1e-3, weight_decay=0.0, pos_weight=1.0, dice_weight=1.0,
                      folds=2, width=8, positive_fraction=0.5)
    path = tmp_path / "head.pt"
    save_final(ChangeHead(width=8), path, cfg, "random", 0, PretrainedEncoder(None))
    payload = torch.load(path, weights_only=True)
    payload["threshold"] = 0.3
    payload["release"] = {"name": "test head", "attribution": "credit to the encoder authors"}
    torch.save(payload, path)
    return path


@pytest.fixture
def make_client(head_checkpoint, monkeypatch, tmp_path):
    """Build a client with chosen settings. Temporary files go to ``tmp_path/spool`` so tests can check they are removed."""
    spool = tmp_path / "spool"
    spool.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(spool))
    clients = []

    def build(**settings):
        client = TestClient(create_app(Settings(checkpoint=head_checkpoint, **settings)))
        client.__enter__()
        clients.append(client)
        return client

    build.spool = spool
    yield build
    for client in clients:
        client.__exit__(None, None, None)


def npy(array) -> bytes:
    buffer = io.BytesIO()
    np.save(buffer, array.astype(np.float32))
    return buffer.getvalue()


def scene_pair(size=SIZE, bands=13):
    rng = np.random.default_rng(1)
    before = rng.uniform(500, 3000, (bands, size, size))
    after = before.copy()
    after[:, 10:30, 10:30] += 2000
    return npy(before), npy(after)


def post(client, before, after, headers=None, **params):
    data = {"threshold": params.pop("threshold")} if "threshold" in params else None
    files = {"before": ("before.npy", before), "after": ("after.npy", after)}
    return client.post("/detect", files=files, data=data, params=params, headers=headers)


def test_health_and_model(make_client):
    client = make_client()
    assert client.get("/health").json() == {"status": "ok"}
    info = client.get("/model").json()
    assert len(info["checkpoint_sha256"]) == 64 and info["default_threshold"] == pytest.approx(0.3)
    assert len(info["bands"]) == 13 and info["max_pixels"] == 2_000_000
    assert info["release"]["attribution"] == "credit to the encoder authors"


def test_detect_summary_uses_the_release_threshold(make_client):
    client = make_client()
    body = post(client, *scene_pair()).json()
    assert body["threshold"] == pytest.approx(0.3) and (body["height"], body["width"]) == (SIZE, SIZE)
    assert 0 <= body["changed_fraction"] <= 1 and len(body["model_sha256"]) == 64
    assert list(make_client.spool.iterdir()) == []  # no upload is left on disk


def test_detect_mask_is_a_png_of_zeros_and_255s(make_client):
    response = post(make_client(), *scene_pair(), output="mask")
    assert response.headers["content-type"] == "image/png"
    mask = np.array(Image.open(io.BytesIO(response.content)))
    assert mask.shape == (SIZE, SIZE) and set(np.unique(mask)) <= {0, 255}


def test_detect_score_is_a_probability_map(make_client):
    response = post(make_client(), *scene_pair(), output="score")
    score = np.load(io.BytesIO(response.content))
    assert score.shape == (SIZE, SIZE) and score.dtype == np.float32 and 0 <= score.min() <= score.max() <= 1


def test_a_threshold_is_used_and_checked(make_client):
    client = make_client()
    low = post(client, *scene_pair(), threshold=0.0).json()["changed_fraction"]
    high = post(client, *scene_pair(), threshold=1.0).json()["changed_fraction"]
    assert low > high
    assert post(client, *scene_pair(), threshold=1.5).status_code == 422


@pytest.mark.parametrize("before, after, message", [
    (scene_pair(bands=4)[0], scene_pair(bands=4)[1], "13 Sentinel-2 bands"),
    (scene_pair()[0], scene_pair(size=32)[1], "shapes differ"),
    (b"not an image", scene_pair()[1], "could not read"),
])
def test_bad_input_gets_a_readable_422(make_client, before, after, message):
    response = post(make_client(), before, after)
    assert response.status_code == 422 and message in response.json()["detail"]


def test_a_pickled_npy_is_refused_and_not_run(make_client):
    buffer = io.BytesIO()
    np.save(buffer, np.array([{"not": "an image"}], dtype=object), allow_pickle=True)
    response = post(make_client(), buffer.getvalue(), scene_pair()[1])
    assert response.status_code == 422


def test_a_huge_request_body_is_refused_before_it_is_read(make_client):
    client = make_client(max_upload_mb=0)
    response = client.post("/detect", content=b"x" * (2 * 2**20), headers={"content-type": "multipart/form-data"})
    assert response.status_code == 413


def test_a_file_type_other_than_npy_or_tiff_is_refused(make_client):
    files = {"before": ("before.txt", b"x"), "after": ("after.npy", scene_pair()[1])}
    assert make_client().post("/detect", files=files).status_code == 422


def test_a_scene_over_the_pixel_limit_is_refused(make_client):
    response = post(make_client(max_pixels=100), *scene_pair())
    assert response.status_code == 413 and "limit" in response.json()["detail"]
    assert list(make_client.spool.iterdir()) == []


def test_an_upload_over_the_byte_limit_is_refused_and_removed(make_client):
    response = post(make_client(max_upload_mb=0), *scene_pair())
    assert response.status_code == 413
    assert list(make_client.spool.iterdir()) == []


def test_a_second_request_while_one_is_running_gets_503(make_client, monkeypatch):
    client = make_client()
    statuses = []
    real = api.run_detection

    def slow(*args, **kwargs):
        statuses.append(post(client, *scene_pair()).status_code)  # a second request arrives mid-scoring
        return real(*args, **kwargs)

    monkeypatch.setattr(api, "run_detection", slow)
    assert post(client, *scene_pair()).status_code == 200
    assert statuses == [503]
    monkeypatch.setattr(api, "run_detection", real)
    assert post(client, *scene_pair()).status_code == 200  # the lock was released


def test_api_keys_protect_detect_and_model_but_not_health(make_client):
    client = make_client(api_keys=("alpha", "beta"))
    pair = scene_pair()
    assert client.get("/health").status_code == 200
    assert client.get("/model").status_code == 401
    assert post(client, *pair).status_code == 401
    assert post(client, *pair, headers={"X-API-Key": "wrong"}).status_code == 401
    for key in ("alpha", "beta"):
        assert post(client, *pair, headers={"X-API-Key": key}).status_code == 200
    assert client.get("/model", headers={"X-API-Key": "alpha"}).status_code == 200


def test_a_request_without_a_key_is_stopped_before_its_body_is_read(make_client):
    client = make_client(api_keys=("alpha",))
    response = client.post("/detect", content=b"x" * 10, headers={"content-type": "application/octet-stream"})
    assert response.status_code == 401  # not 422 for a missing form: the guard answered first


def test_the_rate_limit_counts_each_key_separately(make_client):
    client = make_client(api_keys=("alpha", "beta"), rate_per_minute=2)
    alpha, beta = {"X-API-Key": "alpha"}, {"X-API-Key": "beta"}
    assert [client.get("/model", headers=alpha).status_code for _ in range(3)] == [200, 200, 429]
    assert client.get("/model", headers=beta).status_code == 200
    assert client.get("/health").status_code == 200  # health is never limited


def test_a_missing_checkpoint_stops_the_service_with_a_clear_message():
    with pytest.raises(RuntimeError, match="SAT_CHECKPOINT"), TestClient(create_app(Settings())):
        pass


def test_an_encoder_checkpoint_is_not_accepted(tmp_path):
    from sat_change.models.encoder import SatelliteEncoder

    path = tmp_path / "encoder.pt"
    config = {"bands": 4, "width": 8, "projection_dim": 16}
    torch.save({"model": SatelliteEncoder(4, 8, 16).state_dict(), "config": config}, path)
    with pytest.raises(RuntimeError, match="change-head"), TestClient(create_app(Settings(checkpoint=path))):
        pass


def test_settings_are_read_from_the_environment():
    settings = settings_from_env({"SAT_CHECKPOINT": "h.pt", "SAT_API_KEYS": "a, b,", "SAT_MAX_PIXELS": "10",
                                  "SAT_THREADS": "2", "SAT_CORS_ORIGINS": "https://x.example"})
    assert settings.api_keys == ("a", "b") and settings.max_pixels == 10 and settings.threads == 2
    assert str(settings.checkpoint) == "h.pt" and settings.cors_origins == ("https://x.example",)
    assert settings_from_env({}) == Settings()
