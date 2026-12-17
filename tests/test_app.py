"""The dashboard, run through Streamlit's test harness.

The file uploaders cannot be driven by the harness, so the rendering test builds a real detection from files and
passes it to ``show_results`` directly. The empty-input checks run the whole page.
"""

from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("streamlit")
torch = pytest.importorskip("torch")
from streamlit.testing.v1 import AppTest  # noqa: E402

from sat_change.models.encoder import SatelliteEncoder  # noqa: E402

DASHBOARD = Path(__file__).resolve().parent.parent / "src" / "sat_change" / "dashboard.py"


def test_page_loads_and_reports_missing_inputs():
    at = AppTest.from_file(str(DASHBOARD), default_timeout=120).run()
    assert not at.exception
    at.button[0].click().run()
    assert not at.exception
    messages = [e.value for e in at.error]
    # With no checkpoint under outputs/ the page says so; with one, it asks for both images.
    assert any("No checkpoint" in m or "Upload both" in m for m in messages), messages


def test_results_page_renders_a_real_detection(tmp_path):
    config = {"bands": 4, "width": 8, "projection_dim": 16}
    torch.manual_seed(0)
    torch.save({"model": SatelliteEncoder(4, 8, 16).state_dict(), "config": config}, tmp_path / "best.pt")
    rng = np.random.default_rng(0)
    before = rng.random((4, 40, 40), dtype=np.float32)
    after = before.copy()
    after[:, 10:20, 10:20] = 0.9
    np.save(tmp_path / "before.npy", before)
    np.save(tmp_path / "after.npy", after)
    truth = np.zeros((40, 40), dtype=bool)
    truth[10:20, 10:20] = True
    np.save(tmp_path / "truth.npy", truth)

    script = f'''
from pathlib import Path
import numpy as np
from sat_change.dashboard import show_results
from sat_change.detect import run_detection
from sat_change.models.checkpoint import load_model

model = load_model(Path({str(tmp_path / "best.pt")!r}))
detection = run_detection(model, Path({str(tmp_path / "before.npy")!r}), Path({str(tmp_path / "after.npy")!r}), tile_size=32, overlap=8)
show_results(detection, truth=np.load(Path({str(tmp_path / "truth.npy")!r})))
'''
    at = AppTest.from_string(script, default_timeout=120).run()
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error
    labels = [m.label for m in at.metric]
    for expected in ("Threshold", "Changed area", "IOU", "F1", "AUROC"):
        assert expected in labels, labels
    assert any(s.value.startswith("Change detection complete") for s in at.success)


def test_colour_difference_needs_no_checkpoint():
    at = AppTest.from_file(str(DASHBOARD), default_timeout=120).run()
    at.sidebar.radio[0].set_value("Colour difference (no model)").run()
    at.button[0].click().run()
    assert not at.exception
    messages = [e.value for e in at.error]
    assert messages == ["Upload both a before and an after image."], messages
