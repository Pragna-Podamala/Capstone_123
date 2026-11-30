"""REAL-weights test. Skipped automatically unless torch is installed AND models/glaucoma_unet_v1/{localiser,segmenter}.pt exist.
It checks that the shipped weights load, match export_manifest.json, and run end-to-end on a synthetic image. It does NOT measure
accuracy (no real labelled fundus photos are available to the test-suite)."""
import json
import threading
from pathlib import Path

import pytest

MODEL_DIR = Path(__file__).resolve().parents[1] / "models" / "glaucoma_unet_v1"
try:
    import torch  # noqa: F401
except Exception as e:          # not installed, or a broken/partial install
    pytest.skip(f"torch unavailable: {type(e).__name__}", allow_module_level=True)
pytestmark = pytest.mark.skipif(not ((MODEL_DIR / "localiser.pt").exists() and (MODEL_DIR / "segmenter.pt").exists()),
                                reason="glaucoma weights not installed")

from app.modules.glaucoma.engine import load_glaucoma_engine  # noqa: E402
from tests.conftest import fundus_like, make_settings  # noqa: E402


@pytest.fixture(scope="module")
def engine(tmp_path_factory):
    e = load_glaucoma_engine(make_settings(tmp_path_factory.mktemp("g"), glaucoma_model_dir=MODEL_DIR, require_glaucoma_model=True))
    assert e is not None
    return e


def test_weights_match_manifest_and_load(engine):
    mf = json.loads((MODEL_DIR / "export_manifest.json").read_text())
    assert set(mf["weights_sha256"]) == {"localiser.pt", "segmenter.pt"}
    assert engine.info.tag == "glaucoma_unet_v1" and len(engine.info.weights_sha256) == 64


def test_tampered_weights_are_refused(tmp_path):
    import shutil
    d = tmp_path / "m"; shutil.copytree(MODEL_DIR, d)
    with open(d / "segmenter.pt", "ab") as f:
        f.write(b"x")
    assert load_glaucoma_engine(make_settings(tmp_path, glaucoma_model_dir=d)) is None


def test_runs_on_synthetic_image_and_returns_valid_result(engine, tmp_path):
    p = tmp_path / "f.png"; fundus_like(size=(1200, 1000), seed=5).save(p)
    res, ms = engine.analyse(p)
    assert res.status in {"ok", "review", "fail"} and ms >= 0
    assert (res.vcdr is None) == (res.status == "fail")
    if res.vcdr is not None:
        assert 0.0 <= res.vcdr <= 1.0 and res.disc_mask.shape == res.cup_mask.shape


def test_two_threads_with_real_model(engine, tmp_path):
    p = tmp_path / "f.png"; fundus_like(size=(1000, 1000), seed=6).save(p)
    out, errs = [], []

    def w():
        try:
            out.append(engine.analyse(p)[0].status)
        except Exception as e:
            errs.append(e)
    ts = [threading.Thread(target=w) for _ in range(2)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errs and len(out) == 2 and out[0] == out[1]       # deterministic, no interference
