"""Inference is serialised; concurrent requests never run two forward passes at once and never corrupt state."""
import threading
import time
from types import SimpleNamespace

import numpy as np

from app.modules.glaucoma.engine import GlaucomaEngine
from tests.conftest import auth, make_doctor, png, upload
from tests.test_glaucoma_measurement import A, gl


class SlowSeg:
    """Fake seg module that records how many callers are inside predict() at once."""

    def __init__(self):
        self.inside = self.max_inside = 0
        self.guard = threading.Lock()

    def predict(self, im, models):
        with self.guard:
            self.inside += 1
            self.max_inside = max(self.max_inside, self.inside)
        time.sleep(0.05)
        with self.guard:
            self.inside -= 1
        return SimpleNamespace(status="ok", reasons=[], vcdr=0.5, disc_mask=np.ones((4, 4), np.uint8), cup_mask=np.zeros((4, 4), np.uint8),
                               features={}, box=(0, 0, 4), scale=1.0)


def test_engine_serialises_model_calls_across_threads(tmp_path):
    cfg = tmp_path / "preprocess_config.json"; cfg.write_text("{}")
    seg = SlowSeg()
    eng = GlaucomaEngine(seg, SimpleNamespace(tag="t", weights_sha256={"localiser.pt": "a", "segmenter.pt": "b"}), cfg)
    img = tmp_path / "x.png"; img.write_bytes(png(seed=1))
    errs = []

    def work():
        try:
            eng.analyse(img)
        except Exception as e:      # pragma: no cover
            errs.append(e)

    ts = [threading.Thread(target=work) for _ in range(8)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errs and seg.max_inside == 1


def test_parallel_uploads_each_get_exactly_one_current_measurement(gclient, gstub):
    d = make_doctor(gclient)
    pids = [gclient.post(f"{A}/patients", json={"full_name": f"P{i}", "date_of_birth": "1960-01-01"}, headers=auth(d)).json()["id"] for i in range(4)]
    out, errs = {}, []

    def work(pid, seed):
        try:
            out[pid] = upload(gclient, d, pid, right=png(seed=seed)).json()
        except Exception as e:      # pragma: no cover
            errs.append(e)

    ts = [threading.Thread(target=work, args=(pid, i + 1)) for i, pid in enumerate(pids)]
    [t.start() for t in ts]; [t.join() for t in ts]
    assert not errs and len(out) == 4
    for s in out.values():
        c = gl(gclient, d, s)["eyes"]["right"]["current"]
        assert c is not None and c["ai_quality_status"] == "ok"
    assert gstub.calls == 4
