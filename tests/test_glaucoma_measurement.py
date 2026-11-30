"""Optic disc/cup measurement: pipeline wiring, authorization, optional weights, failure handling.
These use StubGlaucoma (a fake engine), NOT the real U-Nets; see test_glaucoma_model_integration.py for real weights."""
from sqlalchemy import select

from app.main import create_app
from app.modules.glaucoma.models import GlaucomaAnalysis
from app.modules.screenings.models import Prediction
from fastapi.testclient import TestClient
from tests.conftest import StubEngine, auth, login, make_doctor, make_settings, png, register_patient, upload

A = "/api/v1"


def doctor_case(c, vcdr=0.5, status="ok", reasons=()):
    d = make_doctor(c)
    c.app.state.glaucoma_engine.vcdr, c.app.state.glaucoma_engine.status, c.app.state.glaucoma_engine.reasons = vcdr, status, list(reasons)
    p = c.post(f"{A}/patients", json={"full_name": "Pat", "date_of_birth": "1960-01-01"}, headers=auth(d)).json()
    s = upload(c, d, p["id"], right=png(seed=1), left=png(seed=2)).json()
    return d, p, s


def gl(c, d, s):
    r = c.get(f"{A}/screenings/{s['id']}/glaucoma", headers=auth(d))
    assert r.status_code == 200, r.text
    return r.json()


def test_upload_measures_each_eye_and_keeps_ai_fields_separate(gclient):
    d, p, s = doctor_case(gclient, vcdr=0.62)
    j = gl(gclient, d, s)
    assert j["model_available"] is True
    for eye in ("right", "left"):
        cur = j["eyes"][eye]["current"]
        assert cur["ai_vcdr"] == 0.62 and cur["ai_quality_status"] == "ok" and cur["has_masks"]
        assert cur["doctor_review_status"] == "pending" and cur["doctor_vcdr"] is None and cur["vcdr_difference"] is None
    assert "not a diagnosis" in j["note"] and "ground truth" in j["note"]


def test_no_risk_tier_or_diagnosis_in_the_response(gclient):
    d, p, s = doctor_case(gclient, vcdr=0.9)
    txt = gclient.get(f"{A}/screenings/{s['id']}/glaucoma", headers=auth(d)).text.lower()
    for forbidden in ('"tier"', '"risk"', "glaucoma_present", "detected"):
        assert forbidden not in txt
    assert gclient.get(f"{A}/glaucoma/queue", headers=auth(d)).status_code == 404       # the risk queue is not part of this build


def test_overlay_and_masks_for_doctor(gclient):
    d, p, s = doctor_case(gclient)
    img = gl(gclient, d, s)["eyes"]["right"]["image_id"]
    o = gclient.get(f"{A}/images/{img}/glaucoma/overlay", headers=auth(d))
    assert o.status_code == 200 and o.headers["content-type"] == "image/jpeg" and o.content[:2] == b"\xff\xd8"
    m = gclient.get(f"{A}/images/{img}/glaucoma/masks", headers=auth(d))
    assert m.status_code == 200 and m.content[:4] == b"\x89PNG"


def test_all_endpoints_are_doctor_only(gclient):
    d, p, s = doctor_case(gclient)
    j = gl(gclient, d, s)
    img, aid = j["eyes"]["right"]["image_id"], j["eyes"]["right"]["current"]["id"]
    pat = register_patient(gclient, "other@clinic.org")
    pt = auth(pat["token"])
    for method, url, kw in [("get", f"/screenings/{s['id']}/glaucoma", {}), ("get", f"/images/{img}/glaucoma/overlay", {}),
                            ("get", f"/images/{img}/glaucoma/masks", {}), ("post", f"/images/{img}/glaucoma/analyze", {}),
                            ("post", f"/glaucoma/analyses/{aid}/reviews", {"json": {"decision": "agree"}}), ("get", "/glaucoma/agreement", {})]:
        assert getattr(gclient, method)(A + url, headers=pt, **kw).status_code == 403, url
        assert getattr(gclient, method)(A + url, **kw).status_code == 401, url


def test_patient_who_owns_the_screening_still_cannot_see_measurements(tmp_path, stub, gstub):
    c = TestClient(create_app(make_settings(tmp_path, patient_can_see_ai_results=True), engine_loader=lambda s: stub, glaucoma_loader=lambda s: gstub))
    with c:
        pat = register_patient(c)
        s = upload(c, pat["token"], pat["patient_id"], right=png(seed=3)).json()
        assert c.get(f"{A}/screenings/{s['id']}/glaucoma", headers=auth(pat["token"])).status_code == 403


def test_runs_without_glaucoma_weights(client_no_model, tmp_path):
    c = client_no_model
    assert c.get("/health").json()["glaucoma_model_loaded"] is False
    d = make_doctor(c)
    p = c.post(f"{A}/patients", json={"full_name": "N", "date_of_birth": "1960-01-01"}, headers=auth(d)).json()
    r = upload(c, d, p["id"], right=png(seed=4))
    assert r.status_code == 201
    j = c.get(f"{A}/screenings/{r.json()['id']}/glaucoma", headers=auth(d)).json()
    assert j["model_available"] is False and j["eyes"]["right"]["current"] is None
    img = j["eyes"]["right"]["image_id"]
    assert c.post(f"{A}/images/{img}/glaucoma/analyze", headers=auth(d)).status_code == 503
    assert c.get(f"{A}/images/{img}/glaucoma/overlay", headers=auth(d)).status_code == 404


def test_real_loader_returns_none_for_missing_or_incomplete_weights(tmp_path):
    from app.modules.glaucoma.engine import load_glaucoma_engine
    assert load_glaucoma_engine(make_settings(tmp_path)) is None
    d = tmp_path / "half"; d.mkdir(); (d / "localiser.pt").write_bytes(b"x")
    assert load_glaucoma_engine(make_settings(tmp_path, glaucoma_model_dir=d)) is None
    import pytest
    with pytest.raises(RuntimeError):
        load_glaucoma_engine(make_settings(tmp_path, glaucoma_model_dir=d, require_glaucoma_model=True))


def test_corrupt_weights_do_not_crash_startup(tmp_path):
    from app.modules.glaucoma.engine import load_glaucoma_engine
    d = tmp_path / "bad"; d.mkdir()
    for f in ("glaucoma_seg.py", "preprocess_config.json", "localiser.pt", "segmenter.pt"):
        (d / f).write_text("not a real file")
    assert load_glaucoma_engine(make_settings(tmp_path, glaucoma_model_dir=d)) is None


def test_model_error_is_stored_not_raised_and_general_result_is_unaffected(gclient):
    gclient.app.state.glaucoma_engine.fail = True
    d, p, s = doctor_case(gclient)
    j = gl(gclient, d, s)
    cur = j["eyes"]["right"]["current"]
    assert cur["ai_quality_status"] == "error" and cur["ai_vcdr"] is None and cur["reasons"]
    with gclient.app.state.session_factory() as db:
        assert db.scalars(select(Prediction)).first() is not None        # the general ConvNeXt prediction was still stored


def test_failed_status_has_no_vcdr_and_reasons(gclient):
    d, p, s = doctor_case(gclient, status="fail", reasons=["Optic disc not found: retake the photo or measure by hand."])
    cur = gl(gclient, d, s)["eyes"]["right"]["current"]
    assert cur["ai_quality_status"] == "fail" and cur["ai_vcdr"] is None and "Optic disc not found" in cur["reasons"][0] and not cur["has_masks"]


def test_storage_failure_does_not_break_upload_or_leak_files(gclient, monkeypatch):
    import app.modules.glaucoma.service as svc
    real = svc.GlaucomaAnalysis
    monkeypatch.setattr(svc, "GlaucomaAnalysis", lambda **kw: real(**{**kw, "image_id": "does-not-exist"}))   # FK violation on flush
    d, p, s = doctor_case(gclient)
    assert s["id"]
    with gclient.app.state.session_factory() as db:
        assert db.scalars(select(GlaucomaAnalysis)).first() is None
        assert db.scalars(select(Prediction)).first() is not None
    assert not list(gclient.app.state.storage.root.rglob("*glaucoma-*"))          # no orphaned mask file


def test_quality_failed_image_is_not_measured(gclient, gstub):
    from tests.conftest import fundus_like, to_bytes
    d = make_doctor(gclient)
    p = gclient.post(f"{A}/patients", json={"full_name": "Q", "date_of_birth": "1960-01-01"}, headers=auth(d)).json()
    r = upload(gclient, d, p["id"], left=to_bytes(fundus_like(size=(900, 900), brightness=0.1))).json()
    assert r["images"][0]["quality"]["status"] == "fail"
    assert gstub.calls == 0
    assert gl(gclient, d, r)["eyes"]["left"]["current"] is None
