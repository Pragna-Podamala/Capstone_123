"""Existing SQLite databases keep working. Only NEW tables are added (nothing existing is altered), so create_all is sufficient;
these tests prove it on a database that has real data and no glaucoma tables."""
import pytest
import sqlalchemy as sa
from fastapi.testclient import TestClient

from app.main import create_app
from tests.conftest import StubEngine, StubGlaucoma, auth, login, make_doctor, make_settings, png, register_patient, upload

A = "/api/v1"


def test_existing_database_without_glaucoma_tables_upgrades_and_keeps_data(tmp_path):
    settings = make_settings(tmp_path)
    # 1) a database as the previous OphthaScreen release left it: real data, NO glaucoma tables
    with TestClient(create_app(settings, engine_loader=lambda s: StubEngine(), glaucoma_loader=lambda s: None)) as c:
        pat = register_patient(c)
        d = make_doctor(c)
        s = upload(c, pat["token"], pat["patient_id"], right=png(seed=1), left=png(seed=2)).json()
        c.post(f"{A}/screenings/{s['id']}/clinical", json={"iop_od": 23.0, "cdr_od": 0.6}, headers=auth(d))
        risk_before = c.get(f"{A}/screenings/{s['id']}/risk", headers=auth(d)).json()
    eng = sa.create_engine(settings.database_url)
    with eng.begin() as cx:
        cx.exec_driver_sql("DROP TABLE glaucoma_reviews")
        cx.exec_driver_sql("DROP TABLE glaucoma_analyses")
    assert not [t for t in sa.inspect(eng).get_table_names() if "glaucoma" in t]
    # 2) open it with the new code and the (stub) measurement model
    g = StubGlaucoma()
    with TestClient(create_app(settings, engine_loader=lambda s: StubEngine(), glaucoma_loader=lambda s: g)) as c:
        assert sorted(t for t in sa.inspect(sa.create_engine(settings.database_url)).get_table_names() if "glaucoma" in t) == ["glaucoma_analyses", "glaucoma_reviews"]
        d = login(c, "dr@clinic.org")
        # old data untouched
        assert c.get(f"{A}/screenings/{s['id']}", headers=auth(d)).status_code == 200
        assert c.get(f"{A}/screenings/{s['id']}/clinical", headers=auth(d)).json()["iop_od"] == 23.0
        risk_after = c.get(f"{A}/screenings/{s['id']}/risk", headers=auth(d)).json()
        assert (risk_after["tier"], risk_after["eyes"]) == (risk_before["tier"], risk_before["eyes"])
        # old screenings simply have no measurement yet; a doctor can run one and review it
        j = c.get(f"{A}/screenings/{s['id']}/glaucoma", headers=auth(d)).json()
        assert j["eyes"]["right"]["current"] is None and j["eyes"]["right"]["clinical_record_cdr"] == 0.6
        r = c.post(f"{A}/images/{j['eyes']['right']['image_id']}/glaucoma/analyze", headers=auth(d)).json()
        assert r["created"] is True
        assert c.post(f"{A}/glaucoma/analyses/{r['analysis']['id']}/reviews", json={"decision": "agree"}, headers=auth(d)).status_code == 201
    # 3) reopening again is harmless (create_all is idempotent) and data persists
    with TestClient(create_app(settings, engine_loader=lambda s: StubEngine(), glaucoma_loader=lambda s: StubGlaucoma())) as c:
        d = login(c, "dr@clinic.org")
        cur = c.get(f"{A}/screenings/{s['id']}/glaucoma", headers=auth(d)).json()["eyes"]["right"]["current"]
        assert cur["doctor_review_status"] == "agreed"


def test_no_existing_table_is_altered():
    """Guard: the measurement module adds two tables and no columns to existing ones (create_all could not apply new columns)."""
    from app.core.database import Base
    from app import db_models  # noqa: F401
    new = {"glaucoma_analyses", "glaucoma_reviews"}
    mine = {"ai_vcdr", "doctor_vcdr", "ai_quality_status", "doctor_review_status", "is_current_glaucoma"}
    assert new <= {t.name for t in Base.metadata.sorted_tables}
    for t in Base.metadata.sorted_tables:
        if t.name not in new:
            assert not ({c.name for c in t.columns} & mine), t.name


def test_draft_schema_is_detected_with_a_clear_message(tmp_path):
    settings = make_settings(tmp_path)
    eng = sa.create_engine(settings.database_url)
    with eng.begin() as cx:
        cx.exec_driver_sql("CREATE TABLE glaucoma_analyses (id VARCHAR(32) PRIMARY KEY, vcdr FLOAT, status VARCHAR(10))")
    with pytest.raises(RuntimeError, match="draft 'glaucoma_analyses'"):
        with TestClient(create_app(settings, engine_loader=lambda s: None, glaucoma_loader=lambda s: None)):
            pass
