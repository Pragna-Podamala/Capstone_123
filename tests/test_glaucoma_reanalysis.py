"""Re-running analyses must never orphan, hide or invalidate doctor reviews."""
from sqlalchemy import func, select

from app.modules.glaucoma.models import GlaucomaAnalysis, GlaucomaReview
from tests.test_glaucoma_measurement import A, auth, doctor_case, gl
from tests.test_glaucoma_review import cur, review, setup


def n_analyses(c):
    with c.app.state.session_factory() as db:
        return db.scalar(select(func.count()).select_from(GlaucomaAnalysis)), db.scalar(select(func.count()).select_from(GlaucomaReview))


def test_general_reanalysis_does_not_touch_glaucoma_analysis_or_review(gclient, gstub):
    d, s, aid, img = setup(gclient)
    review(gclient, d, aid, decision="disagree", doctor_vcdr=0.4)
    calls, counts = gstub.calls, n_analyses(gclient)
    r = gclient.post(f"{A}/images/{img}/analyze", headers=auth(d))                 # the existing "re-run general model" endpoint
    assert r.status_code == 200
    assert gstub.calls == calls and n_analyses(gclient) == counts                   # glaucoma model not even called
    c = cur(gclient, d, s)
    assert c["id"] == aid and c["doctor_review_status"] == "disagreed" and c["doctor_vcdr"] == 0.4
    assert review(gclient, d, aid, decision="agree").status_code == 201            # still reviewable (not 409)


def test_rerun_with_unchanged_model_is_a_no_op_that_keeps_reviews(gclient, gstub):
    d, s, aid, img = setup(gclient)
    review(gclient, d, aid, decision="agree")
    calls = gstub.calls
    r = gclient.post(f"{A}/images/{img}/glaucoma/analyze", headers=auth(d)).json()
    assert r["created"] is False and r["analysis"]["id"] == aid and r["analysis"]["doctor_review_status"] == "agreed"
    assert gstub.calls == calls


def test_forced_rerun_creates_new_pending_analysis_and_keeps_old_review_visible(gclient, gstub):
    d, s, aid, img = setup(gclient, vcdr=0.70)
    review(gclient, d, aid, decision="disagree", doctor_vcdr=0.45, comment="mine")
    gstub.vcdr = 0.65
    r = gclient.post(f"{A}/images/{img}/glaucoma/analyze", params={"force": True}, headers=auth(d)).json()
    assert r["created"] is True and r["analysis"]["id"] != aid
    assert r["analysis"]["ai_vcdr"] == 0.65 and r["analysis"]["doctor_review_status"] == "pending" and r["analysis"]["is_current"]
    eye = gl(gclient, d, s)["eyes"]["right"]
    assert eye["current"]["id"] == r["analysis"]["id"]
    old = eye["previous"][0]                                                         # old measurement + review retained, not orphaned
    assert old["id"] == aid and old["is_current"] is False and old["ai_vcdr"] == 0.70
    assert old["doctor_review_status"] == "disagreed" and old["doctor_vcdr"] == 0.45
    assert review(gclient, d, aid, decision="agree").status_code == 409              # superseded analysis is read-only
    assert review(gclient, d, r["analysis"]["id"], decision="agree").status_code == 201
    assert n_analyses(gclient) == (3, 2)        # left eye (1) + right eye old (1) + right eye new (1); reviews: disagree + agree, none deleted


def test_rerun_after_model_error_replaces_it(gclient, gstub):
    gstub.fail = True
    d, p, s = doctor_case(gclient)
    gstub.fail = False
    eye = gl(gclient, d, s)["eyes"]["right"]
    assert eye["current"]["ai_quality_status"] == "error"
    r = gclient.post(f"{A}/images/{eye['image_id']}/glaucoma/analyze", headers=auth(d)).json()
    assert r["created"] is True and r["analysis"]["ai_quality_status"] == "ok"


def test_only_one_current_analysis_per_image_is_enforced_by_the_database(gclient):
    import pytest
    from sqlalchemy.exc import IntegrityError
    d, s, aid, img = setup(gclient)
    with gclient.app.state.session_factory() as db:
        dup = GlaucomaAnalysis(image_id=img, is_current=True, ai_quality_status="ok", reasons=[], features={}, model_tag="x",
                               model_weights_sha256="0" * 64, config_sha256="0" * 64, ai_vcdr=0.1)
        db.add(dup)
        with pytest.raises(IntegrityError):
            db.flush()


def test_retake_gives_new_image_its_own_measurement_and_leaves_old_one(gclient, gstub):
    from tests.conftest import png
    d, s, aid, img = setup(gclient)
    review(gclient, d, aid, decision="agree")
    r = gclient.post(f"{A}/screenings/{s['id']}/images", data={"eye": "right"}, files={"image": ("r.png", png(seed=9), "image/png")}, headers=auth(d))
    assert r.status_code in (200, 201), r.text
    eye = gl(gclient, d, s)["eyes"]["right"]
    assert eye["image_id"] != img and eye["current"]["doctor_review_status"] == "pending"
    with gclient.app.state.session_factory() as db:
        old = db.get(GlaucomaAnalysis, aid)
        assert old.reviews and old.reviews[0].decision == "agree"                   # the old image's review is still stored
