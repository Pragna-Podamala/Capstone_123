"""AI-versus-doctor measurement handling. Contract (see app/modules/glaucoma/service.py):
ai_vcdr is immutable; doctor_vcdr is the doctor's own number on the newest review; neither is ground truth."""
import pytest
from sqlalchemy import select

from app.core.audit import AuditLog
from app.modules.glaucoma.models import GlaucomaAnalysis, GlaucomaReview
from tests.test_glaucoma_measurement import A, auth, doctor_case, gl


def setup(c, vcdr=0.70, **kw):
    d, p, s = doctor_case(c, vcdr=vcdr, **kw)
    eye = gl(c, d, s)["eyes"]["right"]
    return d, s, eye["current"]["id"], eye["image_id"]


def review(c, d, aid, **body):
    return c.post(f"{A}/glaucoma/analyses/{aid}/reviews", json=body, headers=auth(d))


def cur(c, d, s):
    return gl(c, d, s)["eyes"]["right"]["current"]


def test_agree_accepts_ai_value_and_records_status(gclient):
    d, s, aid, _ = setup(gclient)
    r = review(gclient, d, aid, decision="agree", comment="outline looks right")
    assert r.status_code == 201 and r.json()["decision"] == "agree" and r.json()["doctor_vcdr"] is None
    c = cur(gclient, d, s)
    assert c["doctor_review_status"] == "agreed" and c["ai_vcdr"] == 0.70 and c["doctor_vcdr"] is None


def test_disagree_requires_and_stores_doctor_value_and_keeps_ai_value(gclient):
    d, s, aid, _ = setup(gclient)
    assert review(gclient, d, aid, decision="disagree").status_code == 422            # a correction needs a number
    r = review(gclient, d, aid, decision="disagree", doctor_vcdr=0.40, comment="cup too large")
    assert r.status_code == 201 and r.json()["vcdr_difference"] == pytest.approx(-0.30)
    c = cur(gclient, d, s)
    assert c["doctor_review_status"] == "disagreed"
    assert c["ai_vcdr"] == 0.70 and c["doctor_vcdr"] == 0.40 and c["vcdr_difference"] == pytest.approx(-0.30)   # both kept, separate


def test_agree_may_carry_the_doctors_own_value(gclient):
    d, s, aid, _ = setup(gclient, vcdr=0.55)
    assert review(gclient, d, aid, decision="agree", doctor_vcdr=0.57).status_code == 201
    c = cur(gclient, d, s)
    assert c["doctor_review_status"] == "agreed" and c["ai_vcdr"] == 0.55 and c["doctor_vcdr"] == 0.57


def test_needs_retake_rejects_a_value_and_sets_status(gclient):
    d, s, aid, _ = setup(gclient)
    assert review(gclient, d, aid, decision="needs_retake", doctor_vcdr=0.5).status_code == 422
    assert review(gclient, d, aid, decision="needs_retake", comment="blurry").status_code == 201
    assert cur(gclient, d, s)["doctor_review_status"] == "needs_retake"


@pytest.mark.parametrize("bad", [-0.1, 1.5, "abc"])
def test_doctor_value_is_validated(gclient, bad):
    d, s, aid, _ = setup(gclient)
    assert review(gclient, d, aid, decision="disagree", doctor_vcdr=bad).status_code == 422


def test_cannot_accept_a_value_that_does_not_exist(gclient):
    d, s, aid, _ = setup(gclient, status="fail", reasons=["Optic disc not found"])
    assert review(gclient, d, aid, decision="agree").status_code == 422
    assert review(gclient, d, aid, decision="disagree", doctor_vcdr=0.6).status_code == 201     # doctor measures by hand
    c = cur(gclient, d, s)
    assert c["ai_vcdr"] is None and c["doctor_vcdr"] == 0.6 and c["ai_quality_status"] == "fail"


def test_later_review_replaces_current_state_but_history_is_kept(gclient):
    d, s, aid, _ = setup(gclient)
    review(gclient, d, aid, decision="disagree", doctor_vcdr=0.4)
    review(gclient, d, aid, decision="agree")
    c = cur(gclient, d, s)
    assert c["doctor_review_status"] == "agreed" and c["doctor_vcdr"] is None       # newest review defines the state
    assert [h["decision"] for h in c["review_history"]] == ["agree", "disagree"]
    assert c["review_history"][1]["doctor_vcdr"] == 0.4                             # the earlier correction is not lost


def test_ai_values_are_never_overwritten(gclient):
    d, s, aid, _ = setup(gclient, vcdr=0.66)
    before = cur(gclient, d, s)
    review(gclient, d, aid, decision="disagree", doctor_vcdr=0.2)
    after = cur(gclient, d, s)
    for k in ("ai_vcdr", "ai_quality_status", "reasons", "features"):
        assert after[k] == before[k]
    with gclient.app.state.session_factory() as db:
        a = db.get(GlaucomaAnalysis, aid)
        a.ai_vcdr = 0.1
        with pytest.raises(ValueError, match="never be modified"):
            db.flush()
        db.rollback()
        r = db.scalars(select(GlaucomaReview)).first()
        r.doctor_vcdr = 0.9
        with pytest.raises(ValueError, match="append-only"):
            db.flush()
        db.rollback()


def test_doctor_value_does_not_change_clinical_record_or_general_risk(gclient):
    d, s, aid, _ = setup(gclient)
    risk0 = gclient.get(f"{A}/screenings/{s['id']}/risk", headers=auth(d)).json()
    clin0 = gclient.get(f"{A}/screenings/{s['id']}/clinical", headers=auth(d)).json()
    review(gclient, d, aid, decision="disagree", doctor_vcdr=0.95)
    risk1 = gclient.get(f"{A}/screenings/{s['id']}/risk", headers=auth(d)).json()
    assert risk1["tier"] == risk0["tier"] and risk1["eyes"] == risk0["eyes"]
    assert gclient.get(f"{A}/screenings/{s['id']}/clinical", headers=auth(d)).json() == clin0


def test_clinical_record_cdr_is_shown_as_a_separate_labelled_field(gclient):
    d, s, aid, _ = setup(gclient, vcdr=0.5)
    assert gl(gclient, d, s)["eyes"]["right"]["clinical_record_cdr"] is None
    assert gclient.post(f"{A}/screenings/{s['id']}/clinical", json={"cdr_od": 0.8}, headers=auth(d)).status_code in (200, 201)
    e = gl(gclient, d, s)["eyes"]["right"]
    assert e["clinical_record_cdr"] == 0.8 and e["current"]["ai_vcdr"] == 0.5 and e["current"]["doctor_vcdr"] is None


def test_review_and_disagreement_are_audited(gclient):
    d, s, aid, _ = setup(gclient, vcdr=0.70)
    review(gclient, d, aid, decision="disagree", doctor_vcdr=0.40, comment="x")
    review(gclient, d, aid, decision="agree")
    with gclient.app.state.session_factory() as db:
        rows = list(db.scalars(select(AuditLog).where(AuditLog.action == "glaucoma.review").order_by(AuditLog.created_at)))
    assert len(rows) == 2
    first, second = rows[0].detail, rows[1].detail
    assert first["decision"] == "disagree" and first["ai_vcdr"] == 0.70 and first["doctor_vcdr"] == 0.40 and first["difference"] == pytest.approx(-0.30)
    assert first["replaces_review"] is None
    assert second["decision"] == "agree" and second["replaces_review"] == first["review_id"] and second["previous_decision"] == "disagree"


def test_agreement_summary(gclient):
    d, s, aid, _ = setup(gclient, vcdr=0.60)
    assert gclient.get(f"{A}/glaucoma/agreement", headers=auth(d)).json()["paired"] is None
    review(gclient, d, aid, decision="disagree", doctor_vcdr=0.50)
    j = gclient.get(f"{A}/glaucoma/agreement", headers=auth(d)).json()
    assert j["decisions"]["disagree"] == 1 and j["paired"]["n"] == 1
    assert j["paired"]["mean_abs_difference"] == pytest.approx(0.10) and j["paired"]["mean_signed_difference_doctor_minus_ai"] == pytest.approx(-0.10)
    assert j["pending"] == 1 and any("self-selected" in c for c in j["caveats"])      # the other eye is still pending


def test_unknown_analysis_404(gclient):
    d, *_ = setup(gclient)
    assert review(gclient, d, "nope", decision="agree").status_code == 404
