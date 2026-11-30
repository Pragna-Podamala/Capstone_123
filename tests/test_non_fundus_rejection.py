"""Non-fundus uploads are refused (HTTP 422) before anything is stored; real fundus photos (including pale ones) are not.

Applies to the patient portal and to doctors alike: both use the same two upload endpoints.
"""
import numpy as np
from PIL import Image, ImageDraw

from tests.conftest import auth, fundus_like, make_doctor, png, register_patient, to_bytes, upload
from tests.test_screenings import counts, stored_files


def chart_png() -> bytes:
    """White page with a few coloured bars: what a screenshot / plot / poster looks like."""
    im = Image.new("RGB", (960, 540), (255, 255, 255))
    d = ImageDraw.Draw(im)
    for i, c in enumerate([(30, 80, 200), (200, 60, 60), (60, 160, 80)]):
        d.rectangle((80 + i * 250, 100 + i * 40, 240 + i * 250, 480), fill=c)
    return to_bytes(im)


def blue_logo_png() -> bytes:
    im = Image.new("RGB", (1000, 1000), (0, 0, 0))
    ImageDraw.Draw(im).ellipse((50, 50, 950, 950), fill=(30, 60, 200))
    return to_bytes(im)


def pale_fundus_png() -> bytes:
    """A pale / grey-brown retina (R/G ~1.2, B/R ~0.7): real photos like this used to be rejected as 'not red/orange'."""
    im = fundus_like(seed=5)
    a = np.asarray(im).astype(np.float32)
    inside = a.max(axis=2) > 0
    a[inside] = a[inside] * np.array([0.9, 0.97, 1.0]) + np.array([20, 55, 100])
    return to_bytes(Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)))


def test_patient_cannot_upload_a_chart_and_nothing_is_saved(client, stub):
    p = register_patient(client)
    r = upload(client, p["token"], p["patient_id"], left=chart_png())
    assert r.status_code == 422, r.text
    assert "Left eye" in r.json()["detail"] and "fundus" in r.json()["detail"] and "Nothing was saved" in r.json()["detail"]
    assert counts(client) == [0, 0, 0] and stored_files(client) == [] and stub.calls == 0     # no screening, image, prediction or file


def test_one_bad_eye_rejects_the_whole_request_so_no_half_saved_visit(client, stub):
    p = register_patient(client)
    r = upload(client, p["token"], p["patient_id"], left=png(seed=1), right=blue_logo_png())
    assert r.status_code == 422 and "Right eye" in r.json()["detail"] and "Left eye" not in r.json()["detail"]
    assert counts(client) == [0, 0, 0] and stored_files(client) == []


def test_doctor_upload_is_checked_too(client, stub):
    d, p = make_doctor(client), register_patient(client)
    r = client.post(f"/api/v1/patients/{p['patient_id']}/screenings", headers=auth(d),
                    files={"right_image": ("x.png", chart_png(), "image/png")})
    assert r.status_code == 422 and counts(client) == [0, 0, 0]


def test_all_black_frame_is_not_a_fundus_photo(client, stub):
    p = register_patient(client)
    r = upload(client, p["token"], p["patient_id"], left=to_bytes(Image.new("RGB", (900, 900), (0, 0, 0))))
    assert r.status_code == 422 and counts(client) == [0, 0, 0]


def test_pale_real_looking_fundus_is_accepted(client, stub):
    p = register_patient(client)
    r = upload(client, p["token"], p["patient_id"], left=pale_fundus_png())
    assert r.status_code == 201, r.text
    img = r.json()["images"][0]
    assert img["quality"]["status"] != "fail" and img["analysis_status"] == "completed"


def test_poor_quality_fundus_is_still_stored_and_flagged_for_retake(client, stub):
    p = register_patient(client)
    dark = to_bytes(fundus_like(size=(900, 900), brightness=0.1))           # a retina, just far too dark -> a genuine retake case
    r = upload(client, p["token"], p["patient_id"], left=dark)
    assert r.status_code == 201
    assert r.json()["images"][0]["quality"]["status"] == "fail" and counts(client) == [1, 1, 0]


def test_replace_with_non_fundus_keeps_the_existing_image(client, stub):
    p = register_patient(client)
    s = upload(client, p["token"], p["patient_id"], left=png(seed=1)).json()
    r = client.post(f"/api/v1/screenings/{s['id']}/images", headers=auth(p["token"]), data={"eye": "left"},
                    files={"image": ("x.png", chart_png(), "image/png")})
    assert r.status_code == 422 and "Nothing was saved" in r.json()["detail"]
    assert counts(client) == [1, 1, 1] and len(stored_files(client)) == 1
    again = client.get(f"/api/v1/screenings/{s['id']}", headers=auth(p["token"])).json()
    assert [i["eye"] for i in again["images"]] == ["left"]                   # the original is still the current image
