"""Create an ISOLATED demo database containing a SYNTHETIC cohort that exercises every trend outcome.

    python -m scripts.seed_demo                 # writes data/demo.db and data/demo_images/ (refuses to overwrite)
    python -m scripts.seed_demo --force         # delete and rebuild the demo database

Then run the server on the demo data (it never touches data/app.db):

    Windows PowerShell:  $env:OPH_DATABASE_URL="sqlite:///./data/demo.db"; $env:OPH_STORAGE_DIR="data/demo_images"; uvicorn app.main:app --reload
    macOS / Linux:       OPH_DATABASE_URL=sqlite:///./data/demo.db OPH_STORAGE_DIR=data/demo_images uvicorn app.main:app --reload

Sign in as  demo.doctor@example.org  with password  demo-password-123  (demo database only).

WHAT THIS IS, AND IS NOT
  * Every patient, image, measurement and model score is synthetic. Patients are named "DEMO · ...", their records are
    marked "DEMO-nn", and the model is recorded as `synthetic-demo` (not the real network).
  * The images are drawings. Each one carries its intended risk score in a few centre pixels, which the demo engine
    reads back, so a patient's score follows a designed trajectory. The real model is NOT involved.
  * Trend direction comes ONLY from the recorded measurements (IOP, cup-to-disc ratio, visual acuity). The image scores here
    feed the per-visit risk tier but are not part of any trend.
  * Purpose: show and test the pipeline (visit dates, trend rules, charts, doctor review). It is not evidence that the
    trend rules are clinically valid. For that, see docs/TREND_VALIDATION.md (simulation) and use real follow-up data.
"""
from __future__ import annotations

import argparse
import io
import json
import shutil
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

try:
    from fastapi.testclient import TestClient
except ImportError:                                                     # httpx is a dev dependency
    sys.exit("scripts.seed_demo needs httpx. Run:  pip install -r requirements-dev.txt")

from app.core.config import Settings
from app.main import create_app
from app.modules.auth import service as auth_service
from app.modules.auth.models import Role
from app.modules.inference.protocol import FundusPrediction, ModelInfo

DOCTOR_EMAIL, DOCTOR_PASSWORD = "demo.doctor@example.org", "demo-password-123"
START = datetime(2024, 1, 15, tzinfo=timezone.utc)
GAP_DAYS = 90


# ---------------------------------------------------------------- synthetic image carrying its own score

def fundus_png(seed: int, risk: float, size: int = 720) -> bytes:
    rng = np.random.default_rng(seed)
    im = Image.new("RGB", (size, size), (0, 0, 0))
    d = ImageDraw.Draw(im)
    r, c = int(size * 0.48), size // 2
    d.ellipse((c - r, c - r, c + r, c + r), fill=(185, 95, 45))
    for _ in range(40):
        pts = [(c + int(rng.integers(-r, r)), c + int(rng.integers(-r, r))) for _ in range(4)]
        d.line(pts, fill=(95, 35, 20), width=int(rng.integers(3, 7)))
    arr = np.asarray(im).astype(np.float32)
    inside = arr.max(axis=2) > 0
    arr[inside] += rng.normal(0, 3, size=(int(inside.sum()), 3))
    arr = np.clip(arr, 0, 255).astype(np.uint8)
    arr[c - 4:c + 4, c - 4:c + 4] = (185, 95, int(round(20 + 200 * risk)))      # the score, in the blue channel of a centre patch
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, "PNG")
    return buf.getvalue()


class DemoEngine:
    """Stands in for the model. Reads the score a demo image carries. Interface matches the real engine."""

    def __init__(self, model_dir: Path):
        cfg = json.loads((model_dir / "inference_config.json").read_text())
        self.info = ModelInfo(tag="synthetic-demo", weights_sha256="0" * 64, meta={
            k: cfg[k] for k in ("temperature", "risk_thr_maxF1", "risk_thr_sens95", "review_confidence_cutoff", "core_classes",
                                "disease_thr_global", "disease_thr_per_class", "embedding_dim")})
        self.disease_cols = cfg["disease_cols"]
        self.disease_names: dict[str, str] = {}

    def predict_one(self, image_path) -> FundusPrediction:
        with Image.open(image_path) as im:
            w, h = im.size
            risk = (im.convert("RGB").getpixel((w // 2, h // 2))[2] - 20) / 200.0
        risk = min(max(risk, 0.005), 0.995)
        m = self.info.meta
        flagged = ["DR"] if risk >= m["risk_thr_maxF1"] else []
        probs = {c: 0.01 for c in self.disease_cols}
        for c in flagged:
            probs[c] = 0.9
        return FundusPrediction(risk_prob=risk, risk_abnormal_maxf1=risk >= m["risk_thr_maxF1"], risk_abnormal_screening=risk >= m["risk_thr_sens95"],
                                risk_confidence=1.0, needs_review=False, flagged_diseases=flagged, disease_probs=probs, crop_ok=True,
                                warnings=[], embedding=np.zeros(768, dtype=np.float32), inference_ms=1)


# ---------------------------------------------------------------- the designed cohort

def _logit(p): return float(np.log(p / (1 - p)))
def _sigmoid(x): return float(1 / (1 + np.exp(-x)))


def ramp(a, b, n):
    return [a + (b - a) * i / (n - 1) for i in range(n)] if n > 1 else [a]


def risk_path(p_start, p_end, n, rng, noise=0.30):
    """Scores that move from p_start to p_end on the logit scale, with measurement noise of `noise` logit."""
    return [_sigmoid(x + rng.normal(0, noise)) for x in ramp(_logit(p_start), _logit(p_end), n)]


def jitter(vals, sd, rng, lo=None, hi=None):
    out = [v + rng.normal(0, sd) for v in vals]
    return [min(max(v, lo if lo is not None else v), hi if hi is not None else v) for v in out]


def cohort(rng):
    """(name, mrn, expected overall direction, n_visits, per-eye series). Series are lists of length n_visits."""
    def stable(n, iop=15.0, cdr=0.30, va=1.0, p=0.06):
        return dict(iop=jitter([iop] * n, 0.7, rng), cdr=jitter([cdr] * n, 0.02, rng, 0, 1), va=[va] * n, risk=risk_path(p, p, n, rng, 0.25))

    n = 6
    people = []
    people.append(("Stable, low risk", "stable", n, {"right": stable(n), "left": stable(n, iop=14.0)}))
    people.append(("Worsening, rising IOP", "worsening", n, {
        "right": dict(iop=jitter(ramp(16, 23, n), 0.6, rng), cdr=jitter(ramp(0.50, 0.66, n), 0.015, rng, 0, 1), va=[0.8] * n, risk=risk_path(0.35, 0.72, n, rng)),
        "left": stable(n, iop=16.0, cdr=0.40, va=0.9, p=0.12)}))
    n = 5
    people.append(("Improving after treatment", "improving", n, {
        "right": dict(iop=jitter(ramp(27, 16, n), 0.6, rng), cdr=jitter([0.60] * n, 0.015, rng, 0, 1), va=[0.8] * n, risk=risk_path(0.88, 0.40, n, rng)),
        "left": dict(iop=jitter(ramp(24, 16, n), 0.6, rng), cdr=jitter([0.50] * n, 0.015, rng, 0, 1), va=[0.9] * n, risk=risk_path(0.80, 0.30, n, rng))}))
    people.append(("Mixed signals", "mixed", n, {
        "right": dict(iop=jitter(ramp(15, 21, n), 0.5, rng), cdr=jitter([0.45] * n, 0.015, rng, 0, 1), va=ramp(0.5, 0.9, n), risk=risk_path(0.70, 0.30, n, rng)),
        "left": stable(n, p=0.08)}))
    people.append(("Erratic IOP readings", "inconclusive", n, {
        "right": dict(iop=[15.0, 24.0, 14.0, 25.0, 15.0], cdr=[0.30] * n, va=[1.0] * n, risk=[0.10] * n),
        "left": stable(n, p=0.07)}))
    people.append(("Only two visits", "worsening", 2, {
        "right": dict(iop=[15.0, 19.5], cdr=[0.40, 0.40], va=[1.0, 1.0], risk=[0.15, 0.17]),
        "left": dict(iop=[14.5, 14.8], cdr=[0.35, 0.35], va=[1.0, 1.0], risk=[0.08, 0.09])}))
    n = 6
    people.append(("Stable but high risk", "stable", n, {
        "right": dict(iop=jitter([24.0] * n, 0.6, rng), cdr=jitter([0.70] * n, 0.015, rng, 0, 1), va=[0.5] * n, risk=risk_path(0.93, 0.93, n, rng, 0.2)),
        "left": stable(n, iop=16.0, cdr=0.40, va=0.9, p=0.15)}))
    people.append(("One visit only", "insufficient_data", 1, {"right": stable(1), "left": stable(1)}))
    return people


# ---------------------------------------------------------------- seeding

def seed(db_path: Path, storage: Path, force: bool) -> int:
    if db_path.exists() or storage.exists():
        if not force:
            print(f"{db_path} or {storage} already exists. Use --force to rebuild the demo database.", file=sys.stderr)
            return 1
        db_path.unlink(missing_ok=True)
        for ext in ("-wal", "-shm"):
            Path(str(db_path) + ext).unlink(missing_ok=True)
        shutil.rmtree(storage, ignore_errors=True)
    db_path.parent.mkdir(parents=True, exist_ok=True)

    settings = Settings(env="development", database_url=f"sqlite:///{db_path.as_posix()}", storage_dir=storage, secret_key="demo-" + "k" * 40)
    engine = DemoEngine(settings.model_dir)
    rng = np.random.default_rng(2024)
    app = create_app(settings, engine_loader=lambda s: engine)
    results: list[tuple[str, str, str, str]] = []
    with TestClient(app) as c:
        with app.state.session_factory() as db:
            auth_service.create_user(db, email=DOCTOR_EMAIL, password=DOCTOR_PASSWORD, full_name="Dr. Demo", role=Role.DOCTOR)
            db.commit()
        tok = c.post("/api/v1/auth/login", data={"username": DOCTOR_EMAIL, "password": DOCTOR_PASSWORD}).json()["access_token"]
        hdr = {"Authorization": f"Bearer {tok}"}
        ids: dict[str, str] = {}
        for k, (label, expected, n_vis, eyes) in enumerate(cohort(rng), start=1):
            r = c.post("/api/v1/patients", json={"full_name": f"DEMO · {label}", "date_of_birth": "1958-03-12", "sex": "unknown",
                                                 "medical_record_number": f"DEMO-{k:02d}"}, headers=hdr)
            assert r.status_code == 201, r.text
            pid = r.json()["id"]
            ids[label] = pid
            for v in range(n_vis):
                day = (START + timedelta(days=GAP_DAYS * v)).date().isoformat()
                files = {f"{eye}_image": (f"{eye}.png", fundus_png(seed=1000 * k + 10 * v + (0 if eye == "right" else 5), risk=eyes[eye]["risk"][v]), "image/png")
                         for eye in ("right", "left")}
                clinical = {}
                for eye, sfx in (("right", "od"), ("left", "os")):
                    clinical[f"iop_{sfx}"] = round(eyes[eye]["iop"][v], 1)
                    clinical[f"cdr_{sfx}"] = round(eyes[eye]["cdr"][v], 2)
                    clinical[f"va_{sfx}"] = round(eyes[eye]["va"][v], 2)
                r = c.post(f"/api/v1/patients/{pid}/screenings", files=files, data={"examined_at": day, "clinical": json.dumps(clinical)}, headers=hdr)
                assert r.status_code == 201, r.text
            t = c.get(f"/api/v1/patients/{pid}/trends", headers=hdr).json()
            results.append((f"DEMO · {label}", expected, t["direction"], t["current_tier"] or "-"))
            print(f"  seeded {label:<28} {n_vis} visit(s)")

        # guided-questions demo (adaptive intake): one patient answered the safety screen with a warning symptom, so the doctor
        # dashboard shows the urgent alert; the answers also fill part of the clinical record the risk layer reads
        k = len(ids) + 1
        r = c.post("/api/v1/patients", json={"full_name": "DEMO · Reported warning symptom", "date_of_birth": "1958-03-12", "sex": "unknown",
                                             "medical_record_number": f"DEMO-{k:02d}"}, headers=hdr)
        assert r.status_code == 201, r.text
        files = {f"{eye}_image": (f"{eye}.png", fundus_png(seed=9000 + i, risk=0.08), "image/png") for i, eye in enumerate(("right", "left"))}
        r = c.post(f"/api/v1/patients/{r.json()['id']}/screenings", files=files, data={"examined_at": START.date().isoformat()}, headers=hdr)
        assert r.status_code == 201, r.text
        sid = r.json()["id"]
        yes = {"u_flashes_curtain", "blurred_vision"}
        qs = ["u_sudden_vision_loss", "u_flashes_curtain", "u_painful_red_eye", "u_recent_injury", "diabetes", "hypertension", "blurred_vision"]
        r = c.post(f"/api/v1/screenings/{sid}/intake/answers", json={"answers": [{"question_id": q, "status": "answered", "value": q in yes} for q in qs]}, headers=hdr)
        assert r.status_code == 200 and r.json()["urgent"], r.text
        print("  seeded Reported warning symptom    1 visit(s)  (guided questions + urgent alert)")

        # a few doctor judgements so the agreement panel has something to show (also synthetic)
        def review(label, scope, judgement, comment):
            r = c.post(f"/api/v1/patients/{ids[label]}/trends/reviews", json={"scope": scope, "doctor_direction": judgement, "comment": comment}, headers=hdr)
            assert r.status_code == 201, r.text
        review("Stable, low risk", "patient", "stable", "No concerns.")
        review("Worsening, rising IOP", "patient", "worsening", "IOP trend is real; start treatment review.")
        review("Improving after treatment", "patient", "improving", "Responding to drops.")
        review("Mixed signals", "patient", "worsening", "IOP rise matters more to me than the acuity gain.")

    print("\nsystem direction vs the direction each demo patient was DESIGNED to show:")
    bad = 0
    for name, expected, got, tier in results:
        ok = "ok " if expected == got else "DIFF"
        bad += expected != got
        print(f"  [{ok}] {name:<36} designed: {expected:<18} system: {got:<18} current tier: {tier}")
    print(f"\nDemo database: {db_path}\nDemo images:   {storage}\nSign in as {DOCTOR_EMAIL} / {DOCTOR_PASSWORD}")
    return 0 if bad == 0 else 3


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=Path("data/demo.db"))
    ap.add_argument("--storage", type=Path, default=Path("data/demo_images"))
    ap.add_argument("--force", action="store_true", help="delete and rebuild an existing demo database")
    a = ap.parse_args()
    return seed(a.db, a.storage, a.force)


if __name__ == "__main__":
    sys.exit(main())
