# OphthaScreen: fundus screening with longitudinal trend analysis

FastAPI + SQLAlchemy backend around the `convnext_tiny_v1` fundus model (unmodified), with a single-file web frontend.
**Research prototype. Not a medical device, not clinically validated. See `docs/MODEL_CARD.md`.**

| Part | What it does |
|---|---|
| Screening | Patients or doctors upload left/right fundus photos; automatic quality check; ConvNeXt-Tiny prediction; Grad-CAM attention map |
| Risk tier | Low / Moderate / High per visit from image score + clinical data (`docs/RISK_ASSESSMENT.md`) |
| Doctor workflow | Prioritised worklist, case workspace, review decisions, audit log |
| **Guided questions** | Adaptive history-taking: which question next, chosen from earlier answers, the user's role and (for doctors) the image findings. Writes into the same clinical record the risk rules read; never changes a tier (`docs/INTAKE.md`) |
| **Optic disc/cup measurement (optional)** | Two U-Nets outline the optic disc and cup and report an automatic vertical cup-to-disc ratio (VCDR) with a reliability status and plain-language reasons. Doctors accept it or enter their own value; **both values are kept separately**. A measurement aid, **not** a glaucoma detector or diagnosis, and not clinically validated (`docs/GLAUCOMA.md`) |
| **Trend analysis** | Per-eye direction (improving / stable / worsening / mixed / inconclusive) across visits from recorded IOP, cup-to-disc ratio and visual acuity (not fundus images), judged against measurement noise (`docs/TREND_ANALYSIS.md`) |

## Set up from scratch

Python 3.11+ (3.12 tested). From this folder:

```bash
python -m venv .venv
source .venv/bin/activate                  # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt            # torch/timm are pinned to the versions the model was exported with
cp .env.example .env                       # Windows: copy .env.example .env
```

Edit `.env` and set a fresh secret (never reuse one that has been shared):

```bash
python -c "import secrets;print(secrets.token_urlsafe(48))"      # paste as OPH_SECRET_KEY=...
```

**Install the model weights** (they are not in this zip because of their size). Either:

```bash
python -m scripts.install_model --bundle /path/to/bundle_convnext_tiny_v1.zip    # copies model/ and verifies the SHA-256
```
or copy your existing `model_weights.pt` into `models/convnext_tiny_v1/`. The server checks its hash at startup.
Without weights the server still runs, uploads are stored as "awaiting analysis", and tests that need the real model are skipped.

**Optional: optic disc/cup measurement weights.** Copy `localiser.pt` and `segmenter.pt` (from your teammate) into `models/glaucoma_unet_v1/`.
Their SHA-256 is checked against `export_manifest.json` at startup; a mismatch disables the feature instead of loading unknown weights.
Without them everything else works unchanged (`GET /health` shows `glaucoma_model_loaded`), the case view shows "model is not installed",
and the real-weights test is skipped. The weights are git-ignored (`models/glaucoma_unet_v1/*.pt`).

**Create a doctor** (doctors cannot self-register, by design), then **run**:

```bash
python -m scripts.create_doctor --email dr@clinic.org --name "Dr. Name"
uvicorn app.main:create_app --factory --port 8000          # API docs: http://localhost:8000/docs
```

**Frontend** (second terminal; it is one static file):

```bash
python -m http.server 3000 --directory frontend            # open http://localhost:3000
```
The server URL defaults to `http://localhost:8000` and can be changed on the sign-in page. `.env.example` allows all
origins for local work; for a shared deployment set `OPH_CORS_ORIGINS=["https://your-frontend"]`.

## See the trend analysis without real follow-up data

Real longitudinal data is hard to get, so there is an **isolated, clearly synthetic** demo cohort:

```bash
python -m scripts.seed_demo                 # builds data/demo.db + data/demo_images/ (never touches data/app.db)
# PowerShell:  $env:OPH_DATABASE_URL="sqlite:///./data/demo.db"; $env:OPH_STORAGE_DIR="data/demo_images"; uvicorn app.main:create_app --factory --port 8000
# bash:        OPH_DATABASE_URL=sqlite:///./data/demo.db OPH_STORAGE_DIR=data/demo_images uvicorn app.main:create_app --factory --port 8000
```
Sign in as `demo.doctor@example.org` / `demo-password-123`. Eight "DEMO ·" patients cover every outcome (stable, worsening,
improving, mixed, inconclusive because the IOP readings jump around, two visits only, stable at High risk, one visit).
These are drawings with scripted scores, not real data, and are not evidence of anything.

## Making the trend analysis trustworthy

1. **Cite sources** for the IOP, cup-to-disc and visual-acuity thresholds (they are marked "reference value"), or replace them
   with values measured on your own repeat measurements and mark them `empirical` in `app/modules/trends/trend_rules_v1.json`.
2. **Regenerate the simulation** after any rule change: `python -m scripts.simulate_trends --out docs/TREND_VALIDATION.md`.
4. **Collect doctor judgements** in the app; `GET /trends/agreement` reports agreement and Cohen's kappa.

## Tests

```bash
pip install -r requirements-dev.txt && pytest
```
Covers auth, upload, quality, risk, dashboard/reviews, visit dates, trend rules (statistics, exclusions, roll-up, bad rules),
trend API (permissions, ordering, reviews, agreement, database upgrade), and the guided-questions planner and API (rules validation, risk-layer alignment, roles, privacy, urgent alerts), and the optic disc/cup module (pipeline, doctor-only access,
missing weights, AI-versus-doctor semantics, re-analysis preserving reviews, inference lock, upgrade of an existing database, and a check that every
existing feature behaves identically with and without it). Tests that need real weights are skipped when they are absent. The glaucoma tests use a
**stub** engine, not the real U-Nets; only `tests/test_glaucoma_model_integration.py` exercises real weights.

## Scripts

| Script | Purpose |
|---|---|
| `scripts.create_doctor` | Create a doctor account |
| `scripts.install_model` | Install and verify the model bundle |
| `scripts.check_image` | Score images outside the app (separates "app changed" from "images differ") |
| `scripts.quality_stats` | Calibrate the image-quality thresholds on your own images |
| `scripts.simulate_trends` | Monte-Carlo validation of the trend rules against known ground truth |
| `scripts.seed_demo` | Build the synthetic demo database |

## API additions for guided questions

| Endpoint | Purpose |
|---|---|
| `GET /screenings/{id}/intake` | the next questions for this person, with reasons |
| `POST /screenings/{id}/intake/answers` | record answers (answered / not sure / prefer not to say); refreshes the risk assessment |
| `GET /screenings/{id}/intake/answers` | doctor: who answered what, when, and why it was asked |
| `GET /intake/urgent`, `POST /screenings/{id}/intake/urgent/acknowledge` | doctor: urgent warning-symptom alerts |

## API additions for trends

| Endpoint | Purpose |
|---|---|
| `POST /patients/{id}/screenings` | now accepts `examined_at` (doctors only; omit for today) |
| `POST /screenings/{id}/examined-at` | correct a visit date (doctor, audited) |
| `GET /patients/{id}/trends` | per-eye and overall direction with the evidence behind each call |
| `GET /trends/rules` | thresholds, evidence status and rules hash in force |
| `POST` / `GET /patients/{id}/trends/reviews` | doctor's own judgement, stored beside the system's |
| `GET /trends/agreement` | agreement and Cohen's kappa across reviewed cases |

## API additions for optic disc/cup measurement (all doctor-only)

| Endpoint | Purpose |
|---|---|
| `GET /screenings/{id}/glaucoma` | per eye: `ai_vcdr`, `ai_quality_status`, reasons; `doctor_vcdr`, `doctor_review_status`; review history; superseded measurements; the Clinical-tab CDR as a separate labelled field |
| `GET /images/{id}/glaucoma/overlay`, `.../masks` | AI outlines drawn on the photo (JPEG) / label map (PNG); optional `analysis_id` |
| `POST /images/{id}/glaucoma/analyze` | re-measure (no-op if the model is unchanged; `?force=true` to measure again; earlier measurements and reviews are kept) |
| `POST /glaucoma/analyses/{id}/reviews` | `agree` (optional own value), `disagree` (own value required), `needs_retake` (no value); append-only |
| `GET /glaucoma/agreement` | how often doctors accept/correct, and AI-vs-doctor differences where both values exist |

## Design decisions you should know about

- **Optic disc/cup measurement is separate from risk, trends and the clinical record.** The AI VCDR and the doctor's VCDR are stored in their own
  tables, never overwrite each other, and are never written into the clinical record or used by the risk tier or trends. Neither is treated as ground truth.
  The earlier draft's separate glaucoma risk tier and worklist were deliberately **not** integrated.

- **Direction is separate from level.** A "stable" trend at High risk is not good news, and trend analysis never changes a tier.
- **Noise first.** A change smaller than the measurement-noise threshold is "stable". A series that scatters far more than that
  noise is "inconclusive", not "stable". Excluded data is listed with the reason, never dropped silently.
- **Doctors cannot self-register.** **Patients do not see raw AI output or trends by default** (`OPH_PATIENT_CAN_SEE_AI_RESULTS=false`).
- **Model integrity:** weights SHA-256 is checked at startup; every prediction stores model tag, weights hash and thresholds.
  Trend analysis uses recorded measurements only; fundus images are not part of it.
- **Upload is two-phase:** image + quality report are committed first, then the model runs, so a model failure never loses an image.
- Original uploaded bytes are stored untouched. Every PHI read/write is in `audit_log`.
- **No fake data in the real database.** Synthetic data lives only in the separate demo database.

## Limitations

- **Optic disc/cup measurement is unvalidated here.** Its training run and `metrics.json` were not provided, so no accuracy figure is claimed
  (see `docs/GLAUCOMA.md`). It measures anatomy; it does not determine whether glaucoma is present. Its quality flags are heuristics.
- **Not clinically validated.** Trend direction is change in recorded measurements (IOP, cup-to-disc ratio, visual acuity), not
  proof of progression or regression. Fundus images are deliberately excluded from trends: the image model separates normal
  from abnormal at one time point and was not trained or tested to track change.
- Trend validation is by simulation (Gaussian noise, linear change). No real longitudinal cohort has been evaluated.
- The image-quality check is an unvalidated heuristic. Calibrate it with `scripts.quality_stats`.
- All doctors see all patients (no care-team assignment). No refresh tokens, no encryption of data at rest (use disk/DB
  encryption), no virus scanning. Inference runs in-process under a lock (one worker; use a job queue to scale).
- Schema changes beyond the automatic `examined_at` upgrade need real migrations (Alembic) before production.
- Behind a proxy: set a body-size limit (e.g. nginx `client_max_body_size 60m`), TLS, and run uvicorn with `--proxy-headers`.
- Disease code names come from `models/convnext_tiny_v1/disease_names.json` if you provide it.



drabc@clinic.org# Capstone_123
