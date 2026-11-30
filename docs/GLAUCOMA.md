# Optic disc/cup measurement (optional module)

**What it is:** automated optic disc and cup segmentation with an automatic vertical cup-to-disc ratio (VCDR), a reliability status, and a
doctor review that keeps the AI value and the doctor's value separate.

**What it is not:** a glaucoma detector, classifier, risk score or diagnosis. It never says glaucoma is present or absent. It has not been
clinically validated. Glaucoma is diagnosed from a clinical examination (pressure, optic nerve appearance, visual field, often OCT), not from VCDR alone.

## Terms used precisely

| Term | In this module |
|---|---|
| Anatomical measurement | **Yes.** Disc and cup outlines and VCDR = cup height / disc height. |
| Risk assessment | **No.** The draft's risk tier was not integrated. The existing OphthaScreen risk assessment is unchanged. |
| Classification / detection / diagnosis | **No.** |

## Data and AI-versus-doctor semantics

| Field | Meaning | Where |
|---|---|---|
| `ai_vcdr` | Automatic VCDR. Written once, never modified (enforced in code and tested). `null` if not measurable. | `glaucoma_analyses` |
| `ai_quality_status` | `ok` / `review` / `fail` (model ran; reliability heuristic) or `error` (the model crashed). Plus plain-language `reasons`. | `glaucoma_analyses` |
| `doctor_vcdr` | The doctor's own measurement on their **newest** review of that analysis. `null` if none. | `glaucoma_reviews` |
| `doctor_review_status` | `pending` (no review), `agreed`, `disagreed`, `needs_retake` = decision of the newest review. | derived |
| `clinical_record_cdr` | The cup-to-disc ratio typed on the Clinical tab. **A separate field**, shown for context; it may not be vertical and is not linked to the two values above. | `clinical_records` (existing) |

Review decisions: `agree` accepts the AI value (an own value is optional); `disagree` requires `doctor_vcdr` (the correction, the AI value is kept); `needs_retake`
takes no value. Reviews are append-only: a newer review replaces the current state and the earlier ones stay in the history. Every review is audited with the
decision, both values, their difference and the review it replaces.

**Where the doctor's value is and is not used.** It is shown beside the AI value in the case view, defines the review status, and feeds `GET /glaucoma/agreement`.
It is **not** written to the clinical record, the general risk assessment or trends; a person decides what to do with a disagreement. Doctor-entered values are
a person's estimate, not a reference standard.

## Re-analysis

- Re-running the **general** screening model (`POST /images/{id}/analyze`) no longer touches optic disc/cup measurements or their reviews.
- `POST /images/{id}/glaucoma/analyze` is a no-op when the current measurement came from the same weights and config (the model is deterministic), so reviews are never
  needlessly invalidated. A new measurement is made if the earlier one errored, the model changed, or `force=true`. The older measurement and its reviews are kept and
  shown as "earlier measurements"; only the current measurement accepts new reviews.
- Images that fail the general quality check are not measured.

## Pipeline

Locator U-Net finds the disc, a second U-Net segments disc and cup in a crop, VCDR is computed from the masks, and quality rules set `ok`/`review`/`fail`
(`models/glaucoma_unet_v1/glaucoma_seg.py`, `preprocess_config.json`). Inference is serialised with a lock. Outlines are stored as a PNG label map
beside the image and drawn as an overlay on request. Weights are verified against `export_manifest.json` at startup.

## What is verified, and what is not

| Item | Status |
|---|---|
| Integration (API, database, auth, upload, re-analysis, frontend) | Tested with a **stub** engine (see README). |
| Weight files | Structure checked against `preprocess_config.json` (two ResNet-18 U-Nets). SHA-256 recorded as received. |
| Real-weight inference | `tests/test_glaucoma_model_integration.py` runs only where torch and the weights are installed. **It has not been run in the environment where this was integrated.** |
| Training data | The scripts name the Chákṣu database (Kumar et al., *Scientific Data* 10:70, 2023, doi:10.1038/s41597-023-01943-4). Its license/terms were not verified here; check them and cite the paper. |
| Data split | Official Train/Test folders; validation taken from Train at **image level**. The data has no patient identifiers in the preparation script, so both eyes of one patient may fall on different sides of a split. |
| Quality thresholds | Set from validation predictions and then checked on the test set, so the test set is not a clean hold-out. |
| Accuracy | **Not verified.** The author's figures (e.g. a median VCDR error of 0.025) come from a `metrics.json` that was not provided and are not reproduced here. They are not reported as results. |
| External validation, sensitivity/specificity for any glaucoma label | None. |

## What would be needed to claim glaucoma detection

A defined target (e.g. referable glaucoma confirmed by examination, visual field and/or OCT); a labelled dataset with patient identifiers and a patient-level split; a decision rule fixed on
development data only; sensitivity, specificity and AUC with confidence intervals on a held-out external set, split by camera; comparison against a baseline; and clinician review of failure cases.

## Known limitations

- `DEFAULT_CONFIG` in `glaucoma_seg.py` (ResNet-34, 384/320) differs from the shipped config (ResNet-18, 192/256). Serving reads the JSON, but a retrain in GPU mode would not match the shipped weights.
- A doctor who agrees may omit their own value, so AI-versus-doctor pairs are a self-selected subset.
- Patients never see these values (all endpoints are doctor-only, regardless of `OPH_PATIENT_CAN_SEE_AI_RESULTS`).
- No blinded "doctor measures first" mode.
- Schema is created with `create_all` (no Alembic in the project). This module only adds two tables, so existing databases upgrade by simply starting the app.
