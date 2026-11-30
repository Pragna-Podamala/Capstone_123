# Guided questions (adaptive intake)

Status: **draft, requires clinician review.** The mechanism is tested; the clinical content (wording, the urgent screen, which
image findings trigger which questions) is a design choice of this prototype and has not been validated or reviewed by a clinician.

## What it does

For one screening it answers: *which question should be asked next, of this person, right now, and why?*
It reads what is already recorded, what the person has answered, who is answering (patient or doctor) and, for doctors, what the
image model found. It returns the next screen, with a plain-language reason for each question.

## How the screen behaves

* **Safety check:** the four warning-symptom questions share one screen. "Continue" stays disabled until all four are answered.
* **Then one question at a time** (`page_size: 1` in the rules). Yes/No and multiple-choice answers **save the moment they are tapped**,
  and the server then works out what is relevant next. Number questions have a Next button (Enter works).
* **Conditional questions** appear from earlier answers (duration after "diabetes: yes", onset after a reported symptom) and
  disappear when the answer that caused them changes. A follow-up is always the very next question after its parent.
* **Both eyes together:** a doctor's measurement (visual acuity, IOP, cup-to-disc ratio) is one screen with right and left side by side.
* **Back** re-opens the previous screen with its answer so it can be changed, or kept with "Keep my answer and continue". Screens whose
  question no longer applies are skipped.
* **Progress** counts only what the person can answer, so a patient reaches 100%; the doctor-only items are reported separately.
* Answers are saved as you go: closing the window loses nothing, and reopening continues where you stopped.

### Changing an answer (Back)

| Change | What happens |
|---|---|
| A different value | Saved as a new row; the clinical record is updated and the risk assessment re-runs |
| To "Not sure" (value was given in this intake) | The value is **cleared**, so a stale answer never stays; the risk layer shows the gap again |
| To "Not sure" (value was recorded by the clinical form or a doctor) | Refused (409): the wizard never blanks a value it did not record |
| Diabetes to No or Not sure | The diabetes duration is cleared with it |
| The same value again | Ignored: no new row and no re-opened alert |

## How it fits the other layers

| Layer | Relationship |
|---|---|
| **Clinical record** | Answers to clinical questions are written into the existing `ClinicalRecord` through `risk.service.save_clinical`, the same path as the clinical form (same validation, same audit). There is no second copy of the data. |
| **Risk layer** | The risk rules read exactly the same facts as before and refresh after every answer (`trigger = intake_updated`). Intake never computes a score and never changes a tier. The urgent screen does not change the tier either. |
| **Image layer** | The stored image result can *add* a question (e.g. glaucoma-treatment history when the model flags optic-disc cupping) or *move a question up* (diabetes first when it flags diabetic retinopathy). It can never *remove* a question the risk layer scores: this is checked when the rules load and by tests. |
| **Trend layer** | Doctor-entered IOP, cup-to-disc ratio and visual acuity go through the same clinical record, so the trend module sees them. Image scores are still not trended. |

## Rules that are enforced, not just documented

* Every fact the risk layer lists as a data gap has an **always-asked** question. `diabetes_duration_years` is asked exactly when diabetes is Yes.
* A clinical question may only record a field the risk layer uses (or `previous_eye_surgery`, kept for the doctor).
* Measurements (visual acuity, IOP, cup-to-disc ratio) are doctor-only, matching `risk.service.ensure_may_enter`.
* The **urgent screen** (4 yes/no warning-symptom questions) is asked first, cannot be skipped ("not sure" is not accepted) and is never reordered by the image.
* "Not sure" and "prefer not to say" are stored as such, never imputed: the clinical field stays empty, so the risk layer still reports the gap.
* **Privacy:** when AI results are hidden from patients (`OPH_PATIENT_CAN_SEE_AI_RESULTS` off, the default), the image does not shape the patient's questions at all, because a question like "have you had laser treatment?" would reveal what the model saw. Doctors always get the image-aware plan.
* Answers are append-only with who, when, role, why the question was asked, and the SHA-256 of the rules in force.
* No free-text answers: nothing in the intake can carry unreviewed text or instructions.

## Urgent warning symptoms

A "yes" to an urgent question shows the patient a same-day-care message immediately, is audited (`intake.urgent_flag`), and appears in
the doctor dashboard until a doctor presses *Mark as seen* (stored, with an optional comment). A newer urgent answer re-opens it.
**A reported warning symptom cannot be erased by going Back:** if the patient changes a "yes" to "no", their own screen stops showing the
banner, but the doctor's alert stays open, labelled "the patient later changed this answer to No", until a doctor acknowledges it.
**This is not a triage service.** Nothing here contacts anyone: the alert exists only inside the app, and a real deployment would
need a monitored escalation path.

## API

| Method | Path | Who |
|---|---|---|
| GET | `/screenings/{id}/intake` | patient (own) / doctor: the plan |
| POST | `/screenings/{id}/intake/answers` | patient (own) / doctor: record answers, returns the new plan |
| GET | `/screenings/{id}/intake/answers` | doctor: provenance history |
| POST | `/screenings/{id}/intake/urgent/acknowledge` | doctor |
| GET | `/intake/urgent` | doctor: unacknowledged urgent cases |
| GET | `/intake/rules` | doctor: rules in force and hash |

## Files

`app/modules/intake/` : `intake_rules_v1.json` (all questions, order, boosts, triggers), `plan.py` (pure planner, validation),
`service.py` (database glue), `models.py`, `schemas.py`, `router.py`. Tests: `tests/test_intake_plan.py`, `tests/test_intake_api.py`.

## Known limits

* Not clinically reviewed. A clinician must approve the wording, the urgent screen and every image-linked trigger before any real use.
* Image-linked triggers use only the model's validated ("core") classes and are heuristic. A normal image never reduces what is asked.
* English only; no free text; no branching on age beyond what the risk rules already use.
* The alert has no outbound notification (see above).
* Tested by automated tests and a DOM smoke test, not by usability testing with real patients.
