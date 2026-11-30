"""Adaptive history-taking ("dynamic questions"): a PURE function (no database, no clock, no model, no randomness).

Question answered, for one screening: given what is already recorded, what the patient has said, who is asking and what the
image model found, WHICH question should be asked next, and why?

How this layer fits the rest of the system
    * Risk layer. Answers to `store: clinical` questions are written into the existing ClinicalRecord, so the risk rules
      read exactly the same facts as before. This module never computes a risk score and never changes a tier. A
      load-time check guarantees that every fact the risk layer scores or lists as a data gap has an always-asked question.
    * Image layer. The image can ADD a question (e.g. glaucoma-treatment history when the model flags optic-disc cupping)
      and can REORDER questions (diabetes first when the model flags diabetic retinopathy). It can never REMOVE a question
      the risk layer scores, so a normal-looking image cannot hide a symptom question.
    * Roles. Patients answer symptoms and history; visual acuity, IOP and cup-to-disc ratio are doctor-only, exactly as
      risk.service.ensure_may_enter enforces.
    * "Not sure" is recorded as unknown, never imputed: the clinical field stays empty, so the risk layer still reports
      the gap honestly.

Every wording, order, boost and trigger comes from intake_rules_v1.json (versioned, SHA-256 stored with each answer).
HEURISTIC / UNVALIDATED: see docs/INTAKE.md.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Mapping

from app.modules.inference.rfmid_labels import RFMID_NAMES
from app.modules.risk.assess import PATIENT_RAW_FIELDS, PER_EYE_MEASUREMENTS
from app.modules.risk.schemas import CLINICAL_FIELDS, MEASUREMENT_FIELDS

RULES_PATH = Path(__file__).with_name("intake_rules_v1.json")
EYES = ("right", "left")
EYE_LABEL = {"right": "right eye", "left": "left eye"}
STAGES = ("urgent", "core", "measurement", "contextual")
STATUSES = ("answered", "unknown", "declined")
TYPES = ("bool", "choice", "int", "float")
STORES = ("clinical", "extra")
ROLES = ("patient", "doctor")
BANDS = ("I0", "I1", "I2")
EVIDENCE = ("conventional_reference", "heuristic")
_OPS = {">", ">=", "<", "<=", "==", "!=", "true", "false", "in"}


# --------------------------------------------------------------------------- rules

class RulesError(ValueError):
    pass


class AnswerError(ValueError):
    pass


@dataclass(frozen=True)
class IntakeRules:
    data: dict
    sha256: str

    @property
    def version(self) -> str:
        return self.data["rules_version"]

    @property
    def questions(self) -> list[dict]:
        return self.data["questions"]


CONDITIONAL_RISK_FIELD = "diabetes_duration_years"     # required by the risk layer only when diabetes is Yes
RECORDED_NOT_SCORED = {"previous_eye_surgery"}         # kept in the clinical record for the doctor; the risk rules ignore it


def risk_required_fields() -> set[str]:
    """Clinical fields the risk layer ALWAYS needs (it lists each missing one as a data gap; see risk.assess._data_gaps)."""
    return set(PATIENT_RAW_FIELDS) | {f"{m}_{s}" for m in PER_EYE_MEASUREMENTS for s in ("od", "os")}


def _leaf_facts(cond: dict) -> list[str]:
    if "all" in cond:
        return [f for c in cond["all"] for f in _leaf_facts(c)]
    if "any" in cond:
        return [f for c in cond["any"] for f in _leaf_facts(c)]
    return [cond["fact"]] if "fact" in cond else []


def validate_rules(data: dict) -> None:
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise RulesError(msg)

    for key in ("rules_version", "status", "eyes", "page_size", "stages", "core_reason", "default_reason", "urgent",
                "derived_facts", "evidence_legend", "questions", "disclaimer"):
        need(key in data, f"missing top-level key {key!r}")
    need(set(data["eyes"]) == set(EYES), "eyes must map right/left")
    need(tuple(data["stages"]) == STAGES, f"stages must be exactly {STAGES}")
    need(isinstance(data["page_size"], int) and 1 <= data["page_size"] <= 10, "page_size must be an integer from 1 to 10")
    need(data["urgent"].get("advice"), "urgent.advice is required")
    qs = data["questions"]
    ids = [q.get("id") for q in qs]
    need(all(ids) and len(set(ids)) == len(ids), "question ids must be present and unique")

    derived = set(data["derived_facts"])
    for name, spec in data["derived_facts"].items():
        need(set(spec) == {"any_true"} and all(f in CLINICAL_FIELDS for f in spec["any_true"]), f"derived fact {name}: any_true must list clinical fields")
    suffixes = set(data["eyes"].values())
    clinical_names: set[str] = set()
    extra_names: set[str] = set()
    for q in qs:
        where = f"question {q['id']}"
        for k in ("text", "stage", "store", "type", "answerable_by", "priority", "evidence"):
            need(k in q, f"{where}: missing {k}")
        need(q["stage"] in STAGES, f"{where}: bad stage")
        need(q["store"] in STORES, f"{where}: bad store")
        need(q["type"] in TYPES, f"{where}: bad type")
        need(q["answerable_by"] in ROLES, f"{where}: bad answerable_by")
        need(q["evidence"] in EVIDENCE and q["evidence"] in data["evidence_legend"], f"{where}: unknown evidence label")
        need(isinstance(q["priority"], (int, float)), f"{where}: priority must be a number")
        need(bool(q.get("always")) != ("ask_when" in q), f"{where}: set exactly one of always:true or ask_when")
        if q["type"] == "choice":
            need(q.get("options") and all({"value", "label"} <= set(o) for o in q["options"]), f"{where}: choice needs options with value and label")
        if q["type"] in ("int", "float"):
            need(isinstance(q.get("min"), (int, float)) and isinstance(q.get("max"), (int, float)) and q["min"] < q["max"], f"{where}: numeric needs min < max")
        if q["stage"] == "urgent":
            need(q["type"] == "bool" and q["always"] and q["store"] == "extra" and not q.get("unknown_allowed"),
                 f"{where}: urgent questions must be always-asked yes/no extras that cannot be skipped")
        if q["store"] == "clinical":
            fld = q.get("field")
            need(isinstance(fld, str), f"{where}: clinical question needs a field")
            names = [fld.format(sfx=s) for s in suffixes] if q.get("per_eye") else [fld]
            need(bool(q.get("per_eye")) == ("{sfx}" in fld), f"{where}: per_eye must match a {{sfx}} placeholder in field")
            need(all(n in CLINICAL_FIELDS for n in names), f"{where}: field is not a clinical record field")
            for n in names:
                need(n not in clinical_names, f"{where}: field {n} is asked by two questions")
                clinical_names.add(n)
                need((n in MEASUREMENT_FIELDS) == (q["answerable_by"] == "doctor"), f"{where}: {n} must be doctor-only exactly when it is a measurement field")
        else:
            need("field" not in q, f"{where}: extra questions have no clinical field")
            extra_names.add(q["id"])
            need(q["id"] not in CLINICAL_FIELDS, f"{where}: extra question id collides with a clinical field")
    known_facts = set(CLINICAL_FIELDS) | derived | extra_names | {"age"}

    def check_cond(c: dict, where: str) -> None:
        if "all" in c or "any" in c:
            key = "all" if "all" in c else "any"
            need(isinstance(c[key], list) and c[key], f"{where}: {key} needs a non-empty list")
            for sub in c[key]:
                check_cond(sub, where)
        elif "fact" in c:
            need(c["fact"] in known_facts, f"{where}: unknown fact {c['fact']!r}")
            need(c.get("op") in _OPS, f"{where}: bad operator")
            if c["op"] not in ("true", "false"):
                need("value" in c, f"{where}: operator needs a value")
        elif "image" in c:
            need(c["image"] in ("any_eye", "this_eye"), f"{where}: image scope must be any_eye or this_eye")
            kinds = [k for k in ("flagged_any", "band_in", "needs_review") if k in c]
            need(len(kinds) == 1, f"{where}: image condition needs exactly one of flagged_any / band_in / needs_review")
            if "flagged_any" in c:
                need(c["flagged_any"] and all(x in RFMID_NAMES for x in c["flagged_any"]), f"{where}: unknown RFMiD code in flagged_any")
            if "band_in" in c:
                need(c["band_in"] and all(x in BANDS for x in c["band_in"]), f"{where}: bad image band")
        else:
            raise RulesError(f"{where}: unrecognised condition {sorted(c)}")

    by_field: dict[str, dict] = {}
    for q in qs:
        where = f"question {q['id']}"
        if "ask_when" in q:
            check_cond(q["ask_when"], where)
        for b in q.get("boost_when", []):
            check_cond(b["when"], where)
            need(isinstance(b.get("boost"), (int, float)) and b["boost"] > 0, f"{where}: boost must be > 0")
            need(b.get("evidence") in data["evidence_legend"], f"{where}: boost needs an evidence label")
            if q["stage"] == "urgent":
                raise RulesError(f"{where}: the urgent screen is never reordered")
        if q["store"] == "clinical":
            for s in (suffixes if q.get("per_eye") else [None]):
                by_field[q["field"].format(sfx=s) if s else q["field"]] = q

    # ---- alignment with the risk layer: the image and earlier answers may never hide a fact the risk rules use
    required = risk_required_fields()
    for f in sorted(required):
        need(f in by_field, f"risk layer needs {f!r} but no question records it")
        q = by_field[f]
        if q.get("always"):
            continue
        raise RulesError(f"question {q['id']} records {f}, which the risk layer lists as a data gap, so it must always be asked")
    need(CONDITIONAL_RISK_FIELD in by_field and by_field[CONDITIONAL_RISK_FIELD].get("ask_when") == {"fact": "diabetes", "op": "true"},
         f"{CONDITIONAL_RISK_FIELD} must be asked exactly when diabetes is Yes (that is when the risk layer needs it)")
    for f, q in by_field.items():
        need(f in required | {CONDITIONAL_RISK_FIELD} | RECORDED_NOT_SCORED,
             f"question {q['id']} records {f}, which the risk layer does not use; add it to the risk rules first")


def load_rules(path: Path | str | None = None) -> IntakeRules:
    raw = Path(path or RULES_PATH).read_bytes()
    data = json.loads(raw)
    validate_rules(data)
    return IntakeRules(data=data, sha256=hashlib.sha256(raw).hexdigest())


@lru_cache(maxsize=1)
def default_rules() -> IntakeRules:
    return load_rules()


# --------------------------------------------------------------------------- inputs

@dataclass(frozen=True)
class EyeCtx:
    """What the pipeline already knows about one eye's current image. The model is not re-run here."""
    assessed: bool = False
    band: str | None = None                 # I0 | I1 | I2 (from the stored risk result)
    needs_review: bool | None = None
    flagged: tuple[str, ...] = ()           # validated ("core") RFMiD codes flagged by the model


@dataclass(frozen=True)
class Answer:
    status: str                             # answered | unknown | declined
    value: Any = None


@dataclass(frozen=True)
class PlanInput:
    role: str                                               # patient | doctor
    age: int | None = None
    recorded: Mapping[str, Any] = field(default_factory=dict)            # ClinicalRecord values; None = not recorded
    answers: Mapping[tuple[str, str | None], Answer] = field(default_factory=dict)    # newest intake answer per (question, eye)
    eyes: Mapping[str, EyeCtx] = field(default_factory=dict)


# --------------------------------------------------------------------------- outputs

@dataclass
class PlanItem:
    question_id: str
    eye: str | None
    field: str | None
    stage: str
    text: str
    help: str | None
    type: str
    options: list[dict]
    unit: str | None
    min: float | None
    max: float | None
    answerable_by: str
    can_answer: bool
    state: str                              # pending | answered | unknown | declined
    value: Any
    source: str | None                      # record | intake | None
    required_by_risk: bool
    unknown_allowed: bool
    reason: str
    image_reason: str | None
    boosted: bool
    evidence: str


@dataclass
class Plan:
    rules_version: str
    rules_sha256: str
    rules_status: str
    role: str
    next: list[PlanItem]
    items: list[PlanItem]
    progress: dict
    complete: bool
    complete_for_role: bool
    awaiting_other_role: int
    urgent: dict | None
    risk_gaps: list[str]
    disclaimer: str

    def to_dict(self) -> dict:
        from dataclasses import asdict
        return json.loads(json.dumps(asdict(self), default=str))


# --------------------------------------------------------------------------- conditions

def _compare(value: Any, op: str, ref: Any = None) -> bool | None:
    if value is None:
        return None
    if op == "true":
        return value is True
    if op == "false":
        return value is False
    if op == "==":
        return value == ref
    if op == "!=":
        return value != ref
    if op == "in":
        return value in ref
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return {">": value > ref, ">=": value >= ref, "<": value < ref, "<=": value <= ref}[op]


def _tri_all(vals: list[bool | None]) -> bool | None:
    if any(v is False for v in vals):
        return False
    return None if any(v is None for v in vals) else True


def _tri_any(vals: list[bool | None]) -> bool | None:
    if any(v is True for v in vals):
        return True
    return None if any(v is None for v in vals) else False


def _image_matches(c: dict, eyes: Mapping[str, EyeCtx], eye: str | None) -> list[str]:
    """Reasons (plain text) why an image leaf condition holds; empty when it does not."""
    scope = [eye] if c["image"] == "this_eye" and eye else (list(EYES) if c["image"] == "any_eye" else [])
    out: list[str] = []
    for e in scope:
        ctx = eyes.get(e)
        if ctx is None or not ctx.assessed:
            continue
        if "flagged_any" in c:
            hit = [code for code in ctx.flagged if code in c["flagged_any"]]
            if hit:
                out.append(f"the model flagged {', '.join(RFMID_NAMES[h] for h in hit)} in the {EYE_LABEL[e]}")
        elif "band_in" in c:
            if ctx.band in c["band_in"]:
                out.append(f"the image of the {EYE_LABEL[e]} was flagged for review")
        elif c.get("needs_review") and ctx.needs_review:
            out.append(f"the model was uncertain about the {EYE_LABEL[e]} image")
    return out


def _cond(c: dict, facts: Mapping[str, Any], eyes: Mapping[str, EyeCtx], eye: str | None, why: list[str]) -> bool | None:
    if "all" in c:
        return _tri_all([_cond(s, facts, eyes, eye, why) for s in c["all"]])
    if "any" in c:
        return _tri_any([_cond(s, facts, eyes, eye, why) for s in c["any"]])
    if "image" in c:
        found = _image_matches(c, eyes, eye)
        why.extend(x for x in found if x not in why)
        return bool(found)                        # no image / not flagged is simply "no trigger", never "unknown"
    return _compare(facts.get(c["fact"]), c["op"], c.get("value"))


# --------------------------------------------------------------------------- evaluation

def _facts(rules: IntakeRules, inp: PlanInput) -> dict[str, Any]:
    facts = {k: v for k, v in inp.recorded.items() if v is not None}
    for (qid, eye), a in inp.answers.items():
        if a.status == "answered":
            facts.setdefault(qid if eye is None else f"{qid}_{eye}", a.value)
    facts["age"] = inp.age
    for name, spec in rules.data["derived_facts"].items():
        vals = [facts.get(f) for f in spec["any_true"]]
        facts[name] = True if any(v is True for v in vals) else (False if all(v is False for v in vals) else None)
    return facts


def _expand(rules: IntakeRules):
    suf = rules.data["eyes"]
    for i, q in enumerate(rules.questions):
        if q.get("per_eye"):
            for j, eye in enumerate(EYES):
                yield i, j, q, eye, q["field"].format(sfx=suf[eye])
        else:
            yield i, 0, q, None, q.get("field")


def _sentence(reasons: list[str]) -> str | None:
    return ("Asked because " + "; ".join(reasons) + ".") if reasons else None


def _page(pending: list[PlanItem], page_size: int) -> list[PlanItem]:
    """The next screen: the first `page_size` distinct QUESTIONS in order. Both eyes of a per-eye question count as one question
    and stay together (a doctor enters right and left side by side). The urgent screen is handled by the caller: always all at once."""
    page: list[PlanItem] = []
    seen: list[str] = []
    for it in pending:
        if it.question_id not in seen:
            if len(seen) == page_size:
                break
            seen.append(it.question_id)
        page.append(it)
    return page


def build_plan(inp: PlanInput, rules: IntakeRules | None = None) -> Plan:
    rules = rules or default_rules()
    d = rules.data
    if inp.role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    facts = _facts(rules, inp)
    no_eyes: dict[str, EyeCtx] = {}
    required = risk_required_fields()
    rank = {s: i for i, s in enumerate(STAGES)}
    rows: list[tuple[tuple, PlanItem]] = []

    for i, j, q, eye, fld in _expand(rules):
        # ---- is the question relevant right now?
        why: list[str] = []
        if q.get("always"):
            applicable, by_answers = True, True
        else:
            by_answers = _cond(q["ask_when"], facts, no_eyes, eye, [])
            applicable = _cond(q["ask_when"], facts, inp.eyes, eye, why) is True
        # ---- how strongly does the image move it up (never down, never out)?
        boost, boost_why = 0.0, []
        for b in q.get("boost_when", []):
            w: list[str] = []
            if _cond(b["when"], facts, inp.eyes, eye, w) is True and b["boost"] > boost:
                boost, boost_why = b["boost"], w
        if q.get("always"):
            image_why = boost_why
        else:
            image_why = [] if by_answers is True else why          # the person's own answers outrank the image as the stated reason

        # ---- what is already known?
        value, state, source = None, "pending", None
        if q["store"] == "clinical":
            rec = inp.recorded.get(fld)
            if rec is not None:
                value, state, source = rec, "answered", "record"
        else:
            a = inp.answers.get((q["id"], eye))
            if a is not None and a.status == "answered":
                value, state, source = a.value, "answered", "intake"
        if state == "pending":
            a = inp.answers.get((q["id"], eye))
            if a is not None and a.status in ("unknown", "declined"):
                state, source = a.status, "intake"
        if not applicable and state != "answered":
            continue                        # not relevant now: neither listed nor counted (an existing answer is always kept)
        reason = d["core_reason"] if q.get("always") else (q.get("because") if by_answers is True else d["default_reason"])
        if q["stage"] == "urgent":
            reason = "Asked first for your safety."
        item = PlanItem(
            question_id=q["id"], eye=eye, field=fld, stage=q["stage"], text=q["text"], help=q.get("help"), type=q["type"],
            options=list(q.get("options", [])), unit=q.get("unit"), min=q.get("min"), max=q.get("max"), answerable_by=q["answerable_by"],
            can_answer=(q["answerable_by"] == "patient") or inp.role == "doctor", state=state, value=value, source=source,
            required_by_risk=fld in required or fld == CONDITIONAL_RISK_FIELD, unknown_allowed=bool(q.get("unknown_allowed")), reason=reason or d["default_reason"],
            image_reason=_sentence(image_why), boosted=boost > 0, evidence=q["evidence"])
        rows.append(((rank[q["stage"]], q["priority"] - boost, i, j), item))

    rows.sort(key=lambda r: r[0])
    items = [it for _, it in rows]
    pending = [it for it in items if it.state == "pending"]
    mine = [it for it in pending if it.can_answer]
    urgent_pending = [it for it in mine if it.stage == "urgent"]
    nxt = urgent_pending if urgent_pending else _page(mine, d["page_size"])

    # progress counts only what THIS person can answer, so a patient can reach 100% (doctor-only items are reported separately)
    own = [it for it in items if it.can_answer]
    prog = {"answered": sum(it.state == "answered" for it in own), "unknown": sum(it.state in ("unknown", "declined") for it in own),
            "pending": len(mine), "total": len(own)}
    prog["percent"] = round(100 * (prog["answered"] + prog["unknown"]) / prog["total"]) if prog["total"] else 100

    flags = [it for it in items if it.stage == "urgent" and it.state == "answered" and it.value is True]
    urgent = ({"active": True, "advice": d["urgent"]["advice"], "evidence": d["urgent"]["evidence"],
               "flags": [{"question_id": it.question_id, "text": it.text} for it in flags]} if flags else None)

    need_now = required | ({CONDITIONAL_RISK_FIELD} if facts.get("diabetes") is True else set())
    gaps = sorted(f for f in need_now if inp.recorded.get(f) is None)
    return Plan(rules_version=rules.version, rules_sha256=rules.sha256, rules_status=d["status"], role=inp.role, next=nxt, items=items,
                progress=prog, complete=not pending, complete_for_role=not mine, awaiting_other_role=len(pending) - len(mine),
                urgent=urgent, risk_gaps=gaps, disclaimer=d["disclaimer"])


# --------------------------------------------------------------------------- answers

def find_question(rules: IntakeRules, question_id: str, eye: str | None) -> tuple[dict, str | None]:
    """-> (question, clinical field or None). Raises AnswerError for an unknown question or a wrong eye."""
    for q in rules.questions:
        if q["id"] == question_id:
            if q.get("per_eye"):
                if eye not in EYES:
                    raise AnswerError(f"{question_id}: eye must be 'right' or 'left'")
                return q, q["field"].format(sfx=rules.data["eyes"][eye])
            if eye is not None:
                raise AnswerError(f"{question_id}: this question is not per eye")
            return q, q.get("field")
    raise AnswerError(f"unknown question {question_id!r}")


def check_answer(q: dict, status: str, value: Any) -> Any:
    """Validate and normalise one answer. Returns the value to store (None for unknown / declined)."""
    if status not in STATUSES:
        raise AnswerError(f"{q['id']}: status must be one of {STATUSES}")
    if status != "answered":
        if not q.get("unknown_allowed"):
            raise AnswerError(f"{q['id']}: this question must be answered; 'not sure' and 'prefer not to say' are not accepted")
        if value is not None:
            raise AnswerError(f"{q['id']}: no value is accepted with status {status!r}")
        return None
    t = q["type"]
    if t == "bool":
        if not isinstance(value, bool):
            raise AnswerError(f"{q['id']}: answer must be true or false")
        return value
    if t == "choice":
        allowed = [o["value"] for o in q["options"]]
        if value not in allowed:
            raise AnswerError(f"{q['id']}: answer must be one of {allowed}")
        return value
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        raise AnswerError(f"{q['id']}: answer must be a number")
    if t == "int" and (isinstance(value, float) and not value.is_integer()):
        raise AnswerError(f"{q['id']}: answer must be a whole number")
    value = int(value) if t == "int" else float(value)
    if not q["min"] <= value <= q["max"]:
        raise AnswerError(f"{q['id']}: answer must be between {q['min']:g} and {q['max']:g}")
    return value
