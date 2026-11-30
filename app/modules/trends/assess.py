"""Trend analysis over repeated visits: a PURE function (no database, no clock, no randomness).

Question answered, per eye and per signal: between the first and last usable visit, did the value move by more than
measurement noise, in which direction, and is the movement consistent across visits?

Signals (all "higher = worse"), all recorded eye measurements:
    iop          intra-ocular pressure, mmHg
    cdr          cup-to-disc ratio
    va_logmar    visual acuity as logMAR = -log10(decimal VA)

Fundus images are deliberately NOT a trend signal. The image model was trained to separate normal from abnormal at one
point in time; it was never trained or validated to describe how a fundus changes between visits, so its score
is not a measurement that can be trended. The image still drives the per-visit risk tier (see risk module).

Per-signal decision (rules in trend_rules_v1.json):
    1. fewer than 2 usable visits, or visits closer than `min_span_days`     -> insufficient_data
    2. estimated change = last - first (2 visits) or Theil-Sen slope x span (3+ visits)
    3. |change| < MDC (minimum detectable change = measurement noise)         -> stable
    4. 3+ visits: the pairwise slopes must mostly agree in sign               -> else inconclusive
    5. 5+ visits: the Mann-Kendall trend test must be significant             -> else inconclusive
    6. 3+ visits: if scatter around the trend line is much larger than the
       noise implied by the MDC, the series is erratic                        -> inconclusive
    otherwise improving / worsening according to the sign of the change.

Per-eye direction combines signals conservatively (worsening beats improving beats stable; conflicting signals ->
mixed; any uninterpretable signal prevents "stable"). Patient direction = the least favourable assessed eye.

Direction is reported separately from the current risk tier: "stable at High" is not good news. This module never
changes a tier. See docs/TREND_ANALYSIS.md.
"""
from __future__ import annotations

import hashlib
import json
import math
import statistics
from dataclasses import dataclass, field
from datetime import datetime
from functools import lru_cache
from pathlib import Path

RULES_PATH = Path(__file__).with_name("trend_rules_v1.json")
EYES = ("right", "left")
SIGNAL_KEYS = ("iop", "cdr", "va_logmar")
EYE_LABEL = {"right": "Right eye", "left": "Left eye"}

IMPROVING, STABLE, WORSENING, MIXED, INCONCLUSIVE, INSUFFICIENT = (
    "improving", "stable", "worsening", "mixed", "inconclusive", "insufficient_data")
DIRECTIONS = (IMPROVING, STABLE, WORSENING, MIXED, INCONCLUSIVE, INSUFFICIENT)
_UNFAVOURABLE_RANK = {WORSENING: 5, MIXED: 4, INCONCLUSIVE: 3, STABLE: 2, IMPROVING: 1, INSUFFICIENT: 0}
_CONF_RANK = {"low": 0, "moderate": 1, "high": 2}
_DIR_TEXT = {IMPROVING: "improving", STABLE: "stable", WORSENING: "worsening", MIXED: "mixed signals", INCONCLUSIVE: "inconclusive",
             INSUFFICIENT: "not enough visits"}
_YEAR_S = 365.25 * 86400.0
_DAY_S = 86400.0


# --------------------------------------------------------------------------- rules

class RulesError(ValueError):
    pass


@dataclass(frozen=True)
class TrendRules:
    data: dict
    sha256: str

    @property
    def version(self) -> str:
        return self.data["rules_version"]


def validate_rules(data: dict) -> None:
    def need(cond: bool, msg: str) -> None:
        if not cond:
            raise RulesError(msg)

    for key in ("rules_version", "status", "eyes", "decision", "signals", "evidence_legend"):
        need(key in data, f"missing top-level key {key!r}")
    need(set(data["eyes"]) == set(EYES), "eyes must map right/left")
    need(set(data["signals"]) == set(SIGNAL_KEYS), f"signals must be exactly {SIGNAL_KEYS}")
    d = data["decision"]
    for k in ("min_span_days", "same_visit_window_days", "min_points_trend_test", "mk_alpha", "min_pair_agreement", "erratic_min_points", "erratic_factor", "mdc_z"):
        need(isinstance(d.get(k), (int, float)) and d[k] > 0, f"decision.{k} must be a positive number")
    need(d["min_points_trend_test"] >= 4, "decision.min_points_trend_test must be >= 4 (a rank test cannot be significant with fewer)")
    need(0 < d["mk_alpha"] < 1 and 0 < d["min_pair_agreement"] <= 1, "mk_alpha / min_pair_agreement out of range")
    need("image" not in data and "image_logit" not in data["signals"], "fundus-image signals are not supported by trend analysis")
    for name, spec in data["signals"].items():
        need(spec.get("higher_is") in ("worse", "better"), f"signal {name}: higher_is must be 'worse' or 'better'")
        need(isinstance(spec.get("mdc"), (int, float)) and spec["mdc"] > 0, f"signal {name}: mdc must be > 0")
        need(spec.get("mdc_status") in ("placeholder", "reference_value", "empirical"), f"signal {name}: bad mdc_status")
        need(spec.get("evidence") in data["evidence_legend"], f"signal {name}: unknown evidence label")
        for k in ("label", "unit", "decimals"):
            need(k in spec, f"signal {name}: missing {k}")


def load_rules(path: Path | str | None = None) -> TrendRules:
    raw = Path(path or RULES_PATH).read_bytes()
    data = json.loads(raw)
    validate_rules(data)
    return TrendRules(data=data, sha256=hashlib.sha256(raw).hexdigest())


@lru_cache(maxsize=1)
def default_rules() -> TrendRules:
    return load_rules()


# --------------------------------------------------------------------------- inputs

@dataclass(frozen=True)
class EyeVisit:
    screening_id: str
    examined_at: datetime
    iop: float | None = None          # mmHg
    cdr: float | None = None
    va: float | None = None           # decimal visual acuity (1.0 = 20/20)
    tier: str | None = None           # this eye's risk tier at that visit; informational, never used to decide direction


@dataclass(frozen=True)
class Point:
    t: datetime
    value: float
    screening_id: str
    raw: float | None = None
    flags: tuple[str, ...] = ()
    n_merged: int = 1                  # readings averaged into this point (repeats of one visit)
    within_sd: float | None = None     # spread of those repeats (same units as value); None when n_merged == 1


# --------------------------------------------------------------------------- outputs

@dataclass
class SignalTrend:
    signal: str
    label: str
    unit: str
    state: str                              # improving | stable | worsening | inconclusive | insufficient_data
    confidence: str | None                  # low (2 visits) | moderate (3-4) | high (5+ and significant); None if not decided
    n_points: int
    span_days: float | None
    first_value: float | None
    last_value: float | None
    net_change: float | None                # last - first (observed)
    change: float | None                    # the estimate compared with the MDC (== net_change for 2 visits)
    slope_per_year: float | None            # Theil-Sen, 3+ visits
    fit_first: float | None                 # trend line value at the first visit (for drawing)
    fit_last: float | None                  # trend line value at the last visit (== first/last value for 2 visits)
    mdc: float
    mdc_status: str
    evidence: str
    method: str                             # difference | theil_sen | none
    p_value: float | None                   # Mann-Kendall, 5+ visits
    pair_agreement: float | None
    residual_sd: float | None
    reason: str
    points: list[dict] = field(default_factory=list)
    excluded: list[dict] = field(default_factory=list)


@dataclass
class EyeTrend:
    eye: str
    direction: str
    confidence: str | None
    n_visits: int
    first_examined: str | None
    last_examined: str | None
    summary: str
    signals: dict[str, SignalTrend]
    tiers: list[dict]
    tier_change: str                        # increased | decreased | unchanged | unknown
    deciding_signals: list[str]


@dataclass
class TrendAssessment:
    rules_version: str
    rules_sha256: str
    rules_status: str
    direction: str
    driven_by: str | None
    current_tier: str | None
    summary: str
    eyes: dict[str, EyeTrend]
    notes: list[str]
    warnings: list[str]
    disclaimer: str
    evidence_legend: dict[str, str]

    def to_dict(self) -> dict:
        return json.loads(json.dumps(_asdict(self), default=str))


def _asdict(obj):
    from dataclasses import asdict
    return asdict(obj)


# --------------------------------------------------------------------------- statistics

def logmar(va: float) -> float | None:
    return -math.log10(va) if va and va > 0 else None


def theil_sen(ts: list[float], vs: list[float]) -> tuple[float, float, list[float]]:
    """(slope, intercept, pairwise slopes). ts in the same unit as the slope denominator; pairs with equal t are skipped."""
    slopes = [(vs[j] - vs[i]) / (ts[j] - ts[i]) for i in range(len(ts)) for j in range(i + 1, len(ts)) if ts[j] > ts[i]]
    if not slopes:
        raise ValueError("no pair of observations has distinct times")
    slope = statistics.median(slopes)
    intercept = statistics.median([v - slope * t for t, v in zip(ts, vs)])
    return slope, intercept, slopes


@lru_cache(maxsize=None)
def _inversion_counts(n: int) -> tuple[int, ...]:
    """counts[k] = number of permutations of n items with exactly k inversions (Mahonian numbers)."""
    counts = [1]
    for i in range(2, n + 1):
        new = [0] * (len(counts) + i - 1)
        for k, c in enumerate(counts):
            for j in range(i):
                new[k + j] += c
        counts = new
    return tuple(counts)


def kendall_s(values: list[float]) -> int:
    n = len(values)
    s = 0
    for i in range(n):
        for j in range(i + 1, n):
            d = values[j] - values[i]
            s += (d > 0) - (d < 0)
    return s


def mann_kendall_p(values: list[float]) -> float:
    """Two-sided Mann-Kendall trend test against a time-ordered series. Exact null distribution for n <= 30 (assumes no
    ties, which makes it slightly conservative when ties exist); normal approximation beyond that."""
    n = len(values)
    if n < 3:
        return 1.0
    s = kendall_s(values)
    if n <= 30:
        counts = _inversion_counts(n)
        total = sum(counts)
        pairs = n * (n - 1) // 2
        k_max = (pairs - abs(s)) // 2                 # P(|S'| >= |s|) = 2 * P(inversions <= (pairs-|s|)/2)
        p = 2.0 * sum(counts[: k_max + 1]) / total
        return min(1.0, p)
    var = n * (n - 1) * (2 * n + 5) / 18.0
    z = (abs(s) - 1) / math.sqrt(var) if s != 0 else 0.0
    return min(1.0, math.erfc(z / math.sqrt(2)))


# --------------------------------------------------------------------------- formatting

def _fmt(x: float, dec: int, signed: bool = False) -> str:
    return f"{x:+.{dec}f}" if signed else f"{x:.{dec}f}"


def _span_text(days: float) -> str:
    if days < 60:
        return f"{days:.0f} day{'s' if round(days) != 1 else ''}"
    if days < 730:
        return f"{days / 30.4375:.1f} months"
    return f"{days / 365.25:.1f} years"


def _iso(t: datetime) -> str:
    return t.isoformat()


# --------------------------------------------------------------------------- per-signal decision

def _skeleton(key: str, spec: dict, pts: list[Point], excluded: list[dict]) -> dict:
    return dict(signal=key, label=spec["label"], unit=spec["unit"], n_points=len(pts), mdc=spec["mdc"], mdc_status=spec["mdc_status"],
                evidence=spec["evidence"], span_days=None, first_value=None, last_value=None, net_change=None, change=None,
                slope_per_year=None, fit_first=None, fit_last=None, method="none", p_value=None, pair_agreement=None, residual_sd=None,
                points=[{"t": _iso(p.t), "value": p.value, "raw": p.raw, "screening_id": p.screening_id, "flags": list(p.flags),
                         "n_merged": p.n_merged} for p in pts],
                excluded=excluded)


def merge_same_visit(points: list[Point], window_days: float) -> list[Point]:
    """Readings closer than `window_days` to the previous reading are repeats of one visit, not points on a trend: average them.
    (Without this, uploads minutes apart give absurd slopes.) The spread of the repeats is kept: it is direct evidence of
    measurement noise, and the caller uses it to detect a mistyped value or the wrong eye filed under one patient."""
    pts = sorted(points, key=lambda p: (p.t, p.screening_id))
    groups: list[list[Point]] = []
    for p in pts:
        if groups and (p.t - groups[-1][-1].t).total_seconds() / _DAY_S < window_days:
            groups[-1].append(p)
        else:
            groups.append([p])
    out: list[Point] = []
    for g in groups:
        if len(g) == 1:
            out.append(g[0])
            continue
        vals = [q.value for q in g]
        raws = [q.raw for q in g if q.raw is not None]
        mid = g[0].t + (g[-1].t - g[0].t) / 2
        flags = tuple(sorted({f for q in g for f in q.flags} | {"merged"}))
        out.append(Point(t=mid, value=statistics.fmean(vals), screening_id=g[-1].screening_id, raw=statistics.fmean(raws) if raws else None,
                         flags=flags, n_merged=len(g), within_sd=statistics.stdev(vals)))
    return out


def assess_signal(key: str, points: list[Point], rules: TrendRules, excluded: list[dict] | None = None) -> SignalTrend:
    spec, cfg = rules.data["signals"][key], rules.data["decision"]
    pts = merge_same_visit(points, cfg["same_visit_window_days"])
    base = _skeleton(key, spec, pts, list(excluded or []))
    dec, mdc, unit, label = spec["decimals"], spec["mdc"], spec["unit"], spec["label"]
    n = len(pts)

    def done(state, confidence, reason, **kw):
        return SignalTrend(**{**base, **kw}, state=state, confidence=confidence, reason=reason)

    # repeats within one visit that disagree by far more than measurement noise: a mistyped value or the wrong eye was filed
    sigma = mdc / (cfg["mdc_z"] * math.sqrt(2.0))
    for p in pts:
        if p.n_merged > 1 and p.within_sd is not None and p.within_sd > cfg["erratic_factor"] * sigma:
            return done(INCONCLUSIVE, None,
                        f"{label}: {p.n_merged} readings around {p.t.date().isoformat()} (less than {cfg['same_visit_window_days']:g} day apart) "
                        f"disagree by {_fmt(p.within_sd, dec)} {unit} (SD), far more than the expected measurement noise of {_fmt(sigma, dec)} {unit}. "
                        f"Repeat readings of one visit should agree; check for a typing error and that they belong to the same eye.")

    if n < 2:
        return done(INSUFFICIENT, None, f"{label}: needs at least 2 usable visits (has {n}).")
    t0 = pts[0].t
    span_days = (pts[-1].t - t0).total_seconds() / _DAY_S
    if span_days < cfg["min_span_days"]:
        return done(INSUFFICIENT, None, f"{label}: the visits are less than {cfg['min_span_days']:g} day(s) apart, which is too close to call a trend.",
                    span_days=span_days)

    vs = [p.value for p in pts]
    ts_y = [(p.t - t0).total_seconds() / _YEAR_S for p in pts]
    span_y = ts_y[-1]
    first, last = vs[0], vs[-1]
    net = last - first
    common = dict(span_days=span_days, first_value=first, last_value=last, net_change=net)

    slope = None
    pair_agreement = None
    resid_sd = None
    fit_first, fit_last = first, last
    if n == 2:
        change, method = net, "difference"
    else:
        slope, intercept, pair_slopes = theil_sen(ts_y, vs)
        change, method = slope * span_y, "theil_sen"
        fit_first, fit_last = intercept, intercept + slope * span_y
        nz = [s for s in pair_slopes if s != 0]
        if nz and slope != 0:
            pair_agreement = sum(1 for s in nz if (s > 0) == (slope > 0)) / len(pair_slopes)
        else:
            pair_agreement = 0.0 if slope != 0 else 1.0
        resid = [v - (intercept + slope * t) for t, v in zip(ts_y, vs)]
        resid_sd = math.sqrt(sum(r * r for r in resid) / (n - 2))     # a line uses 2 degrees of freedom; n=3 leaves 1
    common.update(change=change, slope_per_year=slope, fit_first=fit_first, fit_last=fit_last, method=method, pair_agreement=pair_agreement, residual_sd=resid_sd)

    n_conf = "low" if n == 2 else ("moderate" if n < cfg["min_points_trend_test"] else "high")
    est_txt = "difference between the two visits" if n == 2 else f"Theil-Sen estimate from {n} visits"
    change_txt = f"{_fmt(change, dec, True)} {unit} over {_span_text(span_days)} ({est_txt})"
    noise_txt = f"{_fmt(mdc, dec)} {unit} measurement-noise threshold"

    # erratic: scatter around the fitted line far above the noise implied by the MDC (sigma = MDC / (z * sqrt 2)).
    # Deliberately sensitive to a single wild reading: a lone outlier makes the series inconclusive rather than silently ignored.
    if n >= cfg["erratic_min_points"] and resid_sd is not None:
        if resid_sd > cfg["erratic_factor"] * sigma:
            return done(INCONCLUSIVE, None,
                        f"{label}: readings scatter ({_fmt(resid_sd, dec)} {unit} around the trend) much more than the expected "
                        f"measurement noise ({_fmt(sigma, dec)} {unit}), so no direction is claimed. Check for entry errors, the "
                        f"measuring device or examiner, or whether visits belong to the same eye.", **common)

    if abs(change) < mdc:
        return done(STABLE, n_conf, f"{label}: {change_txt} is within the {noise_txt}.", **common)

    if pair_agreement is not None and pair_agreement < cfg["min_pair_agreement"]:
        return done(INCONCLUSIVE, None,
                    f"{label}: {change_txt} exceeds the {noise_txt}, but the visits do not move consistently "
                    f"({pair_agreement:.0%} of visit pairs agree on the direction).", **common)

    p_value = None
    confidence = n_conf
    if n >= cfg["min_points_trend_test"]:
        p_value = mann_kendall_p(vs)
        common["p_value"] = p_value
        if p_value > cfg["mk_alpha"]:
            return done(INCONCLUSIVE, None,
                        f"{label}: {change_txt} exceeds the {noise_txt}, but the trend is not statistically consistent "
                        f"across visits (Mann-Kendall p = {p_value:.3f} > {cfg['mk_alpha']:g}).", **common)

    worse = (change > 0) == (spec["higher_is"] == "worse")
    state = WORSENING if worse else IMPROVING
    tail = f" Mann-Kendall p = {p_value:.3f}." if p_value is not None else ""
    return done(state, confidence, f"{label}: {change_txt}, beyond the {noise_txt}: {state}.{tail}", **common)


# --------------------------------------------------------------------------- building series from visits

def build_series(visits: list[EyeVisit], rules: TrendRules) -> dict[str, tuple[list[Point], list[dict]]]:
    """Usable points and explicit exclusions per signal. Nothing is dropped silently."""
    series: dict[str, tuple[list[Point], list[dict]]] = {k: ([], []) for k in SIGNAL_KEYS}

    def skip(key: str, v: EyeVisit, why: str) -> None:
        series[key][1].append({"screening_id": v.screening_id, "t": _iso(v.examined_at), "reason": why})

    for v in visits:
        if v.iop is not None:
            series["iop"][0].append(Point(v.examined_at, float(v.iop), v.screening_id, raw=float(v.iop)))
        if v.cdr is not None:
            series["cdr"][0].append(Point(v.examined_at, float(v.cdr), v.screening_id, raw=float(v.cdr)))
        if v.va is not None:
            lm = logmar(v.va)
            if lm is None:
                skip("va_logmar", v, "visual acuity must be greater than 0 to convert to logMAR")
            else:
                series["va_logmar"][0].append(Point(v.examined_at, lm, v.screening_id, raw=float(v.va)))
    return series


# --------------------------------------------------------------------------- per-eye and patient roll-up

def combine_signals(signals: dict[str, SignalTrend]) -> tuple[str, str | None, list[str]]:
    """(direction, confidence, deciding signals). Conservative: any worsening wins over improving only if nothing improves;
    conflicting signals -> mixed; an uninterpretable signal prevents 'stable'."""
    by = {s: [k for k, v in signals.items() if v.state == s] for s in (WORSENING, IMPROVING, STABLE, INCONCLUSIVE, INSUFFICIENT)}
    if by[WORSENING] and by[IMPROVING]:
        direction, deciding = MIXED, by[WORSENING] + by[IMPROVING]
    elif by[WORSENING]:
        direction, deciding = WORSENING, by[WORSENING]
    elif by[IMPROVING]:
        direction, deciding = IMPROVING, by[IMPROVING]
    elif by[INCONCLUSIVE]:
        direction, deciding = INCONCLUSIVE, by[INCONCLUSIVE]
    elif by[STABLE]:
        direction, deciding = STABLE, by[STABLE]
    else:
        return INSUFFICIENT, None, []
    confs = [signals[k].confidence for k in deciding if signals[k].confidence]
    confidence = min(confs, key=lambda c: _CONF_RANK[c]) if confs and direction != INCONCLUSIVE else None
    return direction, confidence, deciding


def _tier_timeline(visits: list[EyeVisit], tier_order: list[str] | None) -> tuple[list[dict], str]:
    tl = [{"t": _iso(v.examined_at), "screening_id": v.screening_id, "tier": v.tier} for v in visits if v.tier]
    if len(tl) < 2 or not tier_order:
        return tl, "unknown"
    rank = {t: i for i, t in enumerate(tier_order)}
    a, b = rank.get(tl[0]["tier"]), rank.get(tl[-1]["tier"])
    if a is None or b is None:
        return tl, "unknown"
    return tl, ("increased" if b > a else "decreased" if b < a else "unchanged")


def assess_eye(eye: str, visits: list[EyeVisit], rules: TrendRules, tier_order: list[str] | None = None) -> EyeTrend:
    visits = sorted(visits, key=lambda v: (v.examined_at, v.screening_id))
    series = build_series(visits, rules)
    signals = {k: assess_signal(k, series[k][0], rules, series[k][1]) for k in SIGNAL_KEYS}
    direction, confidence, deciding = combine_signals(signals)
    tiers, tier_change = _tier_timeline(visits, tier_order)
    usable = {p.screening_id for k in SIGNAL_KEYS for p in series[k][0]}
    used_visits = [v for v in visits if v.screening_id in usable]
    name = EYE_LABEL[eye]
    if direction == INSUFFICIENT:
        summary = f"{name}: not enough usable visits to assess a trend (needs at least 2 visits with the same measurement)."
    else:
        parts = [signals[k].reason for k in deciding] if deciding else []
        head = {WORSENING: "Worsening", IMPROVING: "Improving", STABLE: "Stable", MIXED: "Mixed (signals disagree)", INCONCLUSIVE: "Inconclusive"}[direction]
        summary = f"{name}: {head}. " + " ".join(parts)
    return EyeTrend(eye=eye, direction=direction, confidence=confidence, n_visits=len(used_visits),
                    first_examined=_iso(used_visits[0].examined_at) if used_visits else None,
                    last_examined=_iso(used_visits[-1].examined_at) if used_visits else None,
                    summary=summary, signals=signals, tiers=tiers, tier_change=tier_change, deciding_signals=deciding)


def assess_trends(visits_by_eye: dict[str, list[EyeVisit]], rules: TrendRules | None = None, *, current_tier: str | None = None,
                  tier_order: list[str] | None = None) -> TrendAssessment:
    rules = rules or default_rules()
    eyes = {e: assess_eye(e, visits_by_eye.get(e, []), rules, tier_order) for e in EYES}
    assessed = [e for e in EYES if eyes[e].direction != INSUFFICIENT]
    notes: list[str] = []
    warnings: list[str] = []

    if not assessed:
        direction, driven, summary = INSUFFICIENT, None, "Not enough repeated visits to assess a trend. Record the same measurement (IOP, cup-to-disc ratio or visual acuity) for the same eye at 2 or more visits."
    else:
        driven = max(assessed, key=lambda e: (_UNFAVOURABLE_RANK[eyes[e].direction], -EYES.index(e)))
        direction = eyes[driven].direction
        summary = f"Overall direction: {_DIR_TEXT[direction]} (set by the {EYE_LABEL[driven].lower()}, the least favourable assessed eye)."
        differing = [f"{EYE_LABEL[e]}: {_DIR_TEXT[eyes[e].direction]}" for e in EYES if e != driven and eyes[e].direction != direction]
        if differing:
            summary += " " + "; ".join(differing) + "."

    if direction in (STABLE, IMPROVING) and current_tier and current_tier.lower() == "high":
        notes.append(f"The trend is {direction}, but the current risk tier is High. A {direction} direction does not lower the risk tier.")
    if direction == WORSENING:
        notes.append("Worsening was detected. Review the visits behind it; this is decision support, not a diagnosis.")
    if direction == MIXED:
        notes.append("Signals move in opposite directions. Review them individually.")
    for e in assessed:
        for k, s in eyes[e].signals.items():
            if s.state in (IMPROVING, WORSENING, STABLE) and s.mdc_status == "placeholder":
                msg = f"{s.label}: the measurement-noise threshold ({s.mdc:g} {s.unit}) is an uncalibrated placeholder. Replace it with a cited or measured value before relying on this signal."
                if msg not in warnings:
                    warnings.append(msg)
            if s.excluded:
                msg = f"{EYE_LABEL[e]}, {s.label}: {len(s.excluded)} visit(s) excluded (see details)."
                warnings.append(msg)
    return TrendAssessment(rules_version=rules.version, rules_sha256=rules.sha256, rules_status=rules.data["status"], direction=direction,
                           driven_by=driven, current_tier=current_tier, summary=summary, eyes=eyes, notes=notes, warnings=warnings,
                           disclaimer=rules.data["disclaimer"], evidence_legend=dict(rules.data["evidence_legend"]))
