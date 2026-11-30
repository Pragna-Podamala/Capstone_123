"""Unit tests for the pure trend engine. No database, no model, no network.
Series here are hand-built so the expected label is known by construction."""
import json
import math
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pytest

from app.modules.trends import assess as A
from app.modules.trends.agreement import cohens_kappa, confusion

T0 = datetime(2024, 1, 1, tzinfo=timezone.utc)
RULES = A.default_rules()


def pts(vals, gap_days=90):
    return [A.Point(T0 + timedelta(days=gap_days * i), v, f"s{i}", raw=v) for i, v in enumerate(vals)]


def sig(key, vals, gap_days=90):
    return A.assess_signal(key, pts(vals, gap_days), RULES)


def visit(i, *, iop=None, cdr=None, va=None, tier=None, gap=90):
    return A.EyeVisit(f"s{i}", T0 + timedelta(days=gap * i), iop=iop, cdr=cdr, va=va, tier=tier)


# ---------- statistics ----------

def test_mann_kendall_exact_pvalues_match_theory():
    assert math.isclose(A.mann_kendall_p([1, 2, 3]), 2 / 6)
    assert math.isclose(A.mann_kendall_p([1, 2, 3, 4]), 2 / 24)
    assert math.isclose(A.mann_kendall_p([1, 2, 3, 4, 5]), 2 / 120)
    assert math.isclose(A.mann_kendall_p([5, 4, 3, 2, 1]), 2 / 120)          # direction does not matter for a two-sided p
    assert A.mann_kendall_p([1, 3, 2, 5, 4]) > A.mann_kendall_p([1, 2, 3, 4, 5])


def test_mann_kendall_normal_approximation_for_long_series_agrees_with_exact_at_the_boundary():
    long_up = list(range(40))
    assert A.mann_kendall_p(long_up) < 1e-6
    assert A.mann_kendall_p([0, 1] * 20) > 0.5


def test_theil_sen_ignores_an_outlier_that_would_wreck_least_squares():
    ts = [0, 1, 2, 3, 4]
    slope, intercept, _ = A.theil_sen(ts, [0, 1, 2, 30, 4])
    assert math.isclose(slope, 1.0) and math.isclose(intercept, 0.0, abs_tol=1e-9)


def test_logmar_conversion():
    assert A.logmar(1.0) == 0.0 and math.isclose(A.logmar(0.1), 1.0) and A.logmar(0) is None


# ---------- single signal ----------

def test_insufficient_with_one_point_or_agreeing_same_day_readings():
    assert sig("iop", [15]).state == A.INSUFFICIENT
    assert sig("iop", [15, 15.4], gap_days=0).state == A.INSUFFICIENT            # same moment: one visit, not a trend


def test_change_inside_noise_is_stable_even_if_it_is_visible():
    s = sig("iop", [15, 17.5])                                                   # +2.5 < MDC 3.0
    assert s.state == A.STABLE and s.confidence == "low" and s.method == "difference"


def test_two_visits_beyond_noise_are_called_but_with_low_confidence():
    up, down = sig("iop", [15, 19]), sig("iop", [19, 15])
    assert (up.state, up.confidence) == (A.WORSENING, "low")
    assert (down.state, down.confidence) == (A.IMPROVING, "low")


def test_boundary_change_exactly_at_mdc_counts_as_a_real_change():
    assert sig("iop", [15, 18]).state == A.WORSENING                             # |change| == MDC is not "within" noise


def test_three_visits_consistent_rise_moderate_confidence():
    s = sig("iop", [15, 17, 20])
    assert (s.state, s.confidence, s.method) == (A.WORSENING, "moderate", "theil_sen")


def test_a_wild_middle_reading_is_never_reported_as_stable():
    # regression: [15, 25, 15.5] used to come back "stable (moderate confidence)" because net change was small
    s = sig("iop", [15, 25, 15.5])
    assert s.state == A.INCONCLUSIVE and "scatter" in s.reason


def test_three_visits_with_a_big_net_change_but_inconsistent_steps_are_inconclusive():
    assert sig("iop", [15, 14, 24]).state == A.INCONCLUSIVE


def test_zigzag_with_a_net_rise_fails_the_trend_test_not_the_noise_check():
    # 5 visits, net rise above the MDC, 80% of pairs agree and scatter is normal, but the rank test fails (p ~ 0.23)
    s = sig("iop", [15, 14.5, 19.5, 17, 21])
    assert s.state == A.INCONCLUSIVE and "Mann-Kendall" in s.reason and s.p_value > A.default_rules().data["decision"]["mk_alpha"]


def test_one_swapped_pair_still_passes_the_rank_test_at_five_visits():
    # p = 0.083 for 5 points with a single swap; this is why mk_alpha is 0.10 (see docs/TREND_VALIDATION.md)
    s = sig("iop", [15, 15.2, 18.5, 18.3, 18.6])
    assert s.state == A.WORSENING and 0.05 < s.p_value < 0.10 and s.confidence == "high"


def test_five_visits_monotone_rise_is_significant_and_high_confidence():
    s = sig("iop", [15, 16.5, 18, 19.5, 21])
    assert (s.state, s.confidence) == (A.WORSENING, "high") and s.p_value < 0.05


def test_five_visits_with_a_big_net_change_but_no_consistent_trend_are_inconclusive():
    assert sig("iop", [15, 22, 14, 23, 20]).state == A.INCONCLUSIVE


def test_erratic_series_is_refused_rather_than_called_stable():
    s = sig("iop", [14, 22, 13, 23, 15, 22])
    assert s.state == A.INCONCLUSIVE and "scatter" in s.reason


def test_stable_noisy_series_within_expected_noise_stays_stable():
    s = sig("iop", [15.0, 15.8, 14.4, 15.6, 14.9, 15.3])
    assert s.state == A.STABLE and s.confidence == "high"


@pytest.mark.parametrize("key,vals,expected", [
    ("cdr", [0.4, 0.5, 0.6, 0.7, 0.8], A.WORSENING),                              # larger cup = worse
    ("cdr", [0.8, 0.7, 0.6, 0.5, 0.4], A.IMPROVING),
    ("va_logmar", [0.0, 0.1, 0.2, 0.3, 0.4], A.WORSENING),                       # logMAR up = acuity down = worse
    ("va_logmar", [0.5, 0.4, 0.3, 0.2, 0.1], A.IMPROVING),
    ("iop", [15, 16.5, 18, 19.5, 21], A.WORSENING),                              # higher pressure = worse
    ("iop", [21, 19.5, 18, 16.5, 15], A.IMPROVING),
])
def test_polarity_of_each_signal(key, vals, expected):
    assert sig(key, vals).state == expected


def test_fit_endpoints_describe_the_trend_line_for_drawing():
    up = sig("iop", [15, 16.5, 18, 19.5, 21])
    assert math.isclose(up.fit_first, 15.0, abs_tol=1e-6) and math.isclose(up.fit_last, 21.0, abs_tol=1e-6)
    two = sig("iop", [15, 19])
    assert (two.fit_first, two.fit_last) == (15, 19)
    assert sig("iop", [15]).fit_first is None


def test_slope_per_year_is_in_per_year_units_and_change_is_slope_times_span():
    s = sig("iop", [15, 16.5, 18, 19.5, 21], gap_days=91.3125)                   # 0.25 year spacing, +1.5 per step -> 6/yr
    assert math.isclose(s.slope_per_year, 6.0, rel_tol=1e-3) and math.isclose(s.change, 6.0, rel_tol=1e-3)


# ---------- repeats within one visit ----------

def at(minutes_or_days, v, unit="m", sid=None):
    delta = timedelta(minutes=minutes_or_days) if unit == "m" else timedelta(days=minutes_or_days)
    return A.Point(T0 + delta, v, sid or f"s{minutes_or_days}{unit}", raw=v)


def test_readings_minutes_apart_are_merged_into_one_visit_and_averaged():
    merged = A.merge_same_visit([at(0, 15.0), at(3, 15.4), at(6, 14.8)], 1.0)
    assert len(merged) == 1 and merged[0].n_merged == 3 and math.isclose(merged[0].value, 15.0667, abs_tol=1e-3) and "merged" in merged[0].flags
    assert merged[0].within_sd is not None


def test_readings_a_full_window_apart_are_separate_visits_and_chains_merge():
    assert len(A.merge_same_visit([at(0, 1, "d"), at(1, 1, "d")], 1.0)) == 2                  # exactly one window apart: separate
    assert len(A.merge_same_visit([at(0, 1, "d"), at(0.6, 1, "d"), at(1.2, 1, "d")], 1.0)) == 1   # each gap < window: one visit


def test_a_visit_filed_with_wildly_different_repeat_readings_is_inconclusive_with_a_clear_reason():
    s = A.assess_signal("iop", [at(0, 15.0), at(2, 24.0), at(120, 15.2, "d"), at(210, 15.1, "d")], RULES)
    assert s.state == A.INCONCLUSIVE and "disagree" in s.reason and "same eye" in s.reason


def test_agreeing_repeats_reduce_noise_without_inventing_visits():
    pts_ = [at(0, 15.0), at(3, 15.4), at(90, 15.6, "d"), at(90.002, 15.2, "d")]
    s = A.assess_signal("iop", pts_, RULES)
    assert s.n_points == 2 and s.state == A.STABLE and [p["n_merged"] for p in s.points] == [2, 2]


def test_regression_uploads_minutes_apart_no_longer_produce_an_absurd_slope():
    # three entries within 6 minutes that disagree wildly (e.g. wrong eye or typo), a fourth two days later
    s = A.assess_signal("iop", [at(0, 31.0), at(2.7, 12.0), at(5.6, 11.0), at(2 * 1440 + 293, 12.0)], RULES)
    assert s.state == A.INCONCLUSIVE and "disagree" in s.reason
    assert s.slope_per_year is None or abs(s.slope_per_year) < 1e4
    assert s.fit_first is None or abs(s.fit_first) < 50


def test_fitted_values_always_stay_on_the_scale_of_the_data():
    # extreme close spacing must not produce a fitted line far outside the observed range
    s = A.assess_signal("iop", pts([15, 16, 18, 20, 22], gap_days=1.0), RULES)
    lo, hi = 15, 22
    assert s.fit_first is None or (lo - 10 <= s.fit_first <= hi + 10) and (lo - 10 <= s.fit_last <= hi + 10)


# ---------- building series from visits ----------

def test_fundus_images_are_not_a_trend_signal():
    """The image model separates normal from abnormal; it does not measure change, so it must never be trended."""
    assert A.SIGNAL_KEYS == ("iop", "cdr", "va_logmar")
    assert not hasattr(A, "ImageObs") and not hasattr(A, "logit")
    assert "image_logit" not in RULES.data["signals"] and "image" not in RULES.data
    assert "image" not in A.EyeVisit.__dataclass_fields__
    series = A.build_series([visit(0, iop=15), visit(1, iop=16)], RULES)
    assert set(series) == {"iop", "cdr", "va_logmar"}


def test_a_visit_with_no_measurements_contributes_nothing():
    a = A.assess_trends({"right": [visit(0), visit(1)], "left": []}, RULES)
    assert a.direction == A.INSUFFICIENT and a.eyes["right"].n_visits == 0


def test_zero_visual_acuity_is_excluded_not_crashing():
    series = A.build_series([visit(0, va=0.0), visit(1, va=0.5)], RULES)
    assert len(series["va_logmar"][0]) == 1 and "greater than 0" in series["va_logmar"][1][0]["reason"]


# ---------- per eye ----------

def eye(visits, tier_order=None):
    return A.assess_eye("right", visits, RULES, tier_order)


def test_eye_worsening_when_one_signal_worsens_and_none_improve():
    e = eye([visit(i, iop=v, cdr=0.5) for i, v in enumerate([15, 16.5, 18, 19.5, 21])])
    assert e.direction == A.WORSENING and e.deciding_signals == ["iop"] and e.confidence == "high"


def test_eye_mixed_when_signals_disagree():
    e = eye([visit(i, iop=iop, cdr=cdr) for i, (iop, cdr) in enumerate(zip([15, 16.5, 18, 19.5, 21], [0.8, 0.7, 0.6, 0.5, 0.4]))])
    assert e.direction == A.MIXED and set(e.deciding_signals) == {"iop", "cdr"}


def test_eye_is_not_stable_if_any_signal_is_uninterpretable():
    erratic = [14, 22, 13, 23, 15, 22]
    e = eye([visit(i, iop=erratic[i], cdr=0.5) for i in range(6)])
    assert e.direction == A.INCONCLUSIVE


def test_eye_stable_and_insufficient():
    assert eye([visit(i, iop=15 + 0.2 * (i % 2), cdr=0.5) for i in range(4)]).direction == A.STABLE
    assert eye([visit(0, iop=15)]).direction == A.INSUFFICIENT
    assert eye([]).direction == A.INSUFFICIENT


def test_tier_change_is_reported_but_never_drives_the_direction():
    order = ["Low", "Moderate", "High"]
    e = eye([visit(0, iop=15, tier="Low"), visit(1, iop=15.2, tier="High")], order)
    assert e.tier_change == "increased" and e.direction == A.STABLE


# ---------- patient ----------

def test_patient_direction_is_the_least_favourable_eye():
    worse = [visit(i, iop=v) for i, v in enumerate([15, 16.5, 18, 19.5, 21])]
    steady = [visit(i, iop=15 + 0.1 * i) for i in range(5)]
    a = A.assess_trends({"right": steady, "left": worse}, RULES)
    assert a.direction == A.WORSENING and a.driven_by == "left"
    assert any("Worsening" in n for n in a.notes)


def test_summary_names_an_eye_that_differs_from_the_overall_direction():
    improving = [visit(i, iop=v) for i, v in enumerate([27, 24, 21, 19, 16])]
    steady = [visit(i, iop=15 + 0.1 * i) for i in range(5)]
    a = A.assess_trends({"right": improving, "left": steady}, RULES)
    assert a.direction == A.STABLE and a.driven_by == "left"                      # least favourable eye sets the overall label...
    assert "Right eye: improving" in a.summary                                   # ...but the improvement is not hidden
    only_right = A.assess_trends({"right": improving, "left": []}, RULES)
    assert only_right.direction == A.IMPROVING and "Left eye: not enough visits" in only_right.summary


def test_patient_insufficient_when_no_eye_has_two_visits():
    a = A.assess_trends({"right": [visit(0, iop=15)], "left": []}, RULES)
    assert a.direction == A.INSUFFICIENT and a.driven_by is None


def test_stable_at_high_tier_carries_an_explicit_caution():
    steady = [visit(i, iop=15.0) for i in range(3)]
    a = A.assess_trends({"right": steady}, RULES, current_tier="High")
    assert a.direction == A.STABLE and any("does not lower the risk tier" in n for n in a.notes)


def test_a_placeholder_threshold_still_produces_a_warning_only_when_that_signal_is_used():
    data = json.loads(A.RULES_PATH.read_text())
    data["signals"]["iop"]["mdc_status"] = "placeholder"
    custom = A.TrendRules(data=data, sha256="x")
    used = A.assess_trends({"right": [visit(0, iop=15), visit(1, iop=15)]}, custom)
    unused = A.assess_trends({"right": [visit(0, cdr=0.4), visit(1, cdr=0.4)]}, custom)
    assert any("placeholder" in w for w in used.warnings)
    assert not any("placeholder" in w for w in unused.warnings)
    assert not any("placeholder" in w for w in A.assess_trends({"right": [visit(0, iop=15), visit(1, iop=15)]}, RULES).warnings)


def test_assessment_is_pure_deterministic_and_json_serialisable():
    v = {"right": [visit(i, iop=15 + i, cdr=0.4 + 0.02 * i) for i in range(5)], "left": []}
    a, b = A.assess_trends(v, RULES), A.assess_trends(v, RULES)
    assert a.to_dict() == b.to_dict()
    json.dumps(a.to_dict())
    assert a.rules_sha256 == RULES.sha256


# ---------- rules ----------

def test_rules_file_loads_and_every_signal_declares_its_evidence_status():
    for spec in RULES.data["signals"].values():
        assert spec["mdc"] > 0 and spec["mdc_status"] in ("placeholder", "reference_value", "empirical")


@pytest.mark.parametrize("mutate,msg", [
    (lambda d: d["decision"].update(same_visit_window_days=0), "same_visit_window_days"),
    (lambda d: d["signals"].pop("iop"), "signals must be exactly"),
    (lambda d: d["signals"]["iop"].update(mdc=0), "mdc must be > 0"),
    (lambda d: d["decision"].update(min_points_trend_test=3), ">= 4"),
    (lambda d: d.update(image={"clip": [0.001, 0.999]}), "fundus-image"),
    (lambda d: d["signals"].update(image_logit=dict(d["signals"]["iop"])), "signals must be exactly"),
    (lambda d: d["signals"]["cdr"].update(mdc_status="trust_me"), "mdc_status"),
])
def test_bad_rules_fail_loudly_at_load_time(mutate, msg, tmp_path):
    data = json.loads(A.RULES_PATH.read_text())
    mutate(data)
    p = tmp_path / "bad.json"
    p.write_text(json.dumps(data))
    with pytest.raises(A.RulesError, match=msg):
        A.load_rules(p)


# ---------- agreement ----------

def test_cohens_kappa_known_values():
    assert cohens_kappa([("stable", "stable")] * 3 + [("worsening", "worsening")] * 3) == 1.0
    k = cohens_kappa([("stable", "stable"), ("stable", "worsening"), ("worsening", "stable"), ("worsening", "worsening")])
    assert math.isclose(k, 0.0)
    assert cohens_kappa([]) is None and cohens_kappa([("stable", "stable")] * 4) is None    # undefined when only one label is ever used


def test_confusion_matrix_counts():
    assert confusion([("a", "a"), ("a", "b"), ("a", "a")]) == {"a": {"a": 2, "b": 1}}
