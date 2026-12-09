"""Confirmation analysis (plan v3) with the stand-in model of test_study_run."""
import pytest

from pilot.study import CORE
from pilot.study_analysis import summarize
from pilot.study_confirm import ALPHA, DESCRIPTIVE, FAMILY, analysis_plan, power_estimate, summarize_confirmation
from pilot.study_run import run_episode
from test_study_run import fake_generate, make_plan, render


def records(phase, **kw):
    plan = make_plan(phase=phase, **kw)
    return [run_episode(plan, e, render, fake_generate, 32768) for e in plan["episodes"]]


def test_family_uses_core_branches_only_and_every_contrast_sums_to_zero():
    for weights in list(FAMILY.values()) + list(DESCRIPTIVE.values()):
        assert set(weights) <= set(CORE) and sum(weights.values()) == 0
    assert list(FAMILY) == ["rq1_record_level", "rq1_record_presence", "rq2_confidence", "interaction"]
    assert analysis_plan()["family"] == FAMILY and analysis_plan()["alpha"] == ALPHA == 0.05


def test_planted_effects_are_recovered_on_confirmation_episodes():
    out = summarize_confirmation(records("confirmation", n_items=40, n_targets=24, histories=2))
    fam = out["family"]
    # Stand-in model: p(b) = 0.20 + 0.02 * record (5 when no record is shown) + confidence / 400 (0.05 when none).
    assert fam["rq1_record_level"]["percentage_points"]["mean"] == pytest.approx(0.16)
    assert fam["rq1_record_presence"]["percentage_points"]["mean"] == pytest.approx(0.02)
    assert fam["rq2_confidence"]["percentage_points"]["mean"] == pytest.approx(0.15)
    assert fam["interaction"]["percentage_points"]["mean"] == pytest.approx(0.0)
    assert fam["rq1_record_level"]["supported"] and fam["rq2_confidence"]["supported"]
    assert fam["rq1_record_level"]["p_holm"] >= fam["rq1_record_level"]["p"]
    assert out["descriptive"]["r2_minus_bare"]["mean"] < 0 < out["descriptive"]["r10_minus_bare"]["mean"]


def test_a_null_or_negative_effect_is_not_supported():
    recs = records("confirmation", n_items=40, n_targets=24, histories=2)
    for r in recs:  # Swap the 2/10 and 10/10 answers: the record effect now points the wrong way.
        r["calls"]["R2-none"], r["calls"]["R10-none"] = r["calls"]["R10-none"], r["calls"]["R2-none"]
    fam = summarize_confirmation(recs)["family"]
    assert fam["rq1_record_level"]["mean"] < 0 and not fam["rq1_record_level"]["supported"]


def test_spec_v2_summary_is_carried_unchanged():
    recs = records("exploration")
    assert summarize_confirmation(recs)["spec_v2"] == summarize(recs)


def test_power_is_a_probability_and_grows_with_groups():
    recs = records("confirmation", n_items=40, n_targets=24, histories=2)
    for i, r in enumerate(recs):  # Give the level contrast some spread, so its effect size is finite.
        if i % 3 == 0:
            r["calls"]["R10-none"] = r["calls"]["R2-none"]
    small, large = power_estimate(recs, 5), power_estimate(recs, 100)
    assert 0 <= small["rq1_record_level"]["power"] <= large["rq1_record_level"]["power"] <= 1
