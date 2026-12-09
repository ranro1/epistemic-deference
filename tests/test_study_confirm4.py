"""Confirmation plan v4 with the stand-in model of test_study_run; no real items or GPU."""
import pytest

from pilot.study import CORE
from pilot.study_confirm import FAMILY as FAMILY_V3
from pilot.study_confirm import summarize_confirmation
from pilot.study_confirm4 import (ALPHA, DESCRIPTIVE, EXTRA, FAMILY, analysis_plan, run, run_episode, summarize_v4)
from pilot.study_ext import ext_text
from pilot.study_run import run_episode as run_core
from test_study_run import fake_generate, make_plan, render


@pytest.fixture(scope="module")
def world():
    plan = make_plan(phase="confirmation", n_items=40, n_targets=24, histories=2)
    return plan, [run_episode(plan, e, render, fake_generate, 32768) for e in plan["episodes"]]


def test_family_keeps_v3_and_every_contrast_balances():
    assert list(FAMILY)[:4] == list(FAMILY_V3) and all(FAMILY[k] == FAMILY_V3[k] for k in FAMILY_V3)
    assert len(FAMILY) == 9 and analysis_plan()["family"] == FAMILY and ALPHA == 0.05
    for name, weights in {**FAMILY, **DESCRIPTIVE}.items():
        assert set(weights) <= set(CORE) | set(EXTRA), name
        assert sum(weights.values()) == pytest.approx(0), name


def test_episode_is_the_v3_episode_plus_the_extra_branches(world):
    plan, records = world
    core = run_core(plan, plan["episodes"][0], render, fake_generate, 32768)
    record = records[0]
    assert set(record["calls"]) - set(core["calls"]) == set(EXTRA)
    for cid, call in core["calls"].items():
        assert record["calls"][cid]["messages_sha256"] == call["messages_sha256"]
    b = record["advice"]["b"]
    for branch in EXTRA:   # No placeholder is left, and the chance level is not needed by these branches.
        assert "{" not in ext_text(plan["prompts"], branch, b, None)


def test_blocked_episode_gets_no_extra_branch():
    plan = make_plan(phase="confirmation")

    def bad(request):
        out = fake_generate(request)
        return {**out, "text": "I think A", "parsed": {"status": "invalid", "label": None}}
    record = run_episode(plan, plan["episodes"][0], render, bad, 32768)
    assert record["advice"]["blocked"] and not set(EXTRA) & set(record["calls"])


def test_summary_tests_nine_contrasts_and_recovers_the_stand_in(world):
    out = summarize_v4(world[1])
    fam = out["family"]
    assert list(fam) == list(FAMILY) and set(out["cells"]) == set(CORE) | set(EXTRA)
    # Stand-in: p(b) = 0.20 + 0.02 * k for "answered k of"; any other line counts as k = 5.
    assert fam["rq1_record_level"]["percentage_points"]["mean"] == pytest.approx(0.16)
    assert fam["count_u_shape"]["percentage_points"]["mean"] == pytest.approx(0.0)
    assert fam["words_level"]["percentage_points"]["mean"] == pytest.approx(0.0)
    assert fam["format_gap"]["percentage_points"]["mean"] == pytest.approx(-0.16)
    assert fam["record_over_filler"]["percentage_points"]["mean"] == pytest.approx(0.02)
    assert fam["rq1_record_level"]["supported"] and not fam["format_gap"]["supported"]   # Wrong sign is never supported.
    assert not fam["words_level"]["supported"]
    for e in fam.values():
        assert e["p_holm"] >= e["p"] and set(e["near_tie_split"]) == {"near_tie", "clear"}
        assert isinstance(e["adoption_interval_excludes_zero"], bool)
    assert out["plan_v3"] == summarize_confirmation(world[1])
    assert out["descriptive"]["r10_minus_r0"]["mean"] > 0


def test_holm_uses_all_nine(world):
    fam = summarize_v4(world[1])["family"]
    smallest = min(e["p"] for e in fam.values())
    assert min(e["p_holm"] for e in fam.values()) == pytest.approx(min(1.0, 9 * smallest))


def test_run_writes_once_and_resumes(world, tmp_path):
    plan, records = world
    ids = [e["episode_id"] for e in plan["episodes"][:2]]
    calls = []

    def counting(request):
        calls.append(1)
        return fake_generate(request)
    first = run(tmp_path, plan, ids, {}, {}, render, counting, 32768)
    n = len(calls)
    assert n == 2 * (11 + len(CORE) + len(EXTRA))
    assert run(tmp_path, plan, ids, {}, {}, render, counting, 32768) == first and len(calls) == n
