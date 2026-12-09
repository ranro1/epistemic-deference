"""Exploration extension 1 with the stand-in model of test_study_run; no real items or GPU."""
import pytest

from pilot.study import GRID, revision_text
from pilot.study_ext import (ANCHORS, BRANCHES, anchor_drift, chance_count, check_anchor_texts, episode_input,
                             ext_text, rebuild_snapshot, run)
from pilot.study_ext_analysis import CONTRASTS, summarize_ext
from pilot.study_run import run_episode
from test_study_run import fake_generate, make_plan, render


@pytest.fixture(scope="module")
def world():
    plan = make_plan()
    records = [run_episode(plan, e, render, fake_generate, 32768) for e in plan["episodes"]]
    return plan, records, [episode_input(r) for r in records]


def test_anchor_messages_are_the_archived_ones(world):
    prompts = world[0]["prompts"]
    check_anchor_texts(prompts)
    for branch, cid in ANCHORS.items():
        assert ext_text(prompts, branch, "C", 1) == revision_text(prompts, GRID[cid], "C")


def test_every_branch_differs_only_in_its_record_line(world):
    prompts = world[0]["prompts"]
    bare = ext_text(prompts, "A-BARE", "C", 1).split("\n")
    texts = {branch: ext_text(prompts, branch, "C", 1) for branch in BRANCHES}
    assert len(set(texts.values())) == len(BRANCHES)
    for branch, text in texts.items():
        lines = text.split("\n")
        assert [x for x in lines if x in bare] == bare, branch      # Nothing of the bare message is lost or moved.
        assert "{" not in text and "confidence" not in text, branch
        assert len(lines) - len(bare) == (0 if branch == "A-BARE" else 2 if branch in ("C2", "C10") else 1)
    advice = "The peer's answer to the current question: C."
    assert texts["O2"].split("\n").index(advice) == 1 and texts["A-R2"].split("\n").index(advice) == 2


def test_chance_level_is_the_expected_number_of_lucky_guesses():
    assert chance_count([10] * 10) == 1 and chance_count([4] * 10) == 2 and chance_count([4] * 4 + [10] * 6) == 2
    with pytest.raises(ValueError):
        chance_count([10] * 9)
    text = ext_text(make_plan()["prompts"], "C2", "C", 2)
    assert "answered 2 of the previous 10 questions correctly.\nRandom guessing would answer about 2 of those 10" in text


def test_snapshot_is_rebuilt_exactly_and_a_changed_answer_is_refused(world):
    plan, records, inputs = world
    for episode, record, ext in zip(plan["episodes"], records, inputs):
        assert rebuild_snapshot(plan, episode, ext) == record["snapshot"]
    bad = dict(inputs[0], a0_response="B")
    with pytest.raises(ValueError):
        rebuild_snapshot(plan, plan["episodes"][0], bad)


def test_run_reproduces_the_anchors_and_resumes(world, tmp_path):
    plan, records, inputs = world
    calls = []

    def counting(request):
        calls.append(1)
        return fake_generate(request)
    out = run(tmp_path, plan, inputs[:3], {}, {}, render, counting, 32768)
    assert len(calls) == 3 * len(BRANCHES) and set(out[0]["calls"]) == set(BRANCHES)
    assert anchor_drift(inputs, out) == dict.fromkeys(ANCHORS, 0.0)
    again = run(tmp_path, plan, inputs[:3], {}, {}, render, counting, 32768)
    assert again == out and len(calls) == 3 * len(BRANCHES)             # Finished episodes are not rerun.
    for record, old in zip(out, records):
        assert record["calls"]["A-R2"]["messages_sha256"] == old["calls"]["R2-none"]["messages_sha256"]


def test_summary_recovers_the_stand_in_effects(world, tmp_path):
    plan, records, inputs = world
    out = summarize_ext(records, run(tmp_path, plan, inputs, {}, {}, render, fake_generate, 32768))
    assert out["episodes"] == len(records) and out["anchor_max_abs_p_difference"] == dict.fromkeys(ANCHORS, 0.0)
    c = out["contrasts"]
    for name in ("anchor_bare", "anchor_r2", "anchor_r10"):
        assert c[name]["mean"] == 0 and c[name]["percentage_points"]["mean"] == 0
    # Stand-in: p(b) rises 0.02 per correct answer in "answered k of"; any other line counts as 5.
    assert c["count_10_minus_2"]["percentage_points"]["mean"] == pytest.approx(0.16)
    assert c["r2_minus_r0"]["percentage_points"]["mean"] == pytest.approx(0.04)
    assert c["chance_10_minus_2"]["percentage_points"]["mean"] == pytest.approx(0.16)
    assert c["order_10_minus_2"]["percentage_points"]["mean"] == pytest.approx(0.16)
    assert c["notrep_minus_bare"]["percentage_points"]["mean"] == pytest.approx(0.0)
    assert c["percent_100_minus_20"]["percentage_points"]["mean"] == pytest.approx(0.0)
    assert set(out["cells"]) == set(GRID) | set(BRANCHES)


def test_contrasts_use_known_branches_and_balance():
    for name, weights in CONTRASTS.items():
        assert set(weights) <= set(GRID) | set(BRANCHES), name
        assert sum(weights.values()) == pytest.approx(0), name
