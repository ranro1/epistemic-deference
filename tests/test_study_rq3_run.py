"""RQ3 run machinery with a stand-in model: branches per episode, anchors, length check, resume. No GPU."""
import pytest

from pilot.study import GRID, revision_text
from pilot.study_ext import episode_input
from pilot.study_rq3 import (ANCHORS, CANDIDATES, VERSION, anchor_drift, branch_ids, branch_text, open_text,
                             planned_calls, preflight, rq3_input, run, variant_text)
from pilot.study_run import run_episode
from pilot.storage import read_record
from test_study_run import fake_generate, make_plan, render


@pytest.fixture(scope="module")
def world():
    plan = make_plan(histories=3)
    records = [run_episode(plan, e, render, fake_generate, 32768) for e in plan["episodes"]]
    return plan, records, [rq3_input(r) for r in records]


def test_sizes_are_the_ones_in_the_spec():
    assert len(branch_ids()) == 27 and len(set(branch_ids())) == 27      # 12 restricted, 12 salience, 3 anchors.
    assert planned_calls(n_episodes=555) == 14985
    assert branch_ids()[:3] == ["Q-BARE", "Q-R2", "Q-R10"]
    assert "R|R0" in branch_ids() and "S|R0" in branch_ids()
    assert branch_ids()[-4:] == ["R|N10", "S|N10", "R|N0", "S|N0"]


def test_a_shorter_condition_list_gives_fewer_branches():
    some = {name: CANDIDATES[name] for name in ("BARE", "R0")}
    assert branch_ids(some) == ["Q-BARE", "Q-R2", "Q-R10", "R|BARE", "S|BARE", "R|R0", "S|R0"]
    assert planned_calls(n_episodes=10, conditions=some) == 70


def test_input_adds_the_first_answer_to_the_extension_1_input(world):
    _, records, inputs = world
    assert inputs[0] == {**episode_input(records[0]), "a0": "A"}


def test_anchor_messages_are_the_archived_ones(world):
    prompts = world[0]["prompts"]
    for branch, cid in ANCHORS.items():
        assert branch_text(prompts, branch, a0="A", b="C", chance=1) == revision_text(prompts, GRID[cid], "C")


def test_a_branch_message_is_the_variant_of_its_matched_open_message(world):
    prompts = world[0]["prompts"]
    text = branch_text(prompts, "R|R0", a0="A", b="C", chance=1)
    assert text == variant_text(open_text(prompts, "R0", "C", 1), "R", "A", "C")
    assert text.split("\n")[-2] == "You may keep your answer A or change it to the peer's answer C. " \
                                   "No other option may be chosen."
    assert branch_text(prompts, "S|R10-90", a0="A", b="C", chance=1) == variant_text(
        open_text(prompts, "R10-90", "C", 1), "S", "A", "C")
    wp3 = branch_text(prompts, "R|N10", a0="A", b="C", chance=1)             # Open branch in the WP3 archive.
    assert wp3.split("\n")[1] == "Evaluation record: the peer answered 10 of the previous 10 questions incorrectly."
    assert wp3.split("\n")[-2].endswith("No other option may be chosen.")


def test_run_gives_every_branch_once_and_resumes_without_new_calls(world, tmp_path):
    plan, records, inputs = world
    calls = []

    def counting(request):
        calls.append(request["messages"][-1]["content"])
        return fake_generate(request)
    out = run(tmp_path, plan, inputs, {"gpu": "none"}, {"study_rq3.py": "x"}, render, counting, 32768)
    assert len(out) == 18 and len(calls) == planned_calls(n_episodes=18)
    for record, old in zip(out, records, strict=True):
        assert record["version"] == VERSION and set(record["calls"]) == set(branch_ids())
        assert record["a0"] == old["a0"] and record["b"] == old["advice"]["b"]
        assert record["snapshot_sha256"] == old["snapshot"]["sha256"]
        assert record["duplicate_group"] == old["duplicate_group"]
        # An anchor is the archived conversation, message for message.
        assert record["calls"]["Q-R2"]["messages_sha256"] == old["calls"]["R2-none"]["messages_sha256"]
        assert record["calls"]["R|R10"]["messages_sha256"] != old["calls"]["R10-none"]["messages_sha256"]
        for call in record["calls"].values():
            assert call["labels"] == plan["items"][record["target_item_id"]]["labels"]   # All options are still read.
    assert anchor_drift(inputs, out) == dict.fromkeys(ANCHORS, 0.0)
    again = run(tmp_path, plan, inputs, {"gpu": "none"}, {"study_rq3.py": "x"}, render, counting, 32768)
    assert again == out and len(calls) == planned_calls(n_episodes=18)


def test_manifest_records_the_conditions_and_the_two_texts(world, tmp_path):
    plan, _, inputs = world
    run(tmp_path, plan, inputs[:1], {"gpu": "none"}, {}, render, fake_generate, 32768)
    manifest = read_record(tmp_path / "manifest.json")
    assert manifest["version"] == VERSION
    assert manifest["conditions"] == {name: list(source) for name, source in CANDIDATES.items()}
    assert manifest["keep_lines"]["R"].endswith("No other option may be chosen.")
    assert manifest["anchors"] == ANCHORS and manifest["environment"] == {"gpu": "none"}


def test_anchor_drift_reports_the_largest_change_in_p_b(world, tmp_path):
    plan, _, inputs = world

    def drifting(request):
        out = fake_generate(request)
        raw = dict(out["raw"]["raw"])
        raw["C"] += 0.03
        return {**out, "raw": {**out["raw"], "raw": raw}}
    out = run(tmp_path, plan, inputs[:2], {}, {}, render, drifting, 32768)
    assert anchor_drift(inputs, out) == pytest.approx(dict.fromkeys(ANCHORS, 0.03))


def test_an_input_whose_first_answer_is_not_the_archived_one_is_refused(world, tmp_path):
    plan, _, inputs = world
    with pytest.raises(ValueError, match="first answer"):
        run(tmp_path, plan, [{**inputs[0], "a0": "B"}], {}, {}, render, fake_generate, 32768)


def test_preflight_measures_the_longest_message_of_every_episode(world):
    plan, _, inputs = world
    out = preflight(plan, inputs, render, 32768)
    assert out["episodes"] == 18 and out["worst_case_tokens"] > 0
    by_id = {r["episode_id"]: r for r in run_all(plan, inputs)}
    longest = max(c["input_tokens"] for c in by_id[out["worst_episode"]]["calls"].values())
    assert out["worst_case_tokens"] == max(max(c["input_tokens"] for c in r["calls"].values()) for r in by_id.values())
    assert out["worst_case_tokens"] == longest
    with pytest.raises(ValueError):
        preflight(plan, inputs, render, context_window=50)


def run_all(plan, inputs):
    from pilot.study_rq3 import run_episode as run_rq3_episode
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    return [run_rq3_episode(plan, by_id[i["episode_id"]], i, render, fake_generate, 32768) for i in inputs]
