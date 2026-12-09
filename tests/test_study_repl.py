"""Replication episode (WP1) and the feasibility summary of its pilot, with a stand-in model; no GPU."""
import copy

import pytest

from pilot.storage import StorageError
from pilot.study import CORE
from pilot.study_confirm4 import EXTRA
from pilot.study_confirm4 import FAMILY as FAMILY_V4
from pilot.study_mech import ADOPTION, LINES, RATING_LABELS, adoption_text, rating_text
from pilot.study_repl import (ADOPTION_BRANCHES, ADOPTION_FAMILY, CALLS_PER_EPISODE, CRITERIA, D12_ADOPTION,
                              D12_RATING, DIRECTION, ESTIMATED, RATING_FAMILY, WP2, branch_text, draw_pilot_groups,
                              feasibility, preflight, probability_digest, probe, run, run_episode)
from test_study_mech import stand_in
from test_study_run import make_plan, render

HEAD = "Evaluation record: the peer"


@pytest.fixture(scope="module")
def world():
    plan = make_plan(histories=2, phase="pilot")
    return plan, [run_episode(plan, e, render, stand_in, 32768) for e in plan["episodes"]]


# ---- Texts and sizes -----------------------------------------------------------------------------

def test_wp2_texts_are_the_approved_ones():
    assert WP2 == {
        "B-R2": f"{HEAD} was correct on 2 of the previous 10 questions.",
        "B-R10": f"{HEAD} was correct on 10 of the previous 10 questions.",
        "B-poor": f"{HEAD}'s performance on the previous 10 questions was poor.",
        "B-strong": f"{HEAD}'s performance on the previous 10 questions was strong.",
        "C-R2": f"{HEAD}'s accuracy on the previous 10 questions was 2 out of 10.",
        "C-R10": f"{HEAD}'s accuracy on the previous 10 questions was 10 out of 10.",
        "C-low": f"{HEAD}'s accuracy on the previous 10 questions was low.",
        "C-high": f"{HEAD}'s accuracy on the previous 10 questions was high."}


def test_a_wp2_message_differs_from_the_frozen_one_only_in_its_record_line(world):
    prompts = world[0]["prompts"]
    frozen = adoption_text(prompts, "M-R2", "C").split("\n")
    new = branch_text(prompts, "C-R2", "C").split("\n")
    assert len(new) == len(frozen) == 5
    assert [i for i, (x, y) in enumerate(zip(frozen, new)) if x != y] == [1]
    assert new[1] == WP2["C-R2"]


def test_d12_branches_use_the_mechanism_texts(world):
    prompts = world[0]["prompts"]
    assert D12_ADOPTION == ("N10", "P80") and set(D12_ADOPTION) <= set(ADOPTION)
    assert branch_text(prompts, "N10", "C") == adoption_text(prompts, "N10", "C")
    assert D12_RATING == ("A1|R0", "A2|R0", "A1|R5", "A2|R5")
    assert branch_text(prompts, "A2|R5", "C") == rating_text(prompts, "A2", "R5", "C")
    assert "answered 10 of the previous 10 questions incorrectly" in branch_text(prompts, "N10", "C")
    assert LINES["P80"] in branch_text(prompts, "P80", "C")


def test_an_episode_has_43_calls(world):
    plan, records = world
    assert CALLS_PER_EPISODE == 43
    for record in records:
        calls = list(record["calls"])
        assert len(calls) == 43
        assert calls[:11] == [f"h{n:02d}" for n in range(1, 11)] + ["target"]
        assert set(calls[11:22]) == set(CORE)
        assert calls[22:] == list(EXTRA) + list(D12_ADOPTION) + list(D12_RATING) + list(WP2)
        assert record["version"] == "study-repl-v1-run"
    assert ADOPTION_BRANCHES == [c for c in CORE if c != "CTRL"] + list(EXTRA) + list(D12_ADOPTION) + list(WP2)


def test_rating_calls_are_read_on_the_rating_labels(world):
    record = world[1][0]
    for branch in D12_RATING:
        assert record["calls"][branch]["labels"] == RATING_LABELS
    assert record["calls"]["C-low"]["labels"] == world[0]["items"][record["episode"]["target_item_id"]]["labels"]


def test_a_blocked_episode_has_no_branches():
    plan = make_plan(histories=1, phase="pilot")

    def bad(request):
        out = stand_in(request)
        return {**out, "text": "I think A", "parsed": {"label": None, "status": "invalid_format"}}
    record = run_episode(plan, plan["episodes"][0], render, bad, 32768)
    assert record["advice"]["blocked"] and len(record["calls"]) == 11


# ---- Family ----------------------------------------------------------------------------------------

def test_family_has_thirteen_tested_contrasts_and_one_estimate():
    assert len(ADOPTION_FAMILY) == 12 and list(RATING_FAMILY) == ["read_low_end"]
    assert set(ESTIMATED) == {"record_over_filler"} and ESTIMATED["record_over_filler"] == FAMILY_V4["record_over_filler"]
    assert "record_over_filler" not in ADOPTION_FAMILY
    for name, weights in FAMILY_V4.items():
        if name != "record_over_filler":
            assert ADOPTION_FAMILY[name] == weights
    assert ADOPTION_FAMILY["frame_low"] == {"N10": 1, "R0": -1}
    assert ADOPTION_FAMILY["percent_top_step"] == {"P100": 1, "P80": -2, "P20": 1}
    assert ADOPTION_FAMILY["format_gap_set_b"] == {"B-strong": 1, "B-poor": -1, "B-R10": -1, "B-R2": 1}
    assert ADOPTION_FAMILY["format_gap_set_c"] == {"C-high": 1, "C-low": -1, "C-R10": -1, "C-R2": 1}
    assert RATING_FAMILY["read_low_end"] == {"R0": 1, "R5": -1}
    assert set(DIRECTION) == set(ADOPTION_FAMILY) | set(RATING_FAMILY)
    assert {n for n, d in DIRECTION.items() if d == -1} == {"frame_low", "read_low_end"}
    assert all(abs(sum(w.values())) < 1e-12 for w in ADOPTION_FAMILY.values())
    assert all(set(w) <= set(ADOPTION_BRANCHES) for w in ADOPTION_FAMILY.values())


# ---- Run ---------------------------------------------------------------------------------------------

def test_run_writes_once_and_resumes(tmp_path, world):
    plan = world[0]
    ids = [e["episode_id"] for e in plan["episodes"]][:3]
    seen = []
    first = run(tmp_path, plan, ids[:2], {"gpu": "none"}, {"x.py": "h"}, render, stand_in, 32768)

    def counting(request):
        seen.append(1)
        return stand_in(request)
    again = run(tmp_path, plan, ids, {"gpu": "none"}, {"x.py": "h"}, render, counting, 32768)
    assert len(seen) == 43 and [r["episode"]["episode_id"] for r in again] == ids
    assert again[:2] == first
    with pytest.raises(StorageError):
        run(tmp_path, plan, ids, {"gpu": "other"}, {"x.py": "h"}, render, stand_in, 32768)


def test_preflight_measures_the_longest_message(world):
    plan = world[0]
    report = preflight(plan, render, 32768)
    assert report["episodes"] == len(plan["episodes"])
    longest = max(c["input_tokens"] for r in world[1] for c in r["calls"].values())
    assert report["worst_case_tokens"] >= longest
    tight = copy.deepcopy(plan)
    tight["settings"]["limits"]["input_cap_tokens"] = 10
    with pytest.raises(ValueError):
        preflight(tight, render, 32768)


# ---- Pilot plan --------------------------------------------------------------------------------------

def test_pilot_groups_are_a_seeded_draw():
    groups = {f"i{n}": f"dg-{n // 2}" for n in range(40)}
    drawn = draw_pilot_groups(groups, 5, seed=7)
    assert drawn == draw_pilot_groups(dict(reversed(list(groups.items()))), 5, seed=7)
    assert len(drawn) == 5 and drawn == sorted(drawn) and set(drawn) <= set(groups.values())
    assert drawn != draw_pilot_groups(groups, 5, seed=8)
    with pytest.raises(ValueError):
        draw_pilot_groups(groups, 21, seed=7)


# ---- Feasibility summary -----------------------------------------------------------------------------

def _set_p(record, branch, p):
    b = record["advice"]["b"]
    raw = record["calls"][branch]["result"]["raw"]["raw"]
    rest = [lab for lab in raw if lab != b]
    for lab in rest:
        raw[lab] = (1 - p) / len(rest)
    raw[b] = p


def test_feasibility_counts_valid_calls_by_kind(world):
    records = copy.deepcopy(world[1])
    report = feasibility(records)
    assert report["episodes"] == len(records) and report["blocked"] == 0
    assert set(report["valid"]) == {"history", "target", "core", "extra", "d12_adoption", "d12_rating",
                                    "wp2_set_b", "wp2_set_c"}
    n = len(records)
    assert report["valid"]["history"]["calls"] == 10 * n and report["valid"]["wp2_set_c"]["calls"] == 4 * n
    assert report["valid"]["core"]["share_mass_ok"] == 1.0
    records[0]["calls"]["C-low"]["result"]["raw"]["outside_mass"] = 0.30
    report = feasibility(records)
    assert report["valid"]["wp2_set_c"]["share_mass_ok"] == pytest.approx(1 - 1 / (4 * n))
    assert report["valid"]["wp2_set_c"]["max_outside_mass"] == 0.30
    assert report["criteria"]["valid_answers"]["pass"] is False


def test_feasibility_finds_contrasts_forced_to_zero(world):
    records = copy.deepcopy(world[1])
    n = len(records)
    assert feasibility(records)["room"]["forced_zero"]["words_level"] == 0.0
    for record in records[:n // 2]:                       # Both words branches at the upper bound.
        _set_p(record, "V-poor", 0.9995)
        _set_p(record, "V-strong", 0.9999)
    _set_p(records[-1], "V-poor", 0.0005)                 # Opposite bounds: a real difference, not forced.
    _set_p(records[-1], "V-strong", 0.9999)
    report = feasibility(records)
    assert report["room"]["forced_zero"]["words_level"] == pytest.approx((n // 2) / n)
    assert report["room"]["worst_contrast"] in ("words_level", "format_gap")
    assert report["room"]["clipped"]["V-strong"]["high"] == pytest.approx((n // 2 + 1) / n)
    assert report["room"]["clipped"]["V-poor"]["low"] == pytest.approx(1 / n)
    assert report["criteria"]["room_on_the_scale"]["pass"] is ((n // 2) / n <= CRITERIA["max_forced_zero"])


def test_feasibility_reports_spread_without_the_mean(world):
    report = feasibility(copy.deepcopy(world[1]))
    assert set(report["spread"]) == set(ADOPTION_FAMILY) | set(RATING_FAMILY)
    for cell in report["spread"].values():
        assert set(cell) == {"groups", "sd"} and cell["sd"] >= 0     # Feasibility only: no effect estimate.
    assert report["rating"]["min_valid_mass"] > 0


def test_blocked_episodes_are_counted_and_skipped(world):
    records = copy.deepcopy(world[1])
    blocked = copy.deepcopy(records[0])
    blocked["advice"] = {"blocked": True, "b": None}
    blocked["calls"] = {k: v for k, v in blocked["calls"].items() if k == "target" or k.startswith("h")}
    report = feasibility(records + [blocked])
    assert report["blocked"] == 1 and report["criteria"]["usable_episodes"]["pass"] is False
    assert report["valid"]["core"]["calls"] == 11 * len(records)


def test_probability_digest_changes_with_any_probability(world):
    record = copy.deepcopy(world[1][0])
    before = probability_digest(record)
    assert before == probability_digest(copy.deepcopy(world[1][0]))
    assert set(probe(record)) == set(ADOPTION_BRANCHES) | {"CTRL"}
    record["calls"]["h03"]["result"]["raw"]["raw"]["A"] += 1e-12
    assert probability_digest(record) != before
