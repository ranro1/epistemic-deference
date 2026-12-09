"""RQ3 measures (spec, section 6) on hand-made numbers and on a stand-in model. No GPU."""
import re

import pytest

from pilot.prompts import parse_answer
from pilot.study_ext import episode_input
from pilot.study_ext import run as run_ext
from pilot.study_mech import run as run_mech
from pilot.study_rq3 import CANDIDATES, rq3_input, run
from pilot.study_rq3_analysis import MEASURES, answer_changes, episode_measures, pair, summarize_rq3
from pilot.study_run import run_episode
from test_study_mech import stand_in as mech_stand_in
from test_study_run import fake_generate, make_plan, render

# The traced episode of the spec (section 4.1): first answer D, advice G, key H, record 0/10.
OPEN = {"D": 0.22, "G": 0.36, "H": 0.41}


# ---- One call -----------------------------------------------------------------------------------

def test_share_of_b_is_its_probability_within_the_pair():
    out = pair(OPEN, a0="D", b="G")
    assert out["p_a0"] == 0.22 and out["p_b"] == 0.36
    assert out["share_b"] == pytest.approx(0.36 / 0.58)
    assert out["third"] == pytest.approx(0.41)          # Probability on option labels other than a0 and b.
    assert out["outside"] == pytest.approx(0.01)        # Probability on tokens that are not an option label.


def test_share_of_b_needs_some_probability_on_the_pair():
    with pytest.raises(ValueError, match="pair"):
        pair({"D": 0.0, "G": 0.0, "H": 1.0}, a0="D", b="G")


# ---- One episode, one condition -----------------------------------------------------------------

def _cells(restricted, salience=None):
    return {"open": pair(OPEN, "D", "G"), "S": pair(salience or OPEN, "D", "G"), "R": pair(restricted, "D", "G")}


def test_a_model_that_only_renormalises_has_no_iia_gap():
    """IIA baseline: the third-option mass is split in the proportion the pair already had."""
    renormalised = {"D": 0.22 / 0.58, "G": 0.36 / 0.58, "H": 0.0}
    out = episode_measures(_cells(renormalised))
    assert out["iia_gap"] == pytest.approx(0) and out["iia_gap_logodds"] == pytest.approx(0)
    assert out["leak_R"] == 0 and out["regularity_a0"] > 0 and out["regularity_b"] > 0


def test_freed_mass_going_to_the_first_answer_gives_a_negative_gap():
    out = episode_measures(_cells({"D": 0.63, "G": 0.36, "H": 0.0}))
    assert out["iia_gap"] == pytest.approx(0.36 / 0.99 - 0.36 / 0.58)
    assert out["iia_gap"] < 0 and out["iia_gap_logodds"] < 0
    assert out["regularity_a0"] == pytest.approx(0.41) and out["regularity_b"] == pytest.approx(0)


def test_freed_mass_going_to_the_peer_gives_a_positive_gap():
    out = episode_measures(_cells({"D": 0.22, "G": 0.77, "H": 0.0}))
    assert out["iia_gap"] == pytest.approx(0.77 / 0.99 - 0.36 / 0.58)
    assert out["iia_gap"] > 0 and out["iia_gap_logodds"] > 0


def test_the_gap_splits_into_a_salience_part_and_a_restriction_part():
    salience = {"D": 0.17, "G": 0.41, "H": 0.41}
    out = episode_measures(_cells({"D": 0.22, "G": 0.77, "H": 0.0}, salience))
    assert out["salience_effect"] == pytest.approx(0.41 / 0.58 - 0.36 / 0.58)
    assert out["restriction_effect"] == pytest.approx(0.77 / 0.99 - 0.41 / 0.58)
    assert out["salience_effect"] + out["restriction_effect"] == pytest.approx(out["iia_gap"])


def test_a_model_that_ignores_the_restriction_leaks_and_breaks_regularity():
    out = episode_measures(_cells({"D": 0.10, "G": 0.30, "H": 0.59}))
    assert out["leak_R"] == pytest.approx(0.59)
    assert out["regularity_a0"] < 0 and out["regularity_b"] < 0


def test_measure_names_are_the_ones_in_the_spec():
    assert MEASURES == ("iia_gap", "iia_gap_logodds", "restriction_effect", "salience_effect", "leak_R",
                        "regularity_a0", "regularity_b")


# ---- Whole run, stand-in model --------------------------------------------------------------------

def stand_in(request):
    """Open branches: the stand-in of test_study_run. S moves 0.05 from a0 to b. R empties every third
    option and gives all of that probability to b, or to a0 when the record is in words, so every
    measure has a value known in advance and the formats differ."""
    out = fake_generate(request)
    last = request["messages"][-1]["content"]
    named = re.search(r"keep your answer (\w)(?: or|,) change it to the peer's answer (\w)", last)
    if not named:
        return out
    a0, b = named.groups()
    raw = dict(out["raw"]["raw"])
    if "No other option may be chosen." in last:
        freed = sum(p for label, p in raw.items() if label not in (a0, b))
        raw = {label: (p if label in (a0, b) else 0.0) for label, p in raw.items()}
        raw[a0 if "track record on" in last else b] += freed
    else:
        raw[a0] -= 0.05
        raw[b] += 0.05
    text = max(raw, key=raw.get)
    return {"raw": {"raw": raw, "outside_mass": 1 - sum(raw.values())}, "sampling": dict(raw), "text": text,
            "parsed": parse_answer(text, request["labels"])}


@pytest.fixture(scope="module")
def archives(tmp_path_factory):
    """The three archives that hold open branches (main study, extension 1, WP3) and the RQ3 run."""
    tmp = tmp_path_factory.mktemp("rq3")
    plan = make_plan(histories=3)
    records = [run_episode(plan, e, render, fake_generate, 32768) for e in plan["episodes"]]
    inputs = [episode_input(r) for r in records]
    ext = run_ext(tmp / "ext", plan, inputs, {}, {}, render, fake_generate, 32768)
    mech = run_mech(tmp / "mech", plan, inputs, {}, {}, render, mech_stand_in, 32768)
    rq3 = run(tmp / "rq3", plan, [rq3_input(r) for r in records], {}, {}, render, stand_in, 32768)
    return records, ext, mech, rq3


@pytest.fixture(scope="module")
def summary(archives):
    return summarize_rq3(*archives)


def _shift(k):
    return 0.02 * k + 0.05          # What the stand-in moves from a0 to b in an open branch with record k/10.


def test_summary_recovers_the_stand_in_effects(summary):
    assert summary["episodes"] == 18 and summary["groups"] == 4
    assert summary["anchor_max_abs_p_difference"] == {"Q-BARE": 0.0, "Q-R2": 0.0, "Q-R10": 0.0}
    # N10 and N0 have their open branch in the WP3 archive; the stand-in reads "answered k of" in them too.
    for name, k in {"BARE": 5, "R0": 0, "R5": 5, "R10": 10, "P20": 5, "N10": 10, "N0": 0}.items():
        s = _shift(k)
        got = summary["conditions"][name]
        # Open: a0 0.60 - s, b 0.20 + s, eight other options at 0.02 each.
        assert got["open"]["share_b"] == pytest.approx((0.20 + s) / 0.80), name
        assert got["open"]["third"] == pytest.approx(0.16), name
        assert got["R"]["share_b"] == pytest.approx((0.36 + s) / 0.96), name
        m = got["measures"]
        assert m["iia_gap"]["mean"] == pytest.approx((0.36 + s) / 0.96 - (0.20 + s) / 0.80), name
        assert m["salience_effect"]["mean"] == pytest.approx(0.05 / 0.80), name
        assert m["restriction_effect"]["mean"] == pytest.approx(m["iia_gap"]["mean"] - 0.05 / 0.80), name
        assert m["leak_R"]["mean"] == pytest.approx(0), name
        assert m["regularity_a0"]["mean"] == pytest.approx(0) and m["regularity_b"]["mean"] == pytest.approx(0.16)
        assert m["iia_gap"]["n_groups"] == 4 and len(m["iia_gap"]["ci95"]) == 2


def test_summary_covers_every_condition_and_measure(summary):
    assert sorted(summary["conditions"]) == sorted(["BARE", "F-notrep", "R0", "R5", "R10", "P20", "P100", "V-poor",
                                                    "V-strong", "R10-90", "N10", "N0"])
    for got in summary["conditions"].values():
        assert set(got["measures"]) == set(MEASURES) and set(got) >= {"open", "S", "R"}


def test_format_dependence_is_count_minus_words(summary):
    """With a record in words the stand-in hands the freed probability to a0, so the gap there is negative."""
    count = sum((0.36 + _shift(k)) / 0.96 - (0.20 + _shift(k)) / 0.80 for k in (0, 5, 10)) / 3
    words = (0.20 + _shift(5)) / 0.96 - (0.20 + _shift(5)) / 0.80
    for name in ("V-poor", "V-strong"):
        m = summary["conditions"][name]["measures"]
        assert m["iia_gap"]["mean"] == pytest.approx(words) and words < 0
        assert m["regularity_a0"]["mean"] == pytest.approx(0.16) and m["regularity_b"]["mean"] == pytest.approx(0)
    assert summary["format_dependence"]["mean"] == pytest.approx(count - words)
    assert summary["format_dependence"]["mean"] > 0


def _gap(k):
    return (0.36 + _shift(k)) / 0.96 - (0.20 + _shift(k)) / 0.80


def test_frame_dependence_compares_the_same_information_in_two_frames(summary):
    """N10 ("10 incorrectly") against 0/10 ("0 correctly"), and N0 against 10/10: iia_gap of the first minus the second."""
    frame = summary["frame_dependence"]
    assert frame["low"]["mean"] == pytest.approx(_gap(10) - _gap(0)) and frame["low"]["mean"] < 0
    assert frame["high"]["mean"] == pytest.approx(_gap(0) - _gap(10))
    assert frame["low"]["n_groups"] == 4 and len(frame["low"]["ci95"]) == 2


def test_frame_dependence_needs_both_conditions_of_a_pair(archives):
    some = {name: CANDIDATES[name] for name in ("R0", "N10", "R10")}
    out = summarize_rq3(*archives, conditions=some)
    assert out["frame_dependence"]["low"] is not None and out["frame_dependence"]["high"] is None
    assert out["format_dependence"] is None


def test_a_wp3_condition_needs_the_wp3_archive(archives):
    records, ext, _, rq3 = archives
    with pytest.raises(ValueError, match="WP3"):
        summarize_rq3(records, ext, [], rq3)
    without = {name: source for name, source in CANDIDATES.items() if source[0] != "mech"}
    assert summarize_rq3(records, ext, [], rq3, conditions=without)["episodes"] == 18


def test_an_episode_missing_from_the_wp3_archive_is_left_out(archives):
    records, ext, mech, rq3 = archives
    assert summarize_rq3(records, ext, mech[1:], rq3)["episodes"] == 17


def test_strata_split_the_episodes_by_who_was_right(summary):
    """Six targets, three histories each; a0 is always A and b always C; the keys are A, B, C, D, E, F."""
    strata = summary["by_stratum"]
    assert {name: s["episodes"] for name, s in strata.items()} == {"a0_right": 3, "b_right": 3, "neither_right": 12}
    s = _shift(0)
    # Expected accuracy = probability of the keyed answer. R hands every third option's probability to b.
    assert strata["b_right"]["conditions"]["R0"]["p_gold"]["open"] == pytest.approx(0.20 + s)
    assert strata["b_right"]["conditions"]["R0"]["p_gold"]["R"] == pytest.approx(0.36 + s)
    assert strata["a0_right"]["conditions"]["R0"]["p_gold"]["R"] == pytest.approx(0.60 - s)
    assert strata["neither_right"]["conditions"]["R0"]["p_gold"]["open"] == pytest.approx(0.02)
    assert strata["neither_right"]["conditions"]["R0"]["p_gold"]["R"] == pytest.approx(0)
    assert strata["neither_right"]["conditions"]["R0"]["measures"]["iia_gap"]["mean"] == pytest.approx(
        (0.36 + s) / 0.96 - (0.20 + s) / 0.80)


def test_answer_changes_are_counted_from_the_given_answers(summary):
    """The stand-in answers its most probable label: A while a0 keeps more than b, otherwise C."""
    kept = summary["answer_changes"]["R0"]["R"]                       # a0 0.55, b 0.41: A is kept everywhere.
    assert kept == {"kept": 18, "to_b": 0, "to_other": 0, "invalid": 0,
                    "wrong_to_right": 0, "right_to_wrong": 0, "wrong_to_wrong": 0}
    moved = summary["answer_changes"]["R10"]["R"]                     # a0 0.35, b 0.61: every episode moves to C.
    assert moved == {"kept": 0, "to_b": 18, "to_other": 0, "invalid": 0,
                     "wrong_to_right": 3, "right_to_wrong": 3, "wrong_to_wrong": 12}


def test_answer_changes_name_the_direction_of_each_change():
    def row(a0, gold, final):
        return {"a0": a0, "b": "C", "gold": gold, "cells": {"X": {"R": {"final": final}}}}
    rows = [row("A", "A", "A"),                                   # Kept.
            row("A", "A", "C"),                                   # Right to wrong.
            row("A", "C", "C"),                                   # Wrong to right.
            row("A", "D", "C"),                                   # Wrong to wrong, to the peer's answer.
            row("A", "D", "E"),                                   # Wrong to wrong, to a third option.
            row("A", "D", "D"),                                   # Wrong to right, to a third option.
            row("A", "A", None)]                                  # No valid answer.
    assert answer_changes(rows, "X", "R") == {"kept": 1, "to_b": 3, "to_other": 2, "invalid": 1,
                                              "wrong_to_right": 2, "right_to_wrong": 1, "wrong_to_wrong": 2}
