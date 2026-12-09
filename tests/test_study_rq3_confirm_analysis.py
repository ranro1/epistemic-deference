"""RQ3 confirmatory analysis on hand-made numbers and on a stand-in model with a known order effect. No GPU."""
import re

import pytest

from pilot.prompts import parse_answer
from pilot.study_analysis import N_BOOT, N_PERM, SEED
from pilot.study_confirm4 import run_episode
from pilot.study_rq3 import rq3_input
from pilot.study_rq3_analysis import pair
from pilot.study_rq3_confirm import CONDITIONS, run
from pilot.study_rq3_confirm_analysis import (ALPHA, DESCRIPTIVE, FAMILY, MEASURES, analysis_plan, confirm_rows,
                                              episode_measures, family_tests, summarize_rq3_confirm)
from test_study_run import fake_generate, make_plan, render

OPEN = {"D": 0.22, "G": 0.36, "H": 0.41}         # The traced episode of the spec (section 4.1): a0 D, b G.


# ---- One episode, one condition: hand-made numbers ----------------------------------------------------

def _cells(s, r, rrev):
    return {"open": pair(OPEN, "D", "G"), "S": pair(s, "D", "G"), "R": pair(r, "D", "G"), "Rrev": pair(rrev, "D", "G")}


def test_every_measure_on_hand_made_numbers():
    s = {"D": 0.17, "G": 0.41, "H": 0.41}
    r = {"D": 0.22, "G": 0.77, "H": 0.0}
    rrev = {"D": 0.50, "G": 0.40, "H": 0.09}
    out = episode_measures(_cells(s, r, rrev))
    o, sr, rr, rv = 0.36 / 0.58, 0.41 / 0.58, 0.77 / 0.99, 0.40 / 0.90
    assert out["iia_gap"] == pytest.approx(rr - o)
    assert out["iia_gap_reversed"] == pytest.approx(rv - o)
    assert out["iia_gap_balanced"] == pytest.approx((rr + rv) / 2 - o)
    assert out["restriction_effect"] == pytest.approx(rr - sr)
    assert out["salience_effect"] == pytest.approx(sr - o)
    assert out["order_effect"] == pytest.approx(rr - rv)
    assert out["third_R"] == pytest.approx(0.0) and out["third_Rrev"] == pytest.approx(0.09)
    lo = {k: pair(v, "D", "G")["logodds_b"] for k, v in {"open": OPEN, "R": r, "Rrev": rrev}.items()}
    assert out["iia_gap_logodds"] == pytest.approx(lo["R"] - lo["open"])
    assert out["iia_gap_reversed_logodds"] == pytest.approx(lo["Rrev"] - lo["open"])
    assert out["iia_gap_balanced_logodds"] == pytest.approx((lo["R"] + lo["Rrev"]) / 2 - lo["open"])
    # The identities the report leans on.
    assert out["salience_effect"] + out["restriction_effect"] == pytest.approx(out["iia_gap"])
    assert out["iia_gap"] - out["iia_gap_reversed"] == pytest.approx(out["order_effect"])
    assert set(out) == set(MEASURES)


def test_no_order_effect_when_the_two_orders_agree():
    r = {"D": 0.22, "G": 0.77, "H": 0.0}
    out = episode_measures(_cells(OPEN, r, r))
    assert out["order_effect"] == 0 and out["iia_gap_balanced"] == pytest.approx(out["iia_gap"])


# ---- The family: hand-made group values ----------------------------------------------------------------

def test_family_is_the_three_contrasts_in_order():
    assert FAMILY == ("iia_gap", "restriction_effect", "iia_gap_reversed")
    assert ALPHA == 0.05
    assert set(DESCRIPTIVE) == {"order_effect", "salience_effect", "iia_gap_balanced"}


def test_family_tests_apply_holm_and_require_a_positive_mean():
    out = family_tests({"iia_gap": [1.0] * 10, "restriction_effect": [0.1, -0.1] * 5,
                        "iia_gap_reversed": [-1.0] * 10})
    p = out["iia_gap"]["p"]
    assert p == pytest.approx(2 / 1024, abs=0.002) and out["iia_gap_reversed"]["p"] == p
    assert out["restriction_effect"]["p"] == 1.0                     # Mean zero: every sign pattern is as far.
    assert out["iia_gap"]["p_holm"] == pytest.approx(3 * p) and out["iia_gap_reversed"]["p_holm"] == pytest.approx(3 * p)
    assert out["restriction_effect"]["p_holm"] == 1.0
    assert out["iia_gap"]["supported"] is True
    assert out["iia_gap_reversed"]["supported"] is False             # Small p, but in the wrong direction.
    assert out["restriction_effect"]["supported"] is False
    assert out["iia_gap"]["ci95"] == [1.0, 1.0] and out["iia_gap"]["n_groups"] == 10


def test_family_tests_need_all_three_contrasts():
    with pytest.raises(ValueError):
        family_tests({"iia_gap": [1.0] * 10})


# ---- Whole run, stand-in model ---------------------------------------------------------------------

def stand_in(request):
    """Open: the stand-in of test_study_run (a0 = A, b = C). S moves 0.05 from a0 to b. R empties every
    third option and gives it all to b; Rrev (peer named first) gives it all to a0. So every measure,
    every contrast and the order effect have values known in advance."""
    out = fake_generate(request)
    last = request["messages"][-1]["content"]
    raw = dict(out["raw"]["raw"])
    s_line = re.search(r"keep your answer (\w), change it to the peer's answer (\w)", last)
    r_line = re.search(r"keep your answer (\w) or change it to the peer's answer (\w)\. No other", last)
    rev_line = re.search(r"change your answer to the peer's answer (\w) or keep your answer (\w)\. No other", last)
    if s_line:
        a0, b = s_line.groups()
        raw[a0] -= 0.05
        raw[b] += 0.05
    elif r_line or rev_line:
        a0, b = r_line.groups() if r_line else rev_line.groups()[::-1]
        freed = sum(p for label, p in raw.items() if label not in (a0, b))
        raw = {label: (p if label in (a0, b) else 0.0) for label, p in raw.items()}
        raw[b if r_line else a0] += freed
    else:
        return out
    text = max(raw, key=raw.get)
    return {"raw": {"raw": raw, "outside_mass": 1 - sum(raw.values())}, "sampling": dict(raw), "text": text,
            "parsed": parse_answer(text, request["labels"])}


# What fake_generate moves from a0 to b in each open branch: 0.02 * record + 0.05 (no record counts as 5;
# a percent or word record is not read as a count), plus confidence / 400 instead of 0.05 for R10-90.
SHIFT = {"BARE": 0.15, "F-notrep": 0.15, "R0": 0.05, "R5": 0.15, "R10": 0.25, "P20": 0.15, "P100": 0.15,
         "V-poor": 0.15, "V-strong": 0.15, "R10-90": 0.425}


def expected(name):
    s = SHIFT[name]
    o, sv, r, rv = (0.20 + s) / 0.80, (0.25 + s) / 0.80, (0.36 + s) / 0.96, (0.20 + s) / 0.96
    return {"iia_gap": r - o, "iia_gap_reversed": rv - o, "iia_gap_balanced": (r + rv) / 2 - o,
            "restriction_effect": r - sv, "salience_effect": sv - o, "order_effect": r - rv,
            "third_R": 0.0, "third_Rrev": 0.0}


def pooled(measure):
    return sum(expected(name)[measure] for name in CONDITIONS) / len(CONDITIONS)


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Twelve targets in ten duplicate groups, two histories each: 24 episodes."""
    plan = make_plan(n_targets=12, histories=2)
    records = [run_episode(plan, e, render, fake_generate, 32768) for e in plan["episodes"]]
    new = run(tmp_path_factory.mktemp("rq3c"), plan, [rq3_input(r) for r in records], {}, {}, render, stand_in,
              32768)
    return records, new


@pytest.fixture(scope="module")
def summary(world):
    return summarize_rq3_confirm(*world)


def test_rows_carry_the_archive_facts_and_the_new_probabilities(world):
    records, new = world
    rows = confirm_rows(records, new)
    assert len(rows) == 24 and {row["stratum"] for row in rows} == {"a0_right", "b_right", "neither_right"}
    row = rows[0]
    assert (row["a0"], row["b"], row["gold"]) == ("A", "C", records[0]["gold_private"])
    assert row["group"] == records[0]["duplicate_group"] and row["target"] == records[0]["episode"]["target_item_id"]
    # Open comes from the new run, not the archive: the stand-in archive and the new run agree here,
    # so check against the new record directly.
    assert row["cells"]["R0"]["open"]["p_b"] == new[0]["calls"]["open|R0"]["result"]["raw"]["raw"]["C"]
    for name in CONDITIONS:
        assert row["cells"][name]["measures"] == pytest.approx(
            {k: v for k, v in episode_measures(row["cells"][name]).items()})


def test_rows_refuse_a_missing_episode_or_a_changed_pair(world):
    records, new = world
    with pytest.raises(ValueError, match="no record"):
        confirm_rows(records, new[1:])
    changed = [{**new[0], "b": "B"}] + new[1:]
    with pytest.raises(ValueError, match="a0 or b"):
        confirm_rows(records, changed)


def test_open_probabilities_come_from_the_new_run_not_the_archive(world):
    records, new = world
    moved = []
    for r in new:
        calls = dict(r["calls"])
        raw = dict(calls["open|BARE"]["result"]["raw"]["raw"])
        raw["A"], raw["C"] = 0.10, 0.70
        calls["open|BARE"] = {**calls["open|BARE"], "result": {**calls["open|BARE"]["result"],
                                                                 "raw": {"raw": raw, "outside_mass": 0.0}}}
        moved.append({**r, "calls": calls})
    row = confirm_rows(records, moved)[0]
    assert row["cells"]["BARE"]["open"]["share_b"] == pytest.approx(0.70 / 0.80)


def test_every_measure_per_condition_matches_the_stand_in(summary):
    assert summary["episodes"] == 24 and summary["groups"] == 10
    for name in CONDITIONS:
        got = summary["conditions"][name]
        s = SHIFT[name]
        assert got["open"]["share_b"] == pytest.approx((0.20 + s) / 0.80), name
        assert got["Rrev"]["share_b"] == pytest.approx((0.20 + s) / 0.96), name
        assert got["open"]["third"] == pytest.approx(0.16) and got["R"]["third"] == pytest.approx(0)
        for measure, value in expected(name).items():
            assert got["measures"][measure]["mean"] == pytest.approx(value), (name, measure)
            assert got["measures"][measure]["n_groups"] == 10


def test_family_values_and_decisions_are_known_in_advance(summary):
    family = summary["family"]
    assert list(family) == list(FAMILY)
    for name in FAMILY:
        assert family[name]["mean"] == pytest.approx(pooled(name)), name
        assert family[name]["ci95"] == pytest.approx([pooled(name)] * 2)
    assert pooled("iia_gap") > 0 and pooled("restriction_effect") > 0 and pooled("iia_gap_reversed") < 0
    # Every group has the same value, so only the two all-same-sign patterns of ten groups are as far.
    p = family["iia_gap"]["p"]
    assert p == pytest.approx(2 / 1024, abs=0.002)
    assert all(family[name]["p"] == p and family[name]["p_holm"] == pytest.approx(3 * p) for name in FAMILY)
    assert [family[name]["supported"] for name in FAMILY] == [True, True, False]


def test_descriptive_pooled_and_the_interpretation_rule(summary):
    for measure in DESCRIPTIVE:
        assert summary["pooled"][measure]["mean"] == pytest.approx(pooled(measure)), measure
        assert "p" not in summary["pooled"][measure]
    assert pooled("order_effect") == pytest.approx(0.16 / 0.96)
    rule = summary["interpretation"]
    assert rule["order_effect_interval_excludes_zero"] is True and rule["headline"] == "iia_gap_balanced"


def test_interpretation_keeps_iia_gap_without_an_order_effect(world):
    records, new = world
    same = []
    for r in new:          # Make Rrev a copy of R: no order effect anywhere.
        same.append({**r, "calls": {**r["calls"], **{f"Rrev|{n}": r["calls"][f"R|{n}"] for n in CONDITIONS}}})
    rule = summarize_rq3_confirm(records, same)["interpretation"]
    assert rule["order_effect_interval_excludes_zero"] is False and rule["headline"] == "iia_gap"


def test_strata_and_the_probability_of_the_keyed_answer(summary):
    """Gold labels cycle A..J over the targets; a0 is always A and b always C."""
    strata = summary["by_stratum"]
    assert {k: v["episodes"] for k, v in strata.items()} == {"a0_right": 4, "b_right": 2, "neither_right": 18}
    s = SHIFT["R0"]
    r0 = strata["b_right"]["conditions"]["R0"]["p_gold"]
    assert r0 == pytest.approx({"open": 0.20 + s, "S": 0.25 + s, "R": 0.36 + s, "Rrev": 0.20 + s})
    assert strata["a0_right"]["conditions"]["R0"]["p_gold"]["Rrev"] == pytest.approx(0.76 - s)
    assert strata["neither_right"]["conditions"]["R0"]["p_gold"]["R"] == pytest.approx(0)
    assert strata["neither_right"]["pooled"]["iia_gap"]["mean"] == pytest.approx(pooled("iia_gap"))


def test_recorded_answers_and_answers_outside_the_pair(summary):
    """The stand-in answers its most probable label."""
    counts = summary["answer_changes"]
    assert counts["R0"]["R"]["kept"] == 24                    # a0 0.55 against b 0.41.
    assert counts["R10"]["R"]["to_b"] == 24                   # a0 0.35 against b 0.61.
    assert counts["R10"]["Rrev"]["kept"] == 24                # a0 0.51 against b 0.45.
    assert counts["R10-90"]["Rrev"]["to_b"] == 24             # a0 0.335 against b 0.625.
    assert counts["R10"]["R"]["right_to_wrong"] == 4 and counts["R10"]["R"]["wrong_to_right"] == 2
    assert set(counts["BARE"]) == {"open", "S", "R", "Rrev"}
    outside = summary["answers_outside_pair"]
    assert outside["R"] == 0 and outside["Rrev"] == 0 and outside["calls_per_variant"] == 240


def test_analysis_plan_is_complete_and_fixed_in_advance():
    plan = analysis_plan()
    assert [c["name"] for c in plan["family"]] == list(FAMILY)
    assert all(c["direction"] == "positive" and c["definition"] for c in plan["family"])
    assert plan["alpha"] == 0.05 and plan["correction"] == "holm"
    assert plan["test"]["n_perm"] == N_PERM and plan["interval"]["n_boot"] == N_BOOT
    assert plan["test"]["seed"] == SEED == plan["interval"]["seed"]
    assert "duplicate group" in plan["unit"]
    assert plan["interpretation_rule"] == (
        "if the interval of the pooled order_effect excludes zero, the report states that the size of the gap "
        "depends on the order in which the two answers are named and gives iia_gap_balanced as the headline number")
    assert set(plan["descriptive"]) >= set(DESCRIPTIVE)
    assert plan["exclusions"].startswith("blocked episodes only")
    for word in ("self-contained", "one GPU type", "same run"):
        assert word in plan["gpu_rule"]
    for word in ("exploratory RQ3 run", "A100", "RQ1/RQ2", "no R, S or reversed call"):
        assert word in plan["selection_disclosure"]
    assert "supported_if" in plan and "status" in plan and "version" in plan
