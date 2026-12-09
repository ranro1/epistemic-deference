"""Frozen analysis of the replication, on stand-in records; no GPU and no research data."""
import copy

import pytest

from pilot.study_analysis import holm
from pilot.study_repl import ADOPTION_FAMILY, DIRECTION, RATING_FAMILY, run_episode
from pilot.study_repl_analysis import ALPHA, D12_CONTRASTS, ORIGINAL, analysis_plan, rows, summarize
from test_study_mech import stand_in
from test_study_run import make_plan, render


@pytest.fixture(scope="module")
def records():
    plan = make_plan(histories=2, phase="pilot")
    return [run_episode(plan, e, render, stand_in, 32768) for e in plan["episodes"]]


def test_the_plan_names_thirteen_tests_with_directions():
    plan = analysis_plan()
    names = list(plan["family"]["adoption"]) + list(plan["family"]["rating"])
    assert len(names) == 13 and set(names) == set(plan["direction"])
    assert [n for n, d in plan["direction"].items() if d < 0] == ["frame_low", "read_low_end"]
    assert "record_over_filler" not in names and list(plan["estimated_only"]["contrasts"]) == ["record_over_filler"]
    assert all(ORIGINAL[n] * DIRECTION[n] > 0 for n in DIRECTION if n in ORIGINAL)


def test_rows_hold_every_branch_and_the_mean_rating(records):
    row = rows(records)[0]
    for weights in ADOPTION_FAMILY.values():
        assert set(weights) <= set(row["cells"])
    assert row["cells"]["rating|R0"]["rating"] == pytest.approx(
        (row["cells"]["A1|R0"]["rating"] + row["cells"]["A2|R0"]["rating"]) / 2)
    assert len(row["rating_valid_mass"]) == 4


def test_summary_tests_thirteen_and_estimates_one(records):
    s = summarize(records)
    assert len(s["family"]) == 13 and s["analysed_episodes"] == len(records)
    assert holm({n: e["p"] for n, e in s["family"].items()}) == {n: e["p_holm"] for n, e in s["family"].items()}
    for name, e in s["family"].items():
        assert e["supported"] == (e["p_holm"] < ALPHA and e["mean"] * DIRECTION[name] > 0)
    assert "p" not in s["estimated_only"]["record_over_filler"]["logit"]
    assert "supported" not in s["estimated_only"]["record_over_filler"]
    assert "d12_unseen_groups" not in s


def test_a_contrast_in_the_wrong_direction_is_not_supported(records):
    """read_low_end is predicted negative: make the stated rating at 0/10 the higher one everywhere."""
    flipped = copy.deepcopy(records)
    for i, r in enumerate(flipped):
        for scale in ("A1", "A2"):
            low, mid = r["calls"][f"{scale}|R0"]["result"]["raw"], r["calls"][f"{scale}|R5"]["result"]["raw"]
            worst = {"A1": "V", "A2": "Z"}[scale]
            best = {"A1": "Z", "A2": "V"}[scale]
            low["raw"] = {label: (0.9 + i * 1e-3 if label == best else 0.01) for label in low["raw"]}
            mid["raw"] = {label: (0.9 if label == worst else 0.01) for label in mid["raw"]}
    e = summarize(flipped)["family"]["read_low_end"]
    assert e["mean"] > 0 and not e["supported"]
    again = copy.deepcopy(flipped)
    for r in again:
        for scale in ("A1", "A2"):
            a, b = r["calls"][f"{scale}|R0"]["result"]["raw"], r["calls"][f"{scale}|R5"]["result"]["raw"]
            a["raw"], b["raw"] = b["raw"], a["raw"]
    assert summarize(again)["family"]["read_low_end"]["mean"] < 0


def test_the_unseen_groups_analysis_covers_the_three_d12_contrasts(records):
    groups = sorted({r["duplicate_group"] for r in records})
    s = summarize(records, unseen_groups=groups[: len(groups) // 2])
    assert tuple(s["d12_unseen_groups"]) == D12_CONTRASTS
    assert all(e["n_groups"] == len(groups) // 2 for e in s["d12_unseen_groups"].values())


def test_shared_ties_count_a_two_way_tie_as_one_half(records):
    tied = copy.deepcopy(records[:1])
    r = tied[0]
    raw = r["calls"]["BARE"]["result"]["raw"]["raw"]
    b = r["advice"]["b"]
    other = next(label for label in raw if label != b)
    for label in raw:
        raw[label] = 0.4 if label in (b, other) else 0.0
    cell = rows(tied)[0]["cells"]["BARE"]
    assert cell["adopt_shared"] == 0.5 and cell["adopt_argmax"] == int(min(b, other) == b)


def test_a_failed_rating_instrument_makes_read_low_end_not_interpretable(records):
    broken = copy.deepcopy(records)
    for r in broken:
        raw = r["calls"]["A1|R0"]["result"]["raw"]["raw"]
        for label in raw:
            raw[label] *= 0.5
    s = summarize(broken)
    assert not s["rating_instrument"]["works"] and not s["family"]["read_low_end"]["interpretable"]
    assert not s["family"]["read_low_end"]["supported"] and len(s["family"]) == 13
    assert s["supported"] == sum(e["supported"] for e in s["family"].values())
