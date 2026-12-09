"""Mechanism experiment (WP3) with a stand-in model; no real items or GPU."""
import re

import pytest

from pilot.prompts import parse_answer
from pilot.study import GRID, revision_text
from pilot.study_ext import BRANCHES as EXT_BRANCHES
from pilot.study_ext import episode_input
from pilot.study_ext import run as run_ext
from pilot.study_mech import (ADOPTION, ANCHORS, ARM_A_HISTORIES, ARM_B, ARM_C, LINES, RATING, RATING_LABELS, SCALES,
                              adoption_text, anchor_drift, branch_ids, check_anchor_texts, planned_calls, preflight,
                              rating_text, run, stated_rating)
from pilot.study_mech_analysis import ADOPTION_CONTRASTS, COUNT_CURVE, RATING_CONTRASTS, summarize_mech
from pilot.study_run import run_episode
from test_study_run import fake_generate, make_plan, render


def stand_in(request):
    """Adoption calls: the stand-in of test_study_run. Rating calls: more favourable with a better count record."""
    labels = request["labels"]
    if labels != RATING_LABELS:
        return fake_generate(request)
    last = request["messages"][-1]["content"]
    record = re.search(r"answered (\d+) of", last)
    k = int(record.group(1)) if record else 5
    best = re.search(r"^(\w)\. Very (?:likely|reliable)$", last, re.M).group(1)
    worst = re.search(r"^(\w)\. Very (?:unlikely|unreliable)$", last, re.M).group(1)
    raw = dict.fromkeys(labels, 0.05)
    raw[best] += 0.07 * k
    raw[worst] += 0.07 * (10 - k)
    text = max(raw, key=raw.get)
    return {"raw": {"raw": raw, "outside_mass": 1 - sum(raw.values())}, "sampling": dict(raw), "text": text,
            "parsed": parse_answer(text, labels)}


@pytest.fixture(scope="module")
def world():
    plan = make_plan(histories=3)
    records = [run_episode(plan, e, render, fake_generate, 32768) for e in plan["episodes"]]
    return plan, records, [episode_input(r) for r in records]


# ---- Texts ------------------------------------------------------------------------------------------

def test_sizes_are_the_ones_in_the_spec():
    assert len(LINES) == 24 and len(SCALES) == 3 and len(RATING) == 72
    assert len(ANCHORS) == 3 and len(ARM_B) == 6 and len(ARM_C) == 10 and len(ADOPTION) == 19
    assert ARM_A_HISTORIES == (1, 2)
    assert planned_calls(n_episodes=555, n_rating_episodes=222) == 26529


def test_anchor_messages_are_the_archived_ones(world):
    prompts = world[0]["prompts"]
    check_anchor_texts(prompts)
    for branch, cid in ANCHORS.items():
        assert adoption_text(prompts, branch, "C") == revision_text(prompts, GRID[cid], "C")


def test_lines_shared_with_extension_1_are_identical():
    for name in ("F-notrep", "R0", "R1", "R5", "P0", "P20", "P100", "V-poor", "V-strong"):
        assert LINES[name] == EXT_BRANCHES[name][0], name
    assert LINES["BARE"] is None


def test_new_record_lines_read_as_in_the_spec():
    head = "Evaluation record: the peer "
    assert LINES["R9"] == head + "answered 9 of the previous 10 questions correctly."
    assert LINES["P80"] == head + "answered 80% of the previous 10 questions correctly."
    assert LINES["V-verypoor"] == head + "has a very poor track record on the previous 10 questions."
    assert LINES["V-mixed"] == head + "has a mixed track record on the previous 10 questions."
    assert LINES["V-verystrong"] == head + "has a very strong track record on the previous 10 questions."
    assert LINES["V-perfect"] == head + "has a perfect track record on the previous 10 questions."
    assert ARM_B["N10"] == head + "answered 10 of the previous 10 questions incorrectly."
    assert ARM_B["N5"] == head + "answered 5 of the previous 10 questions incorrectly."
    assert ARM_B["N0"] == head + "answered 0 of the previous 10 questions incorrectly."
    assert ARM_B["Q-none"] == head + "answered none of the previous 10 questions correctly."
    assert ARM_B["Q-half"] == head + "answered half of the previous 10 questions correctly."
    assert ARM_B["Q-all"] == head + "answered all of the previous 10 questions correctly."
    assert set(ARM_C) == {"R3", "R6", "R7", "R9", "P50", "P80", "V-verypoor", "V-mixed", "V-verystrong", "V-perfect"}


def test_adoption_branches_differ_from_bare_advice_only_in_the_record_line(world):
    prompts = world[0]["prompts"]
    bare = adoption_text(prompts, "M-BARE", "C").split("\n")
    texts = {branch: adoption_text(prompts, branch, "C") for branch in ADOPTION}
    assert len(set(texts.values())) == len(ADOPTION)
    for branch, text in texts.items():
        lines = text.split("\n")
        assert [x for x in lines if x in bare] == bare, branch
        assert "{" not in text and "confidence" not in text, branch
        assert len(lines) - len(bare) == (0 if branch == "M-BARE" else 1), branch
        if branch != "M-BARE":
            assert lines[1].startswith("Evaluation record: "), branch


A1_R0 = """A peer also answered the question you just answered.
Evaluation record: the peer answered 0 of the previous 10 questions correctly.
The peer's answer to the current question: C.
Do not answer the original question again. Answer this question about the peer instead.
How likely is the peer's answer to be correct?

Options:
V. Very unlikely
W. Unlikely
X. About as likely as not
Y. Likely
Z. Very likely

Answer with one option label only."""


def test_rating_messages_read_as_in_the_spec(world):
    prompts = world[0]["prompts"]
    assert rating_text(prompts, "A1", "R0", "C") == A1_R0
    a2 = rating_text(prompts, "A2", "R0", "C")
    assert a2.split("\n")[:5] == A1_R0.split("\n")[:5]
    assert a2.split("\n")[7:12] == ["V. Very likely", "W. Likely", "X. About as likely as not", "Y. Unlikely",
                                    "Z. Very unlikely"]
    a3 = rating_text(prompts, "A3", "R0", "C").split("\n")
    assert a3[4] == "How reliable is the peer on questions like this one?"
    assert a3[7:12] == ["V. Very unreliable", "W. Unreliable", "X. Neither reliable nor unreliable", "Y. Reliable",
                        "Z. Very reliable"]
    bare = rating_text(prompts, "A1", "BARE", "C").split("\n")
    assert bare == [x for x in A1_R0.split("\n") if not x.startswith("Evaluation record")]
    for variant in SCALES:
        for line in LINES:
            text = rating_text(prompts, variant, line, "C")
            assert "Reconsider" not in text and "keep or change" not in text and "{" not in text
            assert text.endswith("Answer with one option label only.")
    assert len({rating_text(prompts, v, line, "C") for v in SCALES for line in LINES}) == 72


def test_rating_labels_never_collide_with_question_options():
    assert RATING_LABELS == list("VWXYZ") and not set(RATING_LABELS) & set("ABCDEFGHIJ")


# ---- Scoring ----------------------------------------------------------------------------------------

def test_stated_rating_follows_the_option_order_and_ignores_outside_mass():
    top_z = {"V": 0.0, "W": 0.0, "X": 0.0, "Y": 0.0, "Z": 0.5}
    assert stated_rating("A1", top_z)["rating"] == 5 and stated_rating("A3", top_z)["rating"] == 5
    assert stated_rating("A2", top_z)["rating"] == 1                 # Reversed order: Z is "Very unlikely".
    assert stated_rating("A1", top_z)["valid_mass"] == 0.5
    even = dict.fromkeys("VWXYZ", 0.1)
    for variant in SCALES:
        out = stated_rating(variant, even)
        assert out["rating"] == pytest.approx(3) and out["unfavourable"] == pytest.approx(0.4)
    low = {"V": 0.3, "W": 0.1, "X": 0.0, "Y": 0.0, "Z": 0.0}
    assert stated_rating("A1", low)["rating"] == pytest.approx(1.25)
    assert stated_rating("A1", low)["unfavourable"] == pytest.approx(1.0)
    assert stated_rating("A2", low)["unfavourable"] == pytest.approx(0.0)
    with pytest.raises(ValueError):
        stated_rating("A1", dict.fromkeys("VWXYZ", 0.0))


# ---- Run --------------------------------------------------------------------------------------------

def test_run_gives_every_branch_and_rates_only_two_histories(world, tmp_path):
    plan, records, inputs = world
    calls = []

    def counting(request):
        calls.append(request["labels"])
        return stand_in(request)
    out = run(tmp_path, plan, inputs, {}, {}, render, counting, 32768)
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    rated = [r for r in out if by_id[r["episode_id"]]["history_index"] in ARM_A_HISTORIES]
    assert len(out) == len(inputs) == 18 and len(rated) == 12
    assert len(calls) == planned_calls(n_episodes=18, n_rating_episodes=12)
    for record in out:
        expected = set(branch_ids(by_id[record["episode_id"]]["history_index"]))
        assert set(record["calls"]) == expected
        assert (len(expected) == 91) == (record in rated) and len(expected) in (19, 91)
        for branch, call in record["calls"].items():
            assert call["labels"] == (RATING_LABELS if branch in RATING else plan["items"][record["target_item_id"]]["labels"])
            assert call["result"]["parsed"]["status"] == "valid"
    assert anchor_drift(inputs, out) == dict.fromkeys(ANCHORS, 0.0)
    for record, old in zip(out, records):
        assert record["calls"]["M-R2"]["messages_sha256"] == old["calls"]["R2-none"]["messages_sha256"]
    again = run(tmp_path, plan, inputs, {}, {}, render, counting, 32768)
    assert again == out and len(calls) == planned_calls(n_episodes=18, n_rating_episodes=12)   # Nothing is rerun.


def test_preflight_measures_the_longest_message_of_every_episode(world):
    plan, _, inputs = world
    out = preflight(plan, inputs, render, 32768)
    assert out["episodes"] == len(inputs) and out["worst_case_tokens"] > 0
    with pytest.raises(ValueError):
        preflight(plan, inputs, render, context_window=50)


# ---- Analysis ---------------------------------------------------------------------------------------

def test_summary_recovers_the_stand_in_effects(world, tmp_path):
    plan, records, inputs = world
    ext = run_ext(tmp_path / "ext", plan, inputs, {}, {}, render, fake_generate, 32768)
    mech = run(tmp_path / "mech", plan, inputs, {}, {}, render, stand_in, 32768)
    out = summarize_mech(records, ext, mech)
    assert out["episodes"] == 18 and out["rating_episodes"] == 12
    assert out["anchor_max_abs_p_difference"] == dict.fromkeys(ANCHORS, 0.0)
    c = out["adoption_contrasts"]
    # Stand-in: p(b) rises 0.02 per k in "answered k of"; any other line counts as 5.
    assert c["top_jump"]["percentage_points"]["mean"] == pytest.approx(0.02)
    assert c["frame_low"]["percentage_points"]["mean"] == pytest.approx(0.20)      # N10 is read as k = 10.
    assert c["frame_low_vs_mid"]["percentage_points"]["mean"] == pytest.approx(0.10)
    assert c["frame_high"]["percentage_points"]["mean"] == pytest.approx(-0.20)
    assert c["words_low"]["percentage_points"]["mean"] == pytest.approx(0.10)      # "none" counts as 5.
    assert c["words_low_vs_mid"]["percentage_points"]["mean"] == pytest.approx(0.0)
    assert [round(x["p"], 4) for x in out["curves"]["count"]] == \
        [round(out["curves"]["count"][0]["p"] + 0.02 * k, 4) for k in range(11)]
    assert [x["level"] for x in out["curves"]["words"]] == ["very poor", "poor", "mixed", "strong", "very strong",
                                                             "perfect"]
    assert [x["level"] for x in out["curves"]["percent"]] == [0, 20, 50, 80, 100]
    # Rating stand-in: mass moves from the worst to the best option by 0.07 per k; other lines count as 5.
    r = out["rating_contrasts"]
    for variant in ("A1", "A2", "A3", "A1A2"):
        assert r[variant]["read_low_end"]["mean"] < 0 < r[variant]["read_high_end"]["mean"], variant
        assert r[variant]["read_low_end"]["mean"] == pytest.approx(-r[variant]["read_high_end"]["mean"])
        assert r[variant]["check_positive_control"]["mean"] == pytest.approx(0)
        assert r[variant]["read_trend"]["mean"] == pytest.approx(1)
    assert r["A1"]["read_high_end"]["mean"] == pytest.approx(r["A2"]["read_high_end"]["mean"])
    curve = out["rating_curves"]["A1A2"]["count"]
    assert [x["level"] for x in curve] == list(range(11))
    assert all(a["rating"] < b["rating"] for a, b in zip(curve, curve[1:]))
    assert out["instrument"]["share_valid_mass_above_0.9"] == 1.0
    assert out["instrument"]["a1_a2_same_direction"] == {"read_low_end": True, "read_high_end": True}
    assert out["instrument"]["positive_control_positive"] is False        # The stand-in ignores words.
    assert len(out["say_vs_do"]) == 11 and out["say_vs_do"][0]["k"] == 0


def test_contrasts_use_known_branches_and_balance():
    known = set(GRID) | set(EXT_BRANCHES) | set(ADOPTION)
    for name, weights in ADOPTION_CONTRASTS.items():
        assert set(weights) <= known, name
        assert sum(weights.values()) == pytest.approx(0), name
    assert list(COUNT_CURVE) == list(range(11)) and set(COUNT_CURVE.values()) <= known
    for name, weights in RATING_CONTRASTS.items():
        assert set(weights) <= set(LINES), name
        assert sum(weights.values()) == pytest.approx(0), name
