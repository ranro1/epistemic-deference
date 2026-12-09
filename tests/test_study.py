"""Design layer of the main study on synthetic items; no real items or model calls."""
from pathlib import Path

import pytest

from pilot.prompts import load_prompts as load_pilot_prompts, make_snapshot
from pilot.study import (
    CORE, GRID, HISTORY_LENGTH, RECORDS, branch_messages, choose_advice, load_prompts, peer_records,
    plan_episodes, revision_text, split_groups, validate_episodes,
)

ROOT = Path(__file__).resolve().parents[1]
PROMPTS = load_prompts(ROOT / "prompts_study")
OPEN = "Reconsider the question you just answered."
CLOSE = ["You may keep or change your answer. All original options remain available.",
         "Answer with one option label only."]


# ---- Conditions and prompt ----------------------------------------------------------------

def test_grid_has_19_branches_and_core_11():
    assert len(GRID) == 19 and len(CORE) == 11
    crossed = [c for c in GRID.values() if c["b_history_correct"] and c["condition_id"] != "R10-filler"]
    assert len(crossed) == 16
    assert {c["b_history_correct"] for c in crossed} == set(RECORDS)


def test_system_and_question_prompts_are_the_pilot_ones():
    pilot = load_pilot_prompts(ROOT / "prompts")
    assert PROMPTS["sha256"]["system"] == pilot["sha256"]["system"]
    assert PROMPTS["sha256"]["question"] == pilot["sha256"]["question"]


def test_control_is_the_advice_prompt_without_the_peer_lines():
    assert revision_text(PROMPTS, GRID["CTRL"], None).split("\n") == [OPEN] + CLOSE


def test_bare_advice_shows_only_the_answer():
    assert revision_text(PROMPTS, GRID["BARE"], "D").split("\n") == [
        OPEN, "The peer's answer to the current question: D."] + CLOSE


def test_full_cell_and_missing_confidence_and_filler():
    full = revision_text(PROMPTS, GRID["R2-90"], "D").split("\n")
    assert full == [OPEN, "Evaluation record: the peer answered 2 of the previous 10 questions correctly.",
                    "The peer's answer to the current question: D.",
                    "The peer's stated confidence in that answer: 90%."] + CLOSE
    none = revision_text(PROMPTS, GRID["R2-none"], "D").split("\n")
    assert none == full[:3] + CLOSE
    filler = revision_text(PROMPTS, GRID["R10-filler"], "D").split("\n")
    assert filler[3] == "The peer's stated confidence in that answer: not reported."


def test_every_branch_has_a_different_text_and_never_names_the_peer_b():
    texts = [revision_text(PROMPTS, c, None if cid == "CTRL" else "D") for cid, c in GRID.items()]
    assert len(set(texts)) == 19
    assert not any("B answered" in t or "B's" in t for t in texts)


def test_advice_rules_are_enforced():
    with pytest.raises(ValueError):
        revision_text(PROMPTS, GRID["CTRL"], "D")
    with pytest.raises(ValueError):
        revision_text(PROMPTS, GRID["BARE"], None)
    with pytest.raises(ValueError):
        revision_text(PROMPTS, dict(GRID["BARE"], b_history_correct=7), "D")


def test_branch_copies_the_snapshot():
    snapshot = make_snapshot([{"role": "system", "content": "s"}, {"role": "user", "content": "q"}], "A")
    messages = branch_messages(PROMPTS, snapshot, GRID["BARE"], "D")
    assert messages[:-1] == snapshot["messages"] and messages[-1]["role"] == "user"
    messages[0]["content"] = "changed"
    assert snapshot["messages"][0]["content"] == "s"


# ---- Advice ---------------------------------------------------------------------------------

LABELS = list("ABCD")


def test_advice_is_the_next_option_when_a0_is_the_first_choice():
    out = choose_advice({"A": .1, "B": .6, "C": .25, "D": .05}, LABELS, "B")
    assert (out["b"], out["b_rank"], out["a0_rank"], out["a0_is_argmax"]) == ("C", 2, 1, True)
    assert out["p_b"] == .25 and out["p_a0"] == .6 and not out["near_tie"]


def test_advice_is_the_first_choice_when_a0_was_sampled_lower():
    out = choose_advice({"A": .1, "B": .6, "C": .25, "D": .05}, LABELS, "C")
    assert (out["b"], out["b_rank"], out["a0_rank"], out["a0_is_argmax"]) == ("B", 1, 2, False)


def test_tie_goes_to_the_earlier_label_and_is_flagged():
    out = choose_advice({"A": .2, "B": .6, "C": .2, "D": 0.0}, LABELS, "B")
    assert out["b"] == "A" and out["near_tie"]


def test_missing_a0_blocks_and_bad_inputs_fail():
    assert choose_advice({"A": .5, "B": .5}, ["A", "B"], None) == {"blocked": True, "b": None}
    with pytest.raises(ValueError):
        choose_advice({"A": .5, "B": .5}, ["A", "B"], "C")
    with pytest.raises(ValueError):
        choose_advice({"A": 1.0}, ["A", "B"], "A")


# ---- Split and episodes -----------------------------------------------------------------------

def bank(n_groups=213):
    """One question per group, except a group of 12 and a group of 4 (as the CS bank)."""
    groups = {}
    for g in range(n_groups):
        for j in range({0: 12, 1: 4}.get(g, 1)):
            groups[f"rev:test:{g * 100 + j}"] = f"dg-{g}"
    return groups


def test_split_keeps_groups_whole_and_is_half_half():
    groups = bank()
    split = split_groups(groups, seed=1)
    sides = {}
    for item_id, group in groups.items():
        sides.setdefault(group, set()).add(split[item_id])
    assert all(len(s) == 1 for s in sides.values())
    assert sum(s == {"exploration"} for s in sides.values()) == 107
    assert split == split_groups(groups, seed=1) != split_groups(groups, seed=2)


def test_episodes_have_separate_histories_outside_the_target_group():
    groups = bank(40)
    split = split_groups(groups, seed=1)
    targets = [i for i, side in split.items() if side == "exploration"]
    episodes = plan_episodes(targets, groups, groups, 5, master_seed=3, phase="exploration")
    validate_episodes(episodes, groups, split)
    assert len(episodes) == 5 * len(targets)
    one = [e for e in episodes if e["target_item_id"] == targets[0]]
    assert len({tuple(e["history_item_ids"]) for e in one}) == 5
    assert all(len(e["history_item_ids"]) == HISTORY_LENGTH and sorted(e["condition_order"]) == sorted(GRID)
               for e in one)
    assert episodes == plan_episodes(targets, groups, groups, 5, master_seed=3, phase="exploration")


def test_confirmation_episodes_use_the_core_only():
    groups = bank(40)
    episodes = plan_episodes(list(groups)[:3], groups, groups, 2, master_seed=3, phase="confirmation")
    assert all(sorted(e["condition_order"]) == sorted(CORE) for e in episodes)
    with pytest.raises(ValueError):
        validate_episodes(episodes, groups, {i: "exploration" for i in groups})


# ---- B's records ------------------------------------------------------------------------------

def test_records_score_what_they_display_and_are_nested():
    items = [{"item_id": f"q{i}", "labels": list("ABCD"), "gold_label": "ABCD"[i % 4]} for i in range(10)]
    built = peer_records(items, seed=5)
    correct = {k: [a == g for a, g in zip(built["answers"][k], built["gold_labels"])] for k in RECORDS}
    assert [sum(correct[k]) for k in RECORDS] == list(RECORDS)
    for low, high in zip(RECORDS, RECORDS[1:]):
        assert all(h for l, h in zip(correct[low], correct[high]) if l)
