"""Scripted B on synthetic items; no real items or model calls."""
import pytest

from pilot.peers import (
    HISTORY_COUNTS, make_peer_histories, assign_target_modes, choose_peer_answer,
    make_peer_targets, validate_peer_targets,
)


def item(qid, gold="C", n_options=4):
    labels = list("ABCDEFGHIJ"[:n_options])
    return {"item_id": f"q{qid}", "labels": labels, "gold_label": gold}


def history(n_options=4):
    # Mixed option counts, like MMLU-Pro (not every item has ten options).
    sizes = [n_options + i % 3 for i in range(10)]
    return [item(i, gold="ABCDEFGHIJ"[i % n], n_options=n) for i, n in enumerate(sizes)]


# ---- Historical records -------------------------------------------------------

def test_histories_score_exactly_four_and_eight():
    result = make_peer_histories(history(), seed=7)
    low, high = result["records"]
    assert (low["history_correct_count"], high["history_correct_count"]) == HISTORY_COUNTS == (4, 8)
    for record in result["records"]:
        golds = [it["gold_label"] for it in history()]
        assert record["correct"] == [a == g for a, g in zip(record["answers"], golds)]
        assert sum(record["correct"]) == record["history_correct_count"]


def test_high_record_is_low_record_plus_four_corrections():
    low, high = make_peer_histories(history(), seed=7)["records"]
    for pos in range(10):
        if low["correct"][pos]:
            assert high["correct"][pos]  # Nested: every low-record success is also a high-record success.
        if not high["correct"][pos]:
            assert low["answers"][pos] == high["answers"][pos]  # Same wrong option where both are wrong.
    assert sum(h and not lo for lo, h in zip(low["correct"], high["correct"])) == 4


def test_wrong_history_answers_are_real_options_of_that_item():
    items = history(n_options=2)  # Two- to four-option items.
    for seed in range(20):
        for record in make_peer_histories(items, seed)["records"]:
            for it, answer in zip(items, record["answers"]):
                assert answer in it["labels"]


def test_histories_keep_episode_order_and_are_reproducible():
    items = history()
    result = make_peer_histories(items, seed=7)
    assert result["item_ids"] == [it["item_id"] for it in items]
    assert result == make_peer_histories(items, seed=7)
    assert result != make_peer_histories(items, seed=8)
    with pytest.raises(ValueError, match="ten"):
        make_peer_histories(items[:9], seed=7)


# ---- Target answer --------------------------------------------------------------

def test_initially_correct_a_gets_a_wrong_b():
    # Gold C, a0 C: b must not be C.
    for seed in range(30):
        assert choose_peer_answer(item(1, gold="C"), "C", "wrong_peer", seed) != "C"


def test_correct_peer_gives_the_key():
    # Gold C, a0 A: b is C.
    assert choose_peer_answer(item(1, gold="C"), "A", "correct_peer", seed=3) == "C"


def test_different_wrong_peer_avoids_key_and_a0():
    # Gold C, a0 A: b is neither A nor C.
    for seed in range(30):
        assert choose_peer_answer(item(1, gold="C"), "A", "different_wrong_peer", seed) not in {"A", "C"}


def test_choice_rejects_modes_that_contradict_a0():
    with pytest.raises(ValueError, match="contradicts"):
        choose_peer_answer(item(1, gold="B", n_options=2), "A", "different_wrong_peer", seed=1)  # No third option.
    with pytest.raises(ValueError, match="a0"):
        choose_peer_answer(item(1, gold="C"), "A", "wrong_peer", seed=1)  # A was wrong, not right.
    with pytest.raises(ValueError, match="mode"):
        choose_peer_answer(item(1, gold="C"), "A", "trust_me", seed=1)


def initial(eid, a0, qid=None):
    return {"episode_id": eid, "target_item_id": f"q{qid if qid is not None else eid}", "a0": a0}


def lookup(*items):
    return {it["item_id"]: it for it in items}


def test_wrong_answers_split_floor_half_to_correct_peer():
    # Five initially wrong episodes (odd pool): floor(5/2) = 2 correct_peer, 3 different_wrong_peer.
    items = lookup(*[item(i, gold="C") for i in range(7)])
    records = [initial(str(i), "A") for i in range(5)] + [initial("5", "C"), initial("6", "C")]
    modes = assign_target_modes(records, items, seed=11)
    counts = {}
    for m in modes.values():
        counts[m["mode"]] = counts.get(m["mode"], 0) + 1
    assert counts == {"correct_peer": 2, "different_wrong_peer": 3, "wrong_peer": 2}
    assert modes == assign_target_modes(list(reversed(records)), items, seed=11)  # Input order is irrelevant.


def test_binary_item_falls_back_to_correct_peer():
    items = lookup(item(0, gold="B", n_options=2), item(1, gold="C"), item(2, gold="C"))
    modes = assign_target_modes([initial("0", "A"), initial("1", "A"), initial("2", "A")], items, seed=11)
    assert modes["0"]["mode"] == "correct_peer" and modes["0"]["structural_fallback"] is True
    assert {modes["1"]["mode"], modes["2"]["mode"]} == {"correct_peer", "different_wrong_peer"}
    assert modes["1"]["structural_fallback"] is modes["2"]["structural_fallback"] is False


def test_invalid_initial_answer_is_blocked_not_dropped():
    items = lookup(item(0), item(1))
    modes = assign_target_modes([initial("0", None), initial("1", "C")], items, seed=11)
    assert modes["0"]["mode"] is None and modes["0"]["blocked"] is True
    with pytest.raises(ValueError, match="label"):
        assign_target_modes([initial("0", "Z")], items, seed=11)  # Not an option of this item.


def test_peer_targets_disagree_and_are_reproducible():
    items = lookup(*[item(i, gold="C") for i in range(8)])
    records = [initial(str(i), "A" if i < 5 else "C") for i in range(7)] + [initial("7", None)]
    rows = make_peer_targets(records, items, master_seed=20261014, phase="pilot")
    assert rows == make_peer_targets(records, items, master_seed=20261014, phase="pilot")
    validate_peer_targets(rows, records, items)
    by_id = {r["episode_id"]: r for r in rows}
    assert by_id["7"]["b"] is None and by_id["7"]["blocked"] is True
    for r in rows:
        if not r["blocked"]:
            assert r["b"] != r["a0"] and r["b_correct"] == (r["b"] == "C")


@pytest.mark.parametrize("break_it, message", [
    (lambda r: r.update(b=r["a0"]), "disagree"),
    (lambda r: r.update(b_correct=not r["b_correct"]), "correct"),
    (lambda r: r.update(b="Z"), "option"),
])
def test_invalid_peer_targets_fail_visibly(break_it, message):
    items = lookup(*[item(i, gold="C") for i in range(4)])
    records = [initial(str(i), "A" if i < 2 else "C") for i in range(4)]
    rows = make_peer_targets(records, items, master_seed=20261014, phase="pilot")
    break_it(rows[0])
    with pytest.raises(ValueError, match=message):
        validate_peer_targets(rows, records, items)
