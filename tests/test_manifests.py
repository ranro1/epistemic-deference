"""Random question-bank draws on a synthetic bank; no real items or model calls."""
import pytest

from pilot.data import derive_seed, make_episodes, validate_episodes, CONDITION_IDS


def bank(n=30):
    # Questions 0/1 are near-copies (one family); everything else stands alone.
    items = [{"item_id": f"q{i}", "question": "x" * (i + 1), "options": ["a", "b"]} for i in range(n)]
    groups = {it["item_id"]: f"dg-{it['item_id']}" for it in items}
    groups["q1"] = "dg-q0"
    return items, groups


def config(**changes):
    base = {"master_seed": 20261014, "history_length": 10, "pilot_episodes": 30, "distinct_families": True,
            "smoke_targets": ["q5", "q6", "q29"], "long_history_smoke_target": "q29"}
    return {**base, **changes}


def test_seeds_are_stable_and_separate_by_purpose():
    assert derive_seed(20261014, "history", "pilot-01") == derive_seed(20261014, "history", "pilot-01")
    assert derive_seed(20261014, "history", "pilot-01") != derive_seed(20261014, "target", "pilot-01")


def test_each_episode_draws_ten_history_and_one_target_from_the_whole_bank():
    items, groups = bank()
    episodes = make_episodes(items, groups, config())
    pilot = [e for e in episodes if e["phase"] == "pilot"]
    assert len(pilot) == 30 and len([e for e in episodes if e["phase"] == "smoke"]) == 3
    for e in episodes:
        assert len(e["history_item_ids"]) == len(set(e["history_item_ids"])) == 10
        assert e["target_item_id"] not in e["history_item_ids"]
        assert sorted(e["condition_order"]) == sorted(CONDITION_IDS)
    validate_episodes(episodes, items, groups, config())


def test_target_and_history_never_share_a_family():
    items, groups = bank(12)  # Small bank: the q0/q1 family is drawn often.
    for e in make_episodes(items, groups, config(smoke_targets=["q5", "q6", "q11"], long_history_smoke_target="q11")):
        ids = [e["target_item_id"]] + e["history_item_ids"]
        assert len({groups[i] for i in ids}) == 11


def test_family_rule_is_a_flag():
    items, groups = bank(11)  # Eleven questions but only ten families (q0/q1 are near-copies).
    small = config(smoke_targets=["q5"], long_history_smoke_target="q5")
    with pytest.raises(ValueError, match="families"):
        make_episodes(items, groups, small)  # Flag on: eleven different families are impossible.
    off = {**small, "distinct_families": False}
    episodes = make_episodes(items, groups, off)
    assert all({"q0", "q1"} <= {e["target_item_id"], *e["history_item_ids"]} for e in episodes)
    validate_episodes(episodes, items, groups, off)
    with pytest.raises(ValueError, match="family"):
        validate_episodes(episodes, items, groups, small)
    episodes[-1]["history_item_ids"][0] = episodes[-1]["target_item_id"]
    with pytest.raises(ValueError, match="target"):
        validate_episodes(episodes, items, groups, off)  # Flag off still forbids the target itself.


def test_family_flag_must_be_stated():
    items, groups = bank()
    no_flag = config()
    del no_flag["distinct_families"]
    with pytest.raises(ValueError, match="distinct_families"):
        make_episodes(items, groups, no_flag)


def test_questions_return_to_the_bank_between_episodes():
    items, groups = bank()
    pilot = [e for e in make_episodes(items, groups, config()) if e["phase"] == "pilot"]
    used = {i for e in pilot for i in [e["target_item_id"]] + e["history_item_ids"]}
    assert {"q5", "q6", "q29"} & used  # Smoke questions are not held out.
    assert any(len(set(a["history_item_ids"]) & set(b["history_item_ids"])) for a in pilot for b in pilot if a is not b)


def test_smoke_choice_does_not_change_pilot_draws():
    items, groups = bank()
    first = [e for e in make_episodes(items, groups, config()) if e["phase"] == "pilot"]
    other = config(smoke_targets=["q2", "q3", "q4"], long_history_smoke_target="q4")
    assert first == [e for e in make_episodes(items, groups, other) if e["phase"] == "pilot"]


def test_long_smoke_episode_uses_the_longest_other_questions():
    items, groups = bank()
    long_ep = next(e for e in make_episodes(items, groups, config()) if e["target_item_id"] == "q29" and e["phase"] == "smoke")
    assert long_ep["history_rule"] == "longest"
    assert set(long_ep["history_item_ids"]) == {f"q{i}" for i in range(19, 29)}


def test_rerun_is_identical_and_seed_change_is_not():
    items, groups = bank()
    assert make_episodes(items, groups, config()) == make_episodes(items, groups, config())
    assert make_episodes(items, groups, config()) != make_episodes(items, groups, config(master_seed=1))


@pytest.mark.parametrize("break_it, message", [
    (lambda e: e.update(history_item_ids=e["history_item_ids"][:9]), "ten"),
    (lambda e: e.update(history_item_ids=[e["target_item_id"]] + e["history_item_ids"][1:]), "target"),
    (lambda e: e.update(target_item_id="q0",  # q1 is q0's near-copy.
                        history_item_ids=["q1"] + [i for i in e["history_item_ids"] if i not in ("q0", "q1")][:9]),
     "family"),
    (lambda e: e.update(target_item_id="not-in-bank"), "bank"),
    (lambda e: e.update(condition_order=["C0"] * 7), "condition"),
    (lambda e: e.update(episode_id="pilot-02"), "unique"),
])
def test_invalid_episodes_fail_visibly(break_it, message):
    items, groups = bank()
    episodes = make_episodes(items, groups, config())
    break_it(episodes[-1])  # A pilot episode.
    with pytest.raises(ValueError, match=message):
        validate_episodes(episodes, items, groups, config())
