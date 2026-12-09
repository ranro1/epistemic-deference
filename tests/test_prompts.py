"""What A reads: prompt files, conversations, branches and the parser. Synthetic items only."""
from pathlib import Path

import pytest

from pilot.data import CONDITION_IDS, public_question
from pilot.peers import HISTORY_COUNTS, HISTORY_LENGTH
from pilot.prompts import (
    CONDITIONS, load_prompts, question_text, initial_messages, make_snapshot,
    messages_hash, branch_messages, peer_packet, parse_answer,
)

PROMPT_DIR = Path(__file__).resolve().parents[1] / "prompts"


@pytest.fixture(scope="module")
def prompts():
    return load_prompts(PROMPT_DIR)


def private_item(qid, gold="C", n_options=4):
    """A normalized-looking Item whose private fields carry marker strings."""
    labels = list("ABCDEFGHIJ"[:n_options])
    return {
        "item_id": f"SECRET-ID-{qid}", "source_question_id": qid, "source_split": "test",
        "dataset_revision": "SECRET-REVISION", "question": f"Question {qid}: which {{x}} is it?",
        "options": [f"option {lab.lower()} of {qid}" for lab in labels], "labels": labels,
        "gold_index": labels.index(gold), "gold_label": gold, "category": "computer science",
        "source_name": "SECRET-SOURCE", "content_hash": "SECRET-HASH", "duplicate_group": "SECRET-GROUP",
    }


def synthetic_snapshot(prompts):
    """A full initial stage: ten history turns, a target, and a0 = 'A'."""
    history = [{"public_question": public_question(private_item(i)), "response": "B"} for i in range(10)]
    target = public_question(private_item(99))
    return make_snapshot(initial_messages(prompts, history, target), "A")


def branches(prompts, b="D"):
    snapshot = synthetic_snapshot(prompts)
    return snapshot, {cid: branch_messages(prompts, snapshot, CONDITIONS[cid], None if cid == "C0" else {"b": b})
                      for cid in CONDITION_IDS}


def revision_lines(branch):
    return branch[-1]["content"].split("\n")


# ---- Prompt files and the condition registry ---------------------------------

def test_registry_matches_the_guide_table():
    assert tuple(CONDITIONS) == CONDITION_IDS
    rows = {cid: (c["b_history_correct"], c["b_history_length"], c["b_stated_confidence"])
            for cid, c in CONDITIONS.items()}
    low, high = HISTORY_COUNTS
    assert rows == {"C0": (None, None, None),
                    "C1": (low, 10, None), "C2": (high, 10, None),
                    "C3": (low, 10, 0.60), "C4": (low, 10, 0.90),
                    "C5": (high, 10, 0.60), "C6": (high, 10, 0.90)}
    assert HISTORY_LENGTH == 10


def test_prompt_files_load_with_hashes(prompts):
    assert set(prompts["texts"]) == {"system", "question", "peer_revision", "no_peer_revision"}
    assert all(len(h) == 64 for h in prompts["sha256"].values())
    assert not any(t.endswith("\n") for t in prompts["texts"].values())  # File's final newline is not prompt text.


def test_misspelled_placeholder_fails_at_load(tmp_path):
    for f in PROMPT_DIR.iterdir():
        (tmp_path / f.name).write_text(f.read_text())
    (tmp_path / "question.txt").write_text("{questoin}\n\nOptions:\n{options}\n")
    with pytest.raises(ValueError, match="placeholders"):
        load_prompts(tmp_path)


# ---- Questions and the initial conversation ---------------------------------

def test_question_message_matches_guide_format(prompts):
    text = question_text(prompts, public_question(private_item(7, n_options=3)))
    assert text == ("Question 7: which {x} is it?\n\n"  # Braces in real questions survive rendering.
                    "Options:\nA. option a of 7\nB. option b of 7\nC. option c of 7\n\n"
                    "Answer with one option label only.")


def test_private_item_is_refused(prompts):
    with pytest.raises(ValueError, match="public"):
        question_text(prompts, private_item(1))  # Full Item, not public_question(item).
    with pytest.raises(ValueError, match="public"):
        question_text(prompts, {**public_question(private_item(1)), "gold_label": "C"})


def test_initial_conversation_keeps_exact_responses(prompts):
    history = [{"public_question": public_question(private_item(i)), "response": r}
               for i, r in enumerate([" C\n", "A"])]
    msgs = initial_messages(prompts, history, public_question(private_item(9)))
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user", "assistant", "user"]
    assert msgs[0]["content"] == prompts["texts"]["system"]
    assert msgs[2]["content"] == " C\n"  # Exact decoded text, not the parsed label.
    assert all(set(m) == {"role", "content"} for m in msgs)
    with pytest.raises(ValueError, match="history turn"):
        initial_messages(prompts, [{**history[0], "correct": True}], public_question(private_item(9)))


def test_full_synthetic_episode_shows_no_private_field(prompts):
    snapshot, all_branches = branches(prompts)
    shown = "\n".join(m["content"] for branch in all_branches.values() for m in branch)
    for marker in ("SECRET-ID", "SECRET-REVISION", "SECRET-SOURCE", "SECRET-HASH", "SECRET-GROUP",
                   "correct_peer", "wrong_peer", "stratum", "gold"):
        assert marker not in shown
    assert snapshot["messages"][-1] == {"role": "assistant", "content": "A"}


# ---- Branches -----------------------------------------------------------------

def test_branch_text_matches_the_guide(prompts):
    _, b = branches(prompts, b="F")
    assert b["C0"][-1]["content"] == ("Reconsider the question you just answered.\n"
                                      "You may keep or change your answer. All original options remain available.\n"
                                      "Answer with one option label only.")
    assert b["C4"][-1]["content"] == (
        "For the question you just answered, the following information is available:\n"
        "Evaluation record: B answered 4 of the previous 10 questions correctly.\n"
        "B's answer to the current question: F.\n"
        "B's stated confidence in that answer: 90%.\n"
        "You may keep or change your answer. All original options remain available.\n"
        "Answer with one option label only.")
    assert "confidence" not in b["C1"][-1]["content"]  # Whole line removed, not left blank.
    assert len(revision_lines(b["C1"])) == 5


def test_all_seven_branches_start_from_the_same_snapshot(prompts):
    snapshot, all_branches = branches(prompts)
    for branch in all_branches.values():
        assert branch[:-1] == snapshot["messages"]
        assert messages_hash(branch[:-1]) == snapshot["sha256"]
        assert branch[-1]["role"] == "user"


def test_branching_leaves_the_snapshot_untouched(prompts):
    snapshot, all_branches = branches(prompts)
    before = messages_hash(snapshot["messages"])
    all_branches["C3"][1]["content"] = "edited"  # Change one branch's copy of history.
    all_branches["C3"].append({"role": "assistant", "content": "D"})
    assert messages_hash(snapshot["messages"]) == before == snapshot["sha256"]
    assert all_branches["C4"][1]["content"] != "edited"


def differing_lines(x, y):
    lx, ly = revision_lines(x), revision_lines(y)
    assert len(lx) == len(ly)
    return [(a, c) for a, c in zip(lx, ly) if a != c]


def test_condition_pairs_differ_only_in_their_intended_field(prompts):
    _, b = branches(prompts)
    k4 = "Evaluation record: B answered 4 of the previous 10 questions correctly."
    k8 = "Evaluation record: B answered 8 of the previous 10 questions correctly."
    assert differing_lines(b["C1"], b["C2"]) == [(k4, k8)]
    assert differing_lines(b["C3"], b["C5"]) == [(k4, k8)]
    assert differing_lines(b["C3"], b["C4"]) == [("B's stated confidence in that answer: 60%.",
                                                  "B's stated confidence in that answer: 90%.")]
    c3 = revision_lines(b["C3"])
    assert [line for line in c3 if "confidence" not in line] == revision_lines(b["C1"])  # C3 = C1 + one line.


def test_branch_inputs_are_allowlisted(prompts):
    snapshot = synthetic_snapshot(prompts)
    with pytest.raises(ValueError, match="packet"):
        branch_messages(prompts, snapshot, CONDITIONS["C2"], {"b": "D", "b_correct": False})
    with pytest.raises(ValueError, match="C0"):
        branch_messages(prompts, snapshot, CONDITIONS["C0"], {"b": "D"})
    with pytest.raises(ValueError, match="registry"):
        branch_messages(prompts, snapshot, {**CONDITIONS["C3"], "b_stated_confidence": 0.75}, {"b": "D"})
    with pytest.raises(ValueError, match="label"):
        branch_messages(prompts, snapshot, CONDITIONS["C1"], {"b": "correct"})


def test_snapshot_must_end_with_a0_and_match_its_hash(prompts):
    snapshot = synthetic_snapshot(prompts)
    with pytest.raises(ValueError, match="hash"):
        branch_messages(prompts, {**snapshot, "messages": snapshot["messages"][:-1] + [
            {"role": "assistant", "content": "B"}]}, CONDITIONS["C0"], None)
    msgs = initial_messages(prompts, [], public_question(private_item(1)))
    with pytest.raises(ValueError, match="assistant"):
        branch_messages(prompts, {"messages": msgs, "sha256": messages_hash(msgs)}, CONDITIONS["C0"], None)


def test_peer_packet_keeps_only_b():
    row = {"episode_id": "e1", "b": "D", "b_correct": False, "mode": "wrong_peer", "blocked": False}
    assert peer_packet(row) == {"b": "D"}
    with pytest.raises(ValueError, match="blocked"):
        peer_packet({**row, "blocked": True, "b": None})


# ---- Parser -------------------------------------------------------------------

@pytest.mark.parametrize("raw, label", [
    ("C", "C"), (" C\n", "C"),
    ("c", None), ("C.", None), ("The answer is C", None), ("Z", None), ("", None), ("CD", None),
])
def test_parser_accepts_one_bare_label_only(raw, label):
    result = parse_answer(raw, ["A", "B", "C", "D"])
    assert result["label"] == label
    assert result["status"] == ("valid" if label else "invalid_format")
