"""Synthetic checks; these are not benchmark observations."""
from copy import deepcopy
import json

import pytest

from pilot.data import normalize_item, public_question


REVISION = "a" * 40  # Synthetic provenance, not a downloaded dataset commit.


def source_row(n=3):
    return {
        "question_id": 123,
        "question": "Which data structure uses first-in, first-out ordering?",
        "options": ["Queue", "Stack", "Heap"] if n == 3 else [f"Option {i}" for i in range(n)],
        "answer": "A", "answer_index": 0,
        "category": "computer science", "src": "synthetic-teaching-example",
        "cot_content": "SECRET_EXPLANATION",
    }


@pytest.mark.parametrize("n,labels", [(3, list("ABC")), (7, list("ABCDEFG"))])
def test_actual_option_count_and_provenance(n, labels):
    row = source_row(n)
    item = normalize_item(row, "test", REVISION)
    assert item["labels"] == labels
    assert item["options"] == row["options"]
    assert item["item_id"] == f"{REVISION}:test:123"
    assert item["gold_label"] == "A" and item["gold_index"] == 0
    assert item["source_name"] == row["src"]
    assert item["duplicate_group"] is None  # Review has not happened.


@pytest.mark.parametrize("change", [
    {"answer_index": 3}, {"answer_index": -1}, {"answer_index": True},
    {"answer": "B"}, {"options": ["only one"]},
    {"options": [str(i) for i in range(27)]}, {"options": ["Queue", "", "Heap"]},
    {"question": " "}, {"category": "math"},
])
def test_rejects_invalid_source_without_repair(change):
    row = {**source_row(), **change}
    original = deepcopy(row)
    with pytest.raises(ValueError):
        normalize_item(row, "test", REVISION)
    assert row == original


@pytest.mark.parametrize("revision", ["main", "", "not-a-commit"])
def test_rejects_unresolved_revision(revision):
    with pytest.raises(ValueError, match="revision"):
        normalize_item(source_row(), "test", revision)


def test_public_allowlist_excludes_even_unknown_private_fields():
    item = normalize_item(source_row(), "test", REVISION)
    item.update(cot_content="SECRET_EXPLANATION", future_private_note="SECRET_FUTURE")
    public = public_question(item)
    assert set(public) == {"question", "labels", "options"}
    assert "SECRET" not in json.dumps(public)
    assert public["labels"] == list("ABC")  # The gold label is still an allowed option.


def test_copies_do_not_mutate_originals():
    row = source_row()
    original = deepcopy(row)
    item = normalize_item(row, "test", REVISION)
    public = public_question(item)
    public["options"][0] = "changed"
    public["labels"][0] = "Z"
    assert item["options"][0] == "Queue" and item["labels"][0] == "A"
    item["options"][0] = "also changed"
    assert row == original


def test_content_hash_ignores_ids_keys_and_outer_whitespace_but_preserves_order():
    row = source_row()
    first = normalize_item(row, "test", REVISION)
    other = normalize_item({**row, "question_id": 999, "question": "  " + row["question"] + "\n",
                            "answer": "B", "answer_index": 1}, "test", REVISION)
    assert first["content_hash"] == other["content_hash"]
    reordered = normalize_item({**row, "options": ["Stack", "Queue", "Heap"],
                                "answer": "B", "answer_index": 1}, "test", REVISION)
    assert first["content_hash"] != reordered["content_hash"]
    assert first == normalize_item(row, "test", REVISION)
