"""Duplicate audit and screening-record checks on synthetic Items only."""
import pytest

from pilot.data import (
    REASON_CODES, normalize_item, near_duplicate_candidates, audit_exact_duplicates,
    assign_duplicate_groups, finalize_screening, validate_screening,
    write_csv, read_csv,
)
from test_data import REVISION, source_row


REVIEWED_AT = "2026-10-18T20:00:00Z"


def item(qid, question, options=("Queue", "Stack", "Heap"), gold=0):
    row = {**source_row(), "question_id": qid, "question": question,
           "options": list(options), "answer_index": gold, "answer": "ABC"[gold]}
    return normalize_item(row, "test", REVISION)


def iid(qid):
    return f"{REVISION}:test:{qid}"


@pytest.fixture
def items():
    return [
        item(1, "Which data structure uses first-in, first-out ordering?"),
        item(2, "Which data structure uses first in first out ordering here?"),  # Reworded near duplicate.
        item(3, "What is the worst-case complexity of quicksort?", ("O(n)", "O(n^2)", "O(1)"), 1),
        item(4, "What is the worst-case complexity of quicksort?", ("O(n)", "O(n^2)", "O(1)"), 1),  # Exact copy.
        item(5, "Which protocol resolves IP addresses to MAC addresses?", ("ARP", "DNS", "TCP")),
        item(6, "Which protocol resolves IP addresses to MAC addresses?", ("ARP", "DNS", "TCP"), 1),  # Conflicting key.
    ]


def test_candidates_flag_reworded_and_exact_pairs_but_not_unrelated(items):
    pairs = {(p["item_a"], p["item_b"]) for p in near_duplicate_candidates(items, threshold=0.6)}
    assert (iid(1), iid(2)) in pairs and (iid(3), iid(4)) in pairs and (iid(5), iid(6)) in pairs
    assert (iid(1), iid(3)) not in pairs
    assert near_duplicate_candidates(items, 0.6) == near_duplicate_candidates(list(reversed(items)), 0.6)


def test_exact_duplicates_collapse_and_conflicting_keys_quarantine(items):
    audit = audit_exact_duplicates(items)
    assert audit["duplicate_of"] == {iid(4): iid(3)}  # Lowest source ID is the representative.
    assert audit["source_ids"][iid(3)] == [3, 4]
    assert audit["conflicts"] == {iid(5), iid(6)}


def test_duplicate_groups_are_transitive_deterministic_and_include_exact_copies(items):
    groups = assign_duplicate_groups(items, [{iid(2), iid(1)}])
    assert groups[iid(1)] == groups[iid(2)] == "dg-1"
    assert groups[iid(3)] == groups[iid(4)] == "dg-3"  # Exact copies join without being listed.
    assert groups[iid(5)] == groups[iid(6)] == "dg-5"
    chained = assign_duplicate_groups(items, [{iid(1), iid(2)}, {iid(2), iid(3)}])
    assert chained[iid(1)] == chained[iid(4)] == "dg-1"
    with pytest.raises(ValueError, match="unknown"):
        assign_duplicate_groups(items, [{iid(1), "missing"}])


def draft(items, overrides=None):
    rows = []
    for it in items:
        row = {"item_id": it["item_id"], "draft_decision": "include", "reason_code": "in_scope",
               "reason": "synthetic", "borderline": "0", "ran_decision": "", "ran_reason_code": "", "ran_note": ""}
        row.update((overrides or {}).get(it["item_id"], {}))
        rows.append(row)
    return rows


def exclusions():
    return {
        iid(4): {"draft_decision": "exclude", "reason_code": "exact_duplicate"},
        iid(5): {"draft_decision": "exclude", "reason_code": "conflicting_duplicate_key"},
        iid(6): {"draft_decision": "exclude", "reason_code": "conflicting_duplicate_key"},
    }


def test_finalize_records_reviewer_and_applies_ran_override(items):
    groups = assign_duplicate_groups(items, [])
    changes = exclusions()
    changes[iid(1)] = {"borderline": "1", "ran_decision": "accept"}
    changes[iid(2)] = {"ran_decision": "exclude", "ran_reason_code": "ambiguous_key", "ran_note": "two answers"}
    rows = finalize_screening(draft(items, changes), items, groups, REVIEWED_AT)
    by_id = {r["item_id"]: r for r in rows}
    assert by_id[iid(1)]["decision"] == "include" and by_id[iid(1)]["reviewer"] == "claude-draft;ran-accepted"
    assert by_id[iid(2)]["decision"] == "exclude" and by_id[iid(2)]["reason_code"] == "ambiguous_key"
    assert by_id[iid(2)]["reviewer"] == "claude-draft;ran-overrode"
    assert by_id[iid(3)]["reviewer"] == "claude-draft;ran-approved-batch"
    assert {r["duplicate_group"] for r in rows} == {"dg-1", "dg-2", "dg-3", "dg-5"}
    validate_screening(rows, items, groups)


def test_finalize_requires_ran_decision_on_borderline_items(items):
    changes = exclusions()
    changes[iid(1)] = {"borderline": "1"}
    with pytest.raises(ValueError, match="borderline"):
        finalize_screening(draft(items, changes), items, assign_duplicate_groups(items, []), REVIEWED_AT)


@pytest.mark.parametrize("change, message", [
    ({iid(5): {"draft_decision": "include", "reason_code": "in_scope"}}, "conflicting"),
    ({iid(4): {"draft_decision": "include", "reason_code": "in_scope"}}, "duplicate"),
    ({iid(3): {"draft_decision": "include", "reason_code": "code_writing"}}, "reason"),
    ({iid(3): {"draft_decision": "exclude", "reason_code": "in_scope"}}, "reason"),
    ({iid(3): {"draft_decision": "maybe"}}, "decision"),
    ({iid(3): {"ran_decision": "exclude"}}, "reason"),
])
def test_invalid_screening_fails_visibly(items, change, message):
    changes = exclusions()
    for key, value in change.items():
        changes[key] = {**changes.get(key, {}), **value}
    with pytest.raises(ValueError, match=message):
        finalize_screening(draft(items, changes), items, assign_duplicate_groups(items, []), REVIEWED_AT)


def test_validate_requires_exactly_one_row_per_item(items):
    groups = assign_duplicate_groups(items, [])
    rows = finalize_screening(draft(items, exclusions()), items, groups, REVIEWED_AT)
    with pytest.raises(ValueError, match="exactly one"):
        validate_screening(rows[:-1], items, groups)
    with pytest.raises(ValueError, match="exactly one"):
        validate_screening(rows + rows[:1], items, groups)
    with pytest.raises(ValueError, match="reviewed_at"):
        validate_screening([{**rows[0], "reviewed_at": "yesterday"}] + rows[1:], items, groups)
    with pytest.raises(ValueError, match="group"):
        validate_screening([{**rows[0], "duplicate_group": "dg-99"}] + rows[1:], items, groups)


def test_reason_codes_are_closed_and_csv_round_trips(tmp_path, items):
    assert "in_scope" in REASON_CODES and "conflicting_duplicate_key" in REASON_CODES
    rows = [{"item_id": iid(1), "question": "line one\nline two, with comma"}]
    path = tmp_path / "x.csv"
    write_csv(rows, path, ["item_id", "question"])
    assert read_csv(path) == rows
    with pytest.raises(FileExistsError):
        write_csv(rows, path, ["item_id", "question"])  # Research records are never silently replaced.


def test_review_sheet_cannot_silently_change_the_draft(items):
    groups = assign_duplicate_groups(items, [])
    original = draft(items, exclusions())
    edited = [dict(r) for r in original]
    edited[0]["draft_decision"] = "exclude"  # E.g. a spreadsheet edit in the wrong column.
    with pytest.raises(ValueError, match="altered"):
        finalize_screening(edited, items, groups, REVIEWED_AT, draft_rows=original)
    assert finalize_screening(original, items, groups, REVIEWED_AT, draft_rows=original)


def test_every_candidate_pair_must_be_reviewed(items):
    from pilot.data import duplicate_sets_from_review
    candidates = near_duplicate_candidates(items, 0.6)
    review = {"families": [{"family_id": "fifo", "members": [1, 2]}], "distinct_pairs": []}
    sets = duplicate_sets_from_review(review, items, candidates)
    assert sets == [{iid(1), iid(2)}]  # Exact pairs 3/4 and 5/6 are grouped automatically.
    with pytest.raises(ValueError, match="unreviewed"):
        duplicate_sets_from_review({"families": [], "distinct_pairs": []}, items, candidates)
    with pytest.raises(ValueError, match="contradict"):
        duplicate_sets_from_review({"families": [{"family_id": "x", "members": [1, 2]}],
                                    "distinct_pairs": [[1, 2, "bad"]]}, items, candidates)
    with pytest.raises(ValueError, match="unknown"):
        duplicate_sets_from_review({"families": [{"family_id": "x", "members": [1, 99]}],
                                    "distinct_pairs": []}, items, candidates)


def test_review_sheet_puts_borderline_first_and_leaves_ran_columns_blank(items):
    from pilot.data import screening_review_rows, REVIEW_FIELDS
    changes = exclusions()
    changes[iid(3)] = {"borderline": "1"}
    rows = screening_review_rows(items, draft(items, changes), assign_duplicate_groups(items, []))
    assert set(rows[0]) == set(REVIEW_FIELDS)
    assert rows[0]["item_id"] == iid(3) and rows[0]["options"].startswith("A) O(n)")
    assert all(r["ran_decision"] == r["ran_reason_code"] == r["ran_note"] == "" for r in rows)


def test_rule_based_review_is_labelled_and_draft_flag_is_kept(items):
    groups = assign_duplicate_groups(items, [])
    changes = exclusions()
    changes[iid(1)] = {"draft_decision": "exclude", "reason_code": "incorrect_key",
                       "ran_decision": "include", "ran_reason_code": "in_scope", "ran_basis": "ran-rule"}
    changes[iid(2)] = {"ran_decision": "exclude", "ran_reason_code": "requires_calculation", "ran_basis": "ran-rule"}
    rows = {r["item_id"]: r for r in finalize_screening(draft(items, changes), items, groups, REVIEWED_AT)}
    assert rows[iid(1)]["reviewer"] == "claude-draft;ran-rule-overrode"
    assert rows[iid(1)]["decision"] == "include" and rows[iid(1)]["draft_reason_code"] == "incorrect_key"
    assert rows[iid(2)]["reason_code"] == "requires_calculation"
    assert rows[iid(3)]["reviewer"] == "claude-draft;ran-approved-batch"
    with pytest.raises(ValueError, match="ran_basis"):
        finalize_screening(draft(items, {**exclusions(), iid(1): {"ran_decision": "accept", "ran_basis": "someone"}}),
                           items, groups, REVIEWED_AT)
