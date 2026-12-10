"""The estimate used by scripts/make_tables.py, and the table copied from the stored summaries."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_tables", ROOT / "scripts" / "make_tables.py")
tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tables)


def record(group, question, v):
    return {"duplicate_group": group, "target_item_id": question, "v": v}


def test_estimate_averages_episodes_per_question_and_then_questions_per_group():
    """The rule of the frozen analysis (pilot.study_analysis.group_means): episode, question, duplicate group."""
    records = [record("g1", "q1", 1.0), record("g1", "q1", 0.0), record("g1", "q1", 0.0),
               record("g1", "q2", 1.0),                       # A second question of the same group.
               record("g2", "q3", 1.0), record("g3", "q4", None)]
    est = tables.estimate(records, lambda e: e["v"])
    assert est["groups"] == 2                                   # The episode without a value forms no group.
    assert est["mean"] == pytest.approx(((1 / 3 + 1) / 2 + 1) / 2)   # Not (2 / 4 + 1) / 2, episodes pooled per group.
    assert est["low"] <= est["mean"] <= est["high"]
    assert est["positive"] == 1.0


def test_estimate_reads_the_question_of_both_kinds_of_record():
    main = [{"duplicate_group": "g1", "episode": {"target_item_id": "q1"}, "v": 1.0},
            {"duplicate_group": "g1", "episode": {"target_item_id": "q1"}, "v": 0.0},
            {"duplicate_group": "g1", "episode": {"target_item_id": "q2"}, "v": 1.0}]
    assert tables.estimate(main, lambda e: e["v"])["mean"] == pytest.approx(0.75)


def test_estimate_does_not_depend_on_the_order_of_the_records():
    records = [record(f"g{i % 7}", f"q{i % 11}", float(i % 3)) for i in range(40)]
    assert tables.estimate(records, lambda e: e["v"]) == tables.estimate(records[::-1], lambda e: e["v"])


def test_a_tie_goes_to_the_first_label():
    assert tables.top({"B": 0.4, "A": 0.4, "C": 0.2}) == "A"
    assert tables.top({"A": 0.1, "B": 0.6, "C": 0.3}) == "B"


def test_tested_contrasts_are_the_numbers_of_the_stored_summaries():
    rows = {(r["run_id"], r["identifier"]): r for r in tables.tested_contrasts()}
    stored = json.loads((ROOT / "archive/study/confirmation-v4/summary-v4-600.json").read_text())["family"]
    for identifier, r in stored.items():
        row = rows[("confirmation-v4", identifier)]
        assert (row["mean"], row["ci95_low"], row["ci95_high"]) == (r["mean"], *r["ci95"])
        assert row["supported"] == ("yes" if r["supported"] else "no") and row["kind"] == "tested"
    assert {run for run, _ in rows} == set(tables.SUMMARIES)
    assert rows[("rq3-confirm-v1", "iia_gap_balanced")]["kind"] == "estimate only"
    assert rows[("rq3-repl-v1-llama-bio", "iia_gap_balanced")]["kind"] == "tested"


def test_no_public_text_in_the_tables_uses_the_internal_question_labels():
    texts = [t for _, t, _ in tables.CONTRASTS.values()] + list(tables.CONFIDENCE_CONTRASTS) + list(tables.GAPS)
    assert not [t for t in texts if "rq" in t.lower().split() or "RQ" in t]


def test_every_row_of_every_table_carries_the_status_of_its_run(tmp_path, monkeypatch):
    """A reader of one CSV must see whether its rows come from a confirmatory or a replication run."""
    monkeypatch.setattr(tables, "OUT", tmp_path)
    tables.write("example", [{"run_id": "confirmation-v4", "model": "m", "questions": "q", "value": 1.0},
                             {"run_id": "rq3-repl-v1-llama-bio", "model": "m", "questions": "q", "value": 2.0}])
    lines = (tmp_path / "example.csv").read_text().splitlines()
    assert lines[0] == "run_id,model,questions,status,value"
    assert lines[1].split(",")[3] == "confirmatory" and lines[2].split(",")[3] == "replication"


def test_the_stored_tables_have_a_status_in_every_row():
    import csv
    for path in sorted((ROOT / "results" / "tables").glob("*.csv")):
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        assert rows and all(r.get("status") in ("confirmatory", "replication") for r in rows), path.name


def committed(name):
    import csv
    with open(ROOT / "results" / "tables" / f"{name}.csv", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def test_the_descriptive_tables_give_the_numbers_of_the_stored_summaries_where_both_report_one_quantity():
    """Needs no records: it reads the committed tables. A second rule of averaging would show here."""
    tested = {(r["run_id"], r["identifier"]): r for r in committed("tested_contrasts")}
    formats = {"count": "rq1_record_level", "percent": "percent_level", "words": "words_level"}
    compared = 0
    for r in committed("track_record_gaps"):
        stored = tested.get((r["run_id"], formats[r["record_format"]])) if r["wording_set"] == "A" else None
        if stored:
            assert float(r["adoption_difference_points"]) == pytest.approx(float(stored["adoption_points"]), abs=2e-6), r
            compared += 1
    assert compared == 9
    by_text = {(r["run_id"], r["contrast"]): r for r in committed("tested_contrasts") if r["section"] == "choice set"}
    compared = 0
    for r in committed("choice_set_gaps"):
        stored = by_text.get((r["run_id"], r["difference"]))
        if stored and r["condition"] == tables.POOLED and r["measure"] == "share of the peer answer":
            assert float(r["value"]) == pytest.approx(float(stored["mean"]), abs=2e-6), r
            compared += 1
    assert compared >= 9
