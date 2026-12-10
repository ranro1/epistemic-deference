"""The comparison used by scripts/reproduce.py, and one recomputation on the sample records."""
import importlib.util
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("reproduce", ROOT / "scripts" / "reproduce.py")
reproduce = importlib.util.module_from_spec(spec)
spec.loader.exec_module(reproduce)


def test_equal_summaries_match_and_numbers_are_counted():
    a = {"mean": 0.25, "ci95": [0.1, 0.4], "n": 3, "name": "x", "nested": {"k": [1.5, None, True]}}
    result = reproduce.compare(a, json.loads(json.dumps(a)))
    assert result == {"numbers": 5, "max_difference": 0.0, "problems": []}


def test_changed_number_is_found_with_its_place():
    a = {"cells": {"R10": {"mean": 0.25}}}
    b = {"cells": {"R10": {"mean": 0.26}}}
    result = reproduce.compare(a, b)
    assert abs(result["max_difference"] - 0.01) < 1e-12
    assert result["problems"] == ["cells/R10/mean: 0.25 against 0.26"]


def test_difference_below_the_tolerance_is_not_a_problem():
    result = reproduce.compare({"x": 0.5}, {"x": 0.5 + 1e-12})
    assert result["problems"] == [] and result["max_difference"] > 0


def test_missing_key_changed_text_and_changed_length_are_problems():
    assert reproduce.compare({"a": 1, "b": 2}, {"a": 1})["problems"] == ["b: missing from the stored summary"]
    assert reproduce.compare({"a": "x"}, {"a": "y"})["problems"] == ["a: 'x' against 'y'"]
    assert reproduce.compare({"a": [1, 2]}, {"a": [1]})["problems"] == ["a: 2 items against 1"]


def test_every_released_run_has_a_recipe_and_a_stored_summary():
    listed = json.loads((ROOT / "data" / "records_manifest.json").read_text())
    assert set(reproduce.RUNS) == {f["run_id"] for f in listed["files"]}
    for run_id, run in reproduce.RUNS.items():
        assert (ROOT / run["stored"]).is_file(), run_id


def test_sample_records_go_through_the_analysis_code():
    summary = reproduce.recompute("exploration-v1", ROOT / "data" / "sample")
    assert summary["episodes"] == 3


def test_biology_tools_read_the_screening_copy_inside_the_repository(monkeypatch):
    """The tools were written to read the biology screening decisions from a folder outside the repository.

    On a fresh clone that folder does not exist. The design of the biology run holds the same file and
    records its SHA-256, so the tools must be pointed at that copy.
    """
    import hashlib
    import json

    import make_llama_pilot_notebook
    import make_replication_notebook

    absent = reproduce.ROOT / "no-such-folder" / "biology_draft_decisions.csv"
    monkeypatch.setattr(make_llama_pilot_notebook, "SCREENING", absent)
    monkeypatch.setattr(make_replication_notebook, "SCREENING", absent)
    reproduce.use_repository_copies()
    design = json.loads((reproduce.ROOT / "archive/manifests/study-repl-v1/llama-bio/design.json").read_text())
    for module in (make_llama_pilot_notebook, make_replication_notebook):
        assert reproduce.ROOT in module.SCREENING.parents
        assert hashlib.sha256(module.SCREENING.read_bytes()).hexdigest() == design["question_bank"]["screening_sha256"]
    items, groups, revision = make_llama_pilot_notebook.biology_bank()
    assert len(items) == design["question_bank"]["questions"]


def test_the_repository_copy_is_used_even_when_the_workspace_file_exists(monkeypatch, tmp_path):
    import make_llama_pilot_notebook

    present = tmp_path / "biology_draft_decisions.csv"
    present.write_text("item_id\n")
    monkeypatch.setattr(make_llama_pilot_notebook, "SCREENING", present)
    reproduce.use_repository_copies()
    assert reproduce.ROOT in make_llama_pilot_notebook.SCREENING.parents


def test_a_number_that_is_not_a_number_is_a_difference():
    result = reproduce.compare({"mean": float("nan")}, {"mean": 1.0})
    assert result["problems"], "NaN against 1.0 was accepted as a match"


def test_missing_records_are_named_also_when_the_summary_folder_exists(tmp_path):
    """A fresh clone has archive/study/<run>/ with the summary only. That is not the records."""
    study = tmp_path / "study"
    (study / "confirmation-v4").mkdir(parents=True)
    (study / "confirmation-v4" / "summary-v4-600.json").write_text("{}")
    assert reproduce.missing_records("confirmation-v4", study) == ["confirmation-v4"]
    (study / "confirmation-v4" / "episodes").mkdir()
    (study / "confirmation-v4" / "episodes" / "e.json").write_text("{}")
    assert reproduce.missing_records("confirmation-v4", study) == []


def test_a_run_that_continues_another_needs_the_records_of_both(tmp_path):
    study = tmp_path / "study"
    (study / "exploration-ext1" / "episodes").mkdir(parents=True)
    (study / "exploration-ext1" / "episodes" / "e.json").write_text("{}")
    assert reproduce.missing_records("exploration-ext1", study) == ["exploration-v1"]
    (study / "rq3-repl-v1-llama-cs" / "part-01" / "episodes").mkdir(parents=True)
    (study / "rq3-repl-v1-llama-cs" / "part-01" / "episodes" / "e.json").write_text("{}")
    assert reproduce.missing_records("rq3-repl-v1-llama-cs", study) == ["study-repl-v1-llama-cs"]


def test_every_needed_run_is_a_released_run():
    for run_id, recipe in reproduce.RUNS.items():
        assert set(recipe.get("needs", ())) <= set(reproduce.RUNS), run_id


def test_a_failed_check_in_the_report_of_a_summary_tool_is_a_problem():
    """Two summary tools print their own checks as lines that start with ok or FAIL."""
    report = "checks\n  ok   every episode has all conditions\n  FAIL the saved conversation is unchanged\nnumbers\n"
    assert reproduce.failed_checks(report) == ["the saved conversation is unchanged"]
    assert reproduce.failed_checks("  ok   first\n  ok   second\n") == []
    assert reproduce.failed_checks(None) == []


def test_a_check_that_failed_when_the_run_was_analysed_is_stored_and_is_not_a_new_problem():
    """rq3-confirm-v1: two recorded answers are not valid labels, and its stored summary says so."""
    stored = json.loads((ROOT / "results/summaries/rq3-confirm-v1.json").read_text(encoding="utf-8"))
    assert [name for name, ok in stored["checks"].items() if ok is False] == ["answers all valid"]
    source = (ROOT / "scripts" / "reproduce.py").read_text(encoding="utf-8")
    assert "if check not in known" in source


def test_runs_without_records_are_not_called_a_mismatch(capsys):
    assert reproduce.closing_line(different=0, absent=0) == "Every run matches its stored summary."
    assert reproduce.closing_line(different=2, absent=0) == "2 run(s) do not match."
    line = reproduce.closing_line(different=0, absent=11)
    assert "11 run(s)" in line and "fetch_records.py" in line and "match" not in line
