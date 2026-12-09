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
