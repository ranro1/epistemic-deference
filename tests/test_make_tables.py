"""The estimate used by scripts/make_tables.py, and the table copied from the stored summaries."""
import importlib.util
import json
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("make_tables", ROOT / "scripts" / "make_tables.py")
tables = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tables)


def test_estimate_is_the_mean_over_groups_of_the_mean_over_episodes():
    records = [{"duplicate_group": "g1", "v": 1.0}, {"duplicate_group": "g1", "v": 0.0},
               {"duplicate_group": "g1", "v": 0.0}, {"duplicate_group": "g2", "v": 1.0},
               {"duplicate_group": "g3", "v": None}]
    est = tables.estimate(records, lambda e: e["v"])
    assert est["groups"] == 2                                   # The episode without a value forms no group.
    assert est["mean"] == pytest.approx((1 / 3 + 1) / 2)        # Not 2 / 4, the mean over episodes.
    assert est["low"] <= est["mean"] <= est["high"]
    assert est["positive"] == 1.0


def test_estimate_does_not_depend_on_the_order_of_the_records():
    records = [{"duplicate_group": f"g{i % 7}", "v": float(i % 3)} for i in range(40)]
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
