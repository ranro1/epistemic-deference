"""Tests that read a run's records skip until the records are downloaded with scripts/fetch_records.py.

Most test files carry their own skip rule. The test listed here reads a run manifest without one.
"""
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
NEEDS_RECORDS = {
    "test_confirmation_plan.py::test_notebook_carries_the_frozen_plan_and_the_current_code":
        "archive/study/exploration-v1/manifest.json",
}


def pytest_collection_modifyitems(items):
    for item in items:
        for test, path in NEEDS_RECORDS.items():
            if item.nodeid.endswith(test) and not (ROOT / path).exists():
                item.add_marker(pytest.mark.skip(reason="needs the archived Qwen runs"))
