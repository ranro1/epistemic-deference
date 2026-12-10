"""Tests that read a run's records skip until the records are downloaded with scripts/fetch_records.py.

Most test files carry their own skip rule. The tests listed here read a file of a run without one.
"""
import importlib.util
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def screening_copy_inside_the_repository():
    """The notebook builders of the biology runs read one file from outside the repository; see the function."""
    spec = importlib.util.spec_from_file_location("reproduce", ROOT / "scripts" / "reproduce.py")
    reproduce = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(reproduce)
    reproduce.use_repository_copies()

NEEDS_RECORDS = {
    "test_confirmation_plan.py::test_notebook_carries_the_frozen_plan_and_the_current_code":
        "archive/study/exploration-v1/manifest.json",
    # Reads the records of the first run, which are not part of this release (only its settings file is).
    "test_label_probs.py::test_join_on_real_records_with_known_fake_logits":
        "archive/runs/pilot-v1/answer_key.jsonl",
}


def pytest_collection_modifyitems(items):
    for item in items:
        for test, path in NEEDS_RECORDS.items():
            if item.nodeid.endswith(test) and not (ROOT / path).exists():
                item.add_marker(pytest.mark.skip(reason=f"needs {path}"))
