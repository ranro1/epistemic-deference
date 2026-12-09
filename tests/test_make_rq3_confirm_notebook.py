"""Builds the RQ3 confirmation design and notebook from the real confirmation-v4 archive into a temporary
directory, and validates both. Nothing is written under archive/manifests or notebooks. No model call."""
import base64
import hashlib
import inspect
import io
import json
import sys
import zipfile
from pathlib import Path

import nbformat as nb
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import make_rq3_confirm_notebook as maker  # noqa: E402
from pilot.storage import read_jsonl, read_record, sha256_file  # noqa: E402
from pilot.study_rq3_confirm import CONDITIONS, KEEP_LINES, VERSION, branch_ids  # noqa: E402
from pilot.study_rq3_confirm_analysis import analysis_plan  # noqa: E402

CONFIRMATION_ZIP_SHA256 = "aeb661e5be7123ad9ae1aa9dfc883a872c70a0369b4f67a71886b8af3ee8d636"

pytestmark = pytest.mark.skipif(not (ROOT / "archive/study/confirmation-v4/manifest.json").exists(),
                                reason="needs the confirmation-v4 archive")


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rq3c-build")
    out = maker.build(tmp / "manifest", tmp / "notebook.ipynb")
    return tmp, out


def test_destinations_are_parameters_without_defaults():
    params = inspect.signature(maker.build).parameters
    assert list(params)[:2] == ["manifest_dir", "notebook_path"]
    assert all(params[p].default is inspect.Parameter.empty for p in ("manifest_dir", "notebook_path"))
    assert maker.MANIFEST == ROOT / "archive/manifests/study-v2-cs-rq3-confirm"


def test_inputs_are_the_600_confirmation_episodes(built):
    tmp, (_, n, calls, _) = built
    inputs = read_jsonl(tmp / "manifest" / "inputs.jsonl")
    assert n == len(inputs) == 600 and calls == 24_000
    assert all(x["a0"] != x["b"] for x in inputs)
    assert len({x["episode_id"] for x in inputs}) == 600


def test_open_branches_are_the_archived_conversations():
    plan, inputs, records = maker.build_confirm_inputs()
    assert maker.check_open_messages(plan, inputs, records) == 600 * len(CONDITIONS)


def test_design_record_holds_everything_to_be_frozen(built):
    tmp, _ = built
    design = read_record(tmp / "manifest" / "design.json")
    assert design["version"] == VERSION and design["analysis_plan"] == analysis_plan()
    assert design["conditions"] == {name: list(source) for name, source in CONDITIONS.items()}
    assert design["keep_lines"] == KEEP_LINES and design["branches"] == branch_ids()
    assert set(design["example_messages"]["texts"]) == set(branch_ids())
    assert design["inputs_sha256"] == sha256_file(tmp / "manifest" / "inputs.jsonl")
    assert design["confirmation_zip_sha256"] == CONFIRMATION_ZIP_SHA256
    manifest = read_record(ROOT / "archive/study/confirmation-v4/manifest.json")
    assert design["plan_sha256"] == manifest["plan_sha256"]
    assert set(design["code_sha256"]) == set(maker.RQ3C_CODE)
    assert design["code_sha256"]["study_rq3_confirm"] == sha256_file(ROOT / "pilot/study_rq3_confirm.py")
    assert set(design["analysis_sha256"]) == set(maker.ANALYSIS_CODE)
    assert design["gpu"] == "L4" and design["smoke_episodes"] == maker.SMOKE_EPISODES


def _payload(book):
    source = book.cells[2].source
    encoded = source.split("base64.b64decode(")[1].split(")")[0].strip("'\"")
    expected = source.split("hexdigest() == ")[1].split("\n")[0].strip("'\"")
    blob = base64.b64decode(encoded)
    assert hashlib.sha256(blob).hexdigest() == expected
    return blob


def test_notebook_is_valid_and_carries_the_frozen_files(built):
    tmp, (dest, _, _, size) = built
    book = nb.read(dest, as_version=4)
    nb.validate(book)
    assert book.metadata["colab"] == {"gpuType": "L4"}
    blob = _payload(book)
    assert len(blob) == size
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = set(z.namelist())
        assert {"plan.json", "inputs.jsonl", "design.json"} <= names
        assert {f"pilot/{n}.py" for n in maker.RQ3C_CODE} <= names
        assert z.read("design.json") == (tmp / "manifest" / "design.json").read_bytes()
        assert z.read("inputs.jsonl") == (tmp / "manifest" / "inputs.jsonl").read_bytes()
        assert json.loads(z.read("plan.json"))["episodes"][0]["phase"] == "confirmation"


def test_notebook_cells_check_the_gpu_and_keep_the_smoke_test_technical(built):
    _, (dest, _, _, _) = built
    book = nb.read(dest, as_version=4)
    setup, smoke, full = (c.source for c in book.cells[3:6])
    assert "assert 'L4' in (env['gpu_name'] or '')" in setup and "preflight(" in setup
    # No probability and no answer of the confirmation half is printed by the smoke test.
    for forbidden in ("['raw']['raw']", "['parsed']['label']", "split(", "share"):
        assert forbidden not in smoke, forbidden
    for needed in ("Seconds per call", "Valid labels", "outside the labels", "GiB", "branch_text("):
        assert needed in smoke, needed
    assert "RUN_FULL = False" in full and "repeat_difference(smoke" in full and "archive_difference(" in full
    assert "code_sha256" in full and "files.download" in full and "sha256_file(result_zip)" in full
