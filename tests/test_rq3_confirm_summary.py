"""The RQ3 confirmation summary tool, end to end on the real confirmation-v4 inputs with a stand-in model.

The design is built into a temporary directory (never under archive/manifests) and the stand-in run
is written there too. No model call.
"""
import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import make_rq3_confirm_notebook as maker  # noqa: E402
import rq3_confirm_summary as tool  # noqa: E402
from pilot.storage import read_record, sha256_file  # noqa: E402
from pilot.study_rq3_confirm import run  # noqa: E402
from pilot.study_rq3_confirm_analysis import FAMILY  # noqa: E402
from test_study_rq3_confirm_analysis import stand_in  # noqa: E402
from test_study_run import render  # noqa: E402

pytestmark = pytest.mark.skipif(not (ROOT / "archive/study/confirmation-v4/manifest.json").exists(),
                                reason="needs the confirmation-v4 archive")


@pytest.fixture(scope="module")
def stand_in_archive(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rq3c-summary")
    maker.build(tmp / "design", tmp / "notebook.ipynb")
    plan, inputs, _ = maker.build_confirm_inputs()
    code = {p.name: sha256_file(p) for p in sorted((ROOT / "pilot").glob("*.py"))}
    run(tmp / "rq3-confirm-v1", plan, inputs, {"gpu_name": "NVIDIA L4"}, code, render, stand_in, 32768)
    return tmp


def test_tool_passes_every_check_and_writes_the_analysis(stand_in_archive):
    tmp = stand_in_archive
    out = subprocess.run([sys.executable, str(ROOT / "tools/rq3_confirm_summary.py"), str(ROOT),
                          str(tmp / "summary.json"), str(tmp / "rq3-confirm-v1"), str(tmp / "design")],
                         capture_output=True, text=True, check=True).stdout
    assert "FAIL" not in out and out.count("ok   ") == len(tool.CHECK_NAMES)
    for needed in ("CONFIRMATORY FAMILY", "Holm", "supported", "INTERPRETATION", "ORDER", "BY STRATUM",
                   "KEYED ANSWER", "RECORDED ANSWERS", "ARCHIVE DIFFERENCE"):
        assert needed in out, needed
    summary = json.loads((tmp / "summary.json").read_text())
    assert summary["analysis"]["episodes"] == 600 and set(summary["analysis"]["family"]) == set(FAMILY)
    assert all(summary["checks"].values())


def test_checks_fail_on_a_wrong_gpu_a_missing_record_or_changed_code(stand_in_archive):
    tmp = stand_in_archive
    loaded = tool.load(ROOT, tmp / "rq3-confirm-v1", tmp / "design")
    assert all(tool.run_checks(ROOT, **loaded).values())
    a100 = dict(loaded, manifest={**loaded["manifest"], "environment": {"gpu_name": "NVIDIA A100-SXM4-80GB"}})
    assert tool.run_checks(ROOT, **a100)["gpu is L4"] is False
    short = dict(loaded, rq3=loaded["rq3"][1:], n_files=599)
    assert tool.run_checks(ROOT, **short)["one record per input episode"] is False
    other = dict(loaded, design={**loaded["design"], "code_sha256": {**loaded["design"]["code_sha256"],
                                                                     "study_rq3_confirm": "0" * 64}})
    checks = tool.run_checks(ROOT, **other)
    assert checks["local code = frozen design"] is False and checks["manifest code = frozen design"] is False
    assert read_record(tmp / "design" / "design.json") == loaded["design"]
