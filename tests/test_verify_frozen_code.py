"""The frozen files must equal the checksums stored in the frozen designs, and a change must be caught."""
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PARTS = ["pilot", "prompts_study", "configs", "notebooks", "scripts", "archive/manifests", "data/sample"]


def verify(root):
    return subprocess.run([sys.executable, str(root / "scripts" / "verify_frozen_code.py")],
                          capture_output=True, text=True)


def copy_of_repository(tmp_path):
    for part in PARTS:
        shutil.copytree(ROOT / part, tmp_path / part)
    return tmp_path


def test_repository_is_intact():
    result = verify(ROOT)
    assert result.returncode == 0, result.stdout + result.stderr
    assert "0 differ" in result.stdout


def test_changed_module_is_reported(tmp_path):
    root = copy_of_repository(tmp_path)
    with open(root / "pilot" / "study_analysis.py", "a") as f:
        f.write("\n")
    result = verify(root)
    assert result.returncode == 1
    assert "pilot/study_analysis.py" in result.stdout


def test_changed_prompt_is_reported(tmp_path):
    root = copy_of_repository(tmp_path)
    with open(root / "prompts_study" / "revision.txt", "a") as f:
        f.write(" ")
    result = verify(root)
    assert result.returncode == 1
    assert "prompts_study/revision.txt" in result.stdout


def test_changed_design_file_is_reported(tmp_path):
    root = copy_of_repository(tmp_path)
    with open(root / "archive" / "manifests" / "study-repl-v1" / "analysis_plan.json", "a") as f:
        f.write(" ")
    result = verify(root)
    assert result.returncode == 1
    assert "study-repl-v1/analysis_plan.json" in result.stdout
