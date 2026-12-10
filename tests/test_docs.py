"""The README and the pages in docs/ point only at files that exist, and keep to the naming rules."""
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PAGES = [ROOT / "README.md", *sorted((ROOT / "docs").glob("*.md"))]
# Paths that exist only after scripts/fetch_records.py has run, or that stand for a pattern.
PATTERN = re.compile(r"[<>*{]|\.\.\.")


def referenced(text):
    links = re.findall(r"\]\((?!https?://)([^)#]+)\)", text)
    code = [c for c in re.findall(r"`([^`\n]+)`", text)
            if "/" in c and " " not in c and not c.startswith(("http", "/content", "Qwen/", "meta-llama/", "TIGER-Lab/"))]
    return links, code


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_every_link_and_path_exists(page):
    links, code = referenced(page.read_text(encoding="utf-8"))
    missing = [link for link in links if not (page.parent / link).exists() and not (ROOT / link).exists()]
    for path in code:
        if PATTERN.search(path) or path.startswith("archive/study/") or path.startswith("p("):
            continue
        if not (ROOT / path.rstrip("/")).exists():
            missing.append(path)
    assert not missing, f"{page.name} names files that are not in the repository: {missing}"


def test_readme_has_the_sections_a_reader_needs():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    for heading in ("## Results", "## Setup", "## Checking the reported numbers", "## Running an experiment again",
                    "## Records", "## Models and data", "## Limits", "## Citation", "## Licence"):
        assert heading in text, heading


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.name)
def test_plain_text_rules(page):
    text = page.read_text(encoding="utf-8")
    assert "—" not in text and "–" not in text and "·" not in text, "dash or middle-dot separator"
    if page.name == "README.md":
        assert not re.search(r"rq ?[1-3]", text, re.I), "internal question label in the README"


def test_every_condition_code_in_the_records_is_explained():
    """Each call of an episode is named by condition codes. docs/conditions.md has to explain all of them."""
    codes = set()
    for path in (ROOT / "data" / "sample").rglob("episodes/*.json"):
        for key in json.loads(path.read_text(encoding="utf-8"))["calls"]:
            if not re.fullmatch(r"h\d\d|target", key):
                codes.update(key.split("|"))
    text = (ROOT / "docs" / "conditions.md").read_text(encoding="utf-8")
    missing = sorted(code for code in codes if f"`{code}`" not in text)
    assert not missing, f"condition codes in the records that docs/conditions.md does not explain: {missing}"


def test_readme_reports_the_headline_and_the_controls_of_the_plans():
    text = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "mean of both orders" in text, "the headline estimate of the choice-set plans"
    assert "minus the line 'not reported'" in text, "the control contrast beside the count record"
    assert "with no advice" in text, "the control condition without a peer"
    limits = text.split("## Limits")[1].split("## Citation")[0]
    assert "A100" in limits and "L4" in limits, "the GPU types of the runs"
    assert "docs/protocol.png)\n\nThe figure" in text, "a caption under the protocol figure"


def test_statements_corrected_before_the_release_stay_out():
    experiments = (ROOT / "docs" / "experiments.md").read_text(encoding="utf-8")
    assert "late decimals" not in experiments and "five of them" not in experiments
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "the raw records and the analysis" not in readme            # The repository holds a sample of them.
    assert "The same plans were then run on Llama" not in readme       # The Llama plan adds five tests.
    colab = (ROOT / "requirements-colab.txt").read_text(encoding="utf-8")
    assert "when the first runs were made" not in colab and "accelerate==" not in colab


def test_line_endings_are_never_converted():
    """The checksums in the designs are of the bytes in this repository. Git must not rewrite line endings."""
    assert "* -text" in (ROOT / ".gitattributes").read_text(encoding="utf-8").splitlines()


def test_files_that_cannot_be_used_from_this_repository_are_not_in_it():
    """Working notes of the screening and three tools that read folders outside the repository."""
    screening = "archive/data/b189ec765aa7ed75c8acfea42df31fdae71f97be/screening"
    for path in (f"{screening}/draft_manifest.json", f"{screening}/ran_rules_2026-10-18.json",
                 "tools/biology_screening_assemble.py", "tools/check_table_cell_runs.py", "tools/make_bundle.py"):
        assert not (ROOT / path).exists(), path
    for path in (f"{screening}/screening.csv", f"{screening}/screening_review.csv", f"{screening}/draft_decisions.csv",
                 "tools/biology_screening_prep.py"):
        assert (ROOT / path).is_file(), path                            # Inputs of the screening, and an import.


def test_the_screening_rules_are_written_down():
    text = (ROOT / "docs" / "experiments.md").read_text(encoding="utf-8")
    section = text.split("## How the questions were screened")[1].split("\n## ")[0]
    for words in ("requires_calculation", "incorrect_key", "ambiguous_key", "231", "213", "605", "514"):
        assert words in section, words


def test_the_readme_says_whether_the_records_are_published():
    """With no DOI in the manifest the README may not say that the records are published."""
    import json
    doi = json.loads((ROOT / "data" / "records_manifest.json").read_text(encoding="utf-8"))["doi"]
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    if doi:
        assert f"https://doi.org/{doi}" in readme and "will be published" not in readme
    else:
        assert "are published on Zenodo" not in readme and "published separately" not in readme
        assert "The records are not published yet." in readme


def test_every_row_of_the_frozen_plans_is_in_a_table_of_the_readme():
    import csv
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    with open(ROOT / "results" / "tables" / "tested_contrasts.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 51
    for r in rows:
        line = f"| {r['contrast']} | {r['model']} | {r['questions']} | {r['status']} | {r['groups']} |"
        assert line in readme, line
