"""The README and the pages in docs/ point only at files that exist, and keep to the naming rules."""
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
