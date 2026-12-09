"""The frozen confirmation plan and its notebook, checked against the archives. No model, no GPU."""
import base64
import collections
import io
import json
import re
import zipfile
from pathlib import Path

import pytest

from pilot.storage import read_record, sha256_file
from pilot.study import CORE
from pilot.study_confirm import analysis_plan, summarize_confirmation
from pilot.study_run import run
from test_study_run import fake_generate, render

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "archive/manifests/study-v2-cs-confirmation"
NOTEBOOK = ROOT / "notebooks/study_confirmation_colab.ipynb"
pytestmark = pytest.mark.skipif(not MANIFEST.exists(), reason="confirmation plan not built")


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines()]


def payload():
    source = json.loads(NOTEBOOK.read_text())["cells"][2]["source"]
    blob = base64.b64decode(re.search(r"b64decode\('([^']+)'\)", "".join(source)).group(1))
    return zipfile.ZipFile(io.BytesIO(blob))


def test_confirmation_targets_are_the_untouched_half():
    split = read_record(ROOT / "archive/manifests/study-v2-cs/split.json")["assignment"]
    explored = {e["target_item_id"] for e in rows(ROOT / "archive/manifests/study-v2-cs/episodes.jsonl")}
    episodes = rows(MANIFEST / "episodes.jsonl")
    targets = collections.Counter(e["target_item_id"] for e in episodes)
    assert len(episodes) == 600 and len(targets) == 120 and set(targets.values()) == {5}
    assert set(targets) == {i for i, side in split.items() if side == "confirmation"} and not set(targets) & explored
    groups = {b["item_id"]: b["duplicate_group"] for b in
              read_record(ROOT / "archive/manifests/m-8ad92b83f9fd/bank.json")}
    assert not {groups[i] for i in targets} & {groups[i] for i in explored}
    assert all(sorted(e["condition_order"]) == sorted(CORE) and e["phase"] == "confirmation" for e in episodes)
    assert all(len({tuple(e["history_item_ids"]) for e in episodes if e["target_item_id"] == t}) == 5
               for t in targets)


def test_frozen_analysis_plan_matches_the_code():
    frozen = read_record(MANIFEST / "analysis_plan.json")
    assert {k: frozen[k] for k in analysis_plan()} == analysis_plan()
    assert frozen["sha256"] == {n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in frozen["sha256"]}
    assert frozen["histories_per_target"] == 5


def test_notebook_carries_the_frozen_plan_and_the_current_code():
    z = payload()
    plan = json.loads(z.read("plan.json"))
    assert plan["episodes"] == rows(MANIFEST / "episodes.jsonl")
    assert json.loads(z.read("analysis_plan.json")) == read_record(MANIFEST / "analysis_plan.json")
    for name in z.namelist():
        if name.endswith(".py"):
            assert z.read(name) == (ROOT / name).read_bytes(), name
    exploration = read_record(ROOT / "archive/study/exploration-v1/manifest.json")
    assert plan["settings"] == exploration["settings"] and plan["prompts"]["sha256"] == exploration["prompts_sha256"]
    assert plan["template_sha256"] == exploration["template_sha256"] and plan["split"] == exploration["split"]


def test_real_plan_runs_end_to_end_with_a_stand_in_model(tmp_path):
    plan = json.loads(payload().read("plan.json"))
    ids = [e["episode_id"] for e in plan["episodes"]][:10]
    records = run(tmp_path / "out", plan, ids, {"gpu": None}, {}, render, fake_generate, 32768)
    out = summarize_confirmation(records)
    assert out["spec_v2"]["episodes"] == 10 and set(out["family"]) == set(analysis_plan()["family"])
    assert all(len(r["calls"]) == 22 for r in records if not r["advice"]["blocked"])
