"""The RQ3 replication on Llama, biology, end to end without a model: the design and notebook built from the real
archived Llama biology cell into a temporary directory, the notebook's own smoke and run cells executed with a
stand-in model, and the collect tool on the result. Nothing is written under archive/ or notebooks/."""
import copy
import hashlib
import json
import random
import shutil
import sys
from pathlib import Path

import nbformat as nb
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import make_rq3_llama_bio_notebook as maker  # noqa: E402
import make_rq3_llama_notebook as cs  # noqa: E402
import rq3_llama_bio_collect as tool  # noqa: E402
from pilot import study_rq3_llama_bio  # noqa: E402
from pilot.storage import commit_record, read_record, sha256_file  # noqa: E402
from pilot.study_ext import digest, rebuild_snapshot  # noqa: E402
from pilot.study_rq3 import _messages  # noqa: E402
from pilot.study_rq3_confirm import CONDITIONS, branch_text  # noqa: E402
from pilot.study_rq3_llama_analysis import FAMILIES  # noqa: E402
from pilot.study_rq3_llama_bio import VERSION  # noqa: E402
from pilot.study_rq3_llama_bio_analysis import (LLAMA_CS_REFERENCE, TABLE_WORD, analysis_plan,  # noqa: E402
                                                table_words, validity)
from test_study_rq3_confirm_analysis import stand_in  # noqa: E402
from test_study_run import render  # noqa: E402

pytestmark = pytest.mark.skipif(not (maker.SOURCE / "part-12" / "part.json").exists(),
                                reason="needs the archived Llama biology cell")


@pytest.fixture(scope="module")
def real():
    return maker.build_inputs()


@pytest.fixture(scope="module")
def proposal(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rq3-bio-proposal")
    return tmp, maker.build(tmp / "manifest", tmp / "notebook.ipynb", False)


# ---- Inputs ---------------------------------------------------------------------------------------------------

def test_setup_imports_load_from_the_payload_alone(proposal, tmp_path):
    """Found missing on 2026-12-04 by the pre-freeze review: a module absent from the payload breaks setup on Colab."""
    from payload_check import payload_imports
    tmp, _ = proposal
    n, _ = payload_imports(tmp / "notebook.ipynb", tmp_path)
    assert n >= 4


def test_destinations_are_new_files():
    assert maker.MANIFEST == ROOT / "archive/manifests/rq3-repl-v1-llama-bio"
    assert maker.NOTEBOOK == ROOT / "notebooks/rq3_llama_bio_colab.ipynb"
    assert maker.SOURCE == ROOT / "archive/study/study-repl-v1-llama-bio"
    assert VERSION == "rq3-repl-v1-llama-bio" != cs.VERSION


def test_the_draw_is_the_one_written_in_the_design_note(real):
    plan, inputs, records = real
    groups = sorted({r["duplicate_group"] for r in maker.source_records(maker.repl.bio_plan()[1]["episodes"])})
    assert len(groups) == 484
    assert plan["drawn_groups"] == sorted(random.Random(20261204).sample(groups, 242))
    assert hashlib.sha256("\n".join(plan["drawn_groups"]).encode()).hexdigest() == maker.GROUP_LIST_SHA256
    assert {r["duplicate_group"] for r in records} == set(plan["drawn_groups"])
    blocked = sorted(r["episode"]["episode_id"] for r in records if r["advice"]["blocked"])
    assert blocked == ["replication-2951-h3", "replication-3319-h3"]
    assert len(records) == 843 and len(inputs) == 841
    assert [len(p) for p in plan["parts"]] == [150, 150, 150, 150, 150, 91]


def test_every_episode_of_a_drawn_group_is_in_and_no_other(real):
    plan, _, records = real
    _, bio, groups = maker.repl.bio_plan()
    drawn = set(plan["drawn_groups"])
    expected = [e["episode_id"] for e in bio["episodes"] if groups[e["target_item_id"]] in drawn]
    assert [e["episode_id"] for e in plan["episodes"]] == expected
    by_id = {r["episode"]["episode_id"]: r for r in records}
    for x in plan["episodes"]:
        assert by_id[x["episode_id"]]["episode"] == x


def test_a0_and_b_are_llamas_archived_ones(real):
    _, inputs, records = real
    by_id = {r["episode"]["episode_id"]: r for r in records}
    for x in inputs:
        assert (x["a0"], x["b"]) == (by_id[x["episode_id"]]["a0"], by_id[x["episode_id"]]["advice"]["b"])
        assert x["a0"] != x["b"]


def test_open_branches_are_the_archived_llama_conversations(real):
    plan, inputs, _ = real
    assert maker.check_open_messages(plan, inputs) == 841 * len(CONDITIONS)


def test_model_settings_are_those_of_the_llama_cells(real):
    plan = real[0]
    source = read_record(maker.SOURCE / "part-01" / "manifest.json")
    cs_design = read_record(maker.CS_DESIGN)
    assert plan["settings"] == source["settings"] and plan["template_sha256"] == source["template_sha256"]
    assert plan["prompts"]["sha256"] == source["prompts_sha256"]
    assert plan["settings"]["generation"] == cs_design["settings"]["generation"]
    assert plan["settings"]["model"] == cs_design["settings"]["model"]
    assert plan["template_sha256"] == cs_design["template_sha256"] and plan["date_string"] == cs_design["date_string"]


# ---- Design and notebook --------------------------------------------------------------------------------------

def test_proposal_texts_equal_the_frozen_cs_design(proposal):
    design = read_record(proposal[0] / "manifest" / "design.json")
    frozen = read_record(maker.CS_DESIGN)
    assert design["status"].startswith("PROPOSED")
    for key in ("example_messages", "conditions", "branches", "keep_lines", "variants", "gpu", "model",
                "template_sha256", "date_string"):
        assert design[key] == frozen[key], key
    assert design["size"] == {"planned_episodes": 843, "blocked_excluded": 2, "episodes": 841, "targets": 281,
                              "duplicate_groups": 242, "calls_per_episode": 40, "calls": 33_640}
    assert design["analysis_plan"] == analysis_plan()
    assert design["inputs_sha256"] == sha256_file(proposal[0] / "manifest" / "inputs.jsonl")
    assert len(design["source"]["part_zip_sha256"]) == 12


def test_analysis_plan_keeps_the_cs_family_direction_and_test():
    plan, frozen = analysis_plan(), read_record(maker.CS_DESIGN)["analysis_plan"]
    assert plan["family_choice"] == frozen["family_choice"] == "four"
    assert plan["family"] == frozen["family"]
    for key in ("alpha", "unit", "test", "interval", "supported_if", "replication_verdict", "headline",
                "primary_quantity", "conditions", "definitions"):
        assert plan[key] == frozen[key], key


def test_notebook_cells_are_the_cs_cells_with_the_bio_module(proposal):
    book = nb.read(proposal[1][0], as_version=4)
    nb.validate(book)
    assert book.metadata["colab"] == {"gpuType": "L4"} and "PROPOSED" in book.cells[0].source
    ours = [c.source for c in book.cells[3:7]]
    theirs = cs.cells()
    # Equal to the CS cells except the module, the exact L4 check and the smoke gate (pre-freeze review, 2026-12-04).
    undone = [o.replace("study_rq3_llama_bio import", "study_rq3_llama import") for o in ours]
    undone[0] = undone[0].replace(maker.GPU_CHECK[1], maker.GPU_CHECK[0])
    undone[1] = undone[1].replace(maker.SMOKE_GATE[1].replace("SMOKE_EPISODES", str(maker.SMOKE_EPISODES)),
                                  maker.SMOKE_GATE[0])
    for old, new in maker.FULL_GATE:
        undone[2] = undone[2].replace(new, old)
    assert undone == theirs
    setup, smoke, full, _ = ours
    assert "assert env['gpu_name'] == 'NVIDIA L4'" in setup and "SMOKE_CHECK" in smoke and "OPEN_VS_ARCHIVE" not in smoke
    assert "assert smoke_check['pass']" in full and "assert all(same)" in full and "'smoke_check': smoke_check" in full
    assert "design['status'].startswith('FROZEN')" in full and "RUN_FULL = False" in full
    for cell in ours:
        for forbidden in ("['raw']['raw']", "['parsed']['label']", "share", "summarize"):
            assert forbidden not in cell, forbidden


def test_llama_cs_reference_equals_its_summary():
    pooled = read_record(ROOT / "archive/study/rq3-repl-v1-llama-cs/summary.json")["analysis"]["pooled"]
    for name, ref in LLAMA_CS_REFERENCE.items():
        assert abs(ref["mean"] - pooled[name]["mean"]) < 5e-7
        assert all(abs(a - b) < 5e-7 for a, b in zip(ref["ci95"], pooled[name]["ci95"]))


def test_table_words_follow_the_fixed_rule():
    def tests(**verdicts):
        return {n: {"verdict": verdicts.get(n, "replicated")} for n in FAMILIES["four"]}
    out = table_words(tests())
    assert out["Restricted choice favours the peer"] == {"word": "supported", "contrast": "iia_gap_balanced",
                                                         "footnote": None, "validity_warning": False}
    assert all(t["validity_warning"] for t in table_words(tests(), True).values())
    out = table_words(tests(restriction_effect="not replicated", iia_gap_reversed="reversed"))
    assert out["The prohibition adds beyond naming the two answers"]["word"] == "not supported"
    assert out["Restricted choice favours the peer"]["footnote"] == "iia_gap_reversed: reversed"
    assert table_words(tests(iia_gap_balanced="reversed"))["Restricted choice favours the peer"]["word"] == "reversed"
    assert TABLE_WORD == {"replicated": "supported", "reversed": "reversed", "not replicated": "not supported"}


def test_validity_counts_and_warning():
    def rec(outside):
        return {"calls": {f"{v}|BARE": {"result": {"raw": {"outside_mass": outside if v == "R" else 0.0},
                                                   "parsed": {"status": "valid"}}} for v in ("open", "S", "R", "Rrev")}}
    ok = validity([rec(0.01)] * 200)
    assert ok["R"]["below_095"] == 0 and not ok["warning"]
    bad = validity([rec(0.2)] * 3 + [rec(0.0)] * 197)
    assert bad["R"]["below_095"] == 3 and bad["warning"]


# ---- The notebook's cells and the collect tool, with a stand-in model ------------------------------------------

def _model(request):
    return dict(stand_in(request), elapsed_seconds=0.5, peak_gpu_bytes=2**30)


@pytest.fixture(scope="module")
def world(tmp_path_factory, real):
    tmp = tmp_path_factory.mktemp("rq3-bio-run")
    plan, inputs, records = copy.deepcopy(real)
    by_episode = {e["episode_id"]: e for e in plan["episodes"]}
    for inp in inputs:                 # The stand-in has its own tokens and probabilities for the open calls.
        snapshot = rebuild_snapshot(plan, by_episode[inp["episode_id"]], inp)
        for name in CONDITIONS:
            messages = _messages(snapshot, branch_text(plan["prompts"], f"open|{name}", inp["a0"], inp["b"],
                                                       inp["chance"]))
            labels = plan["items"][by_episode[inp["episode_id"]]["target_item_id"]]["labels"]
            inp["open_archived"][name]["input_ids_sha256"] = digest(render(messages))
            inp["open_archived"][name]["p_b"] = _model({"messages": messages, "labels": labels})["raw"]["raw"][inp["b"]]
    patch = pytest.MonkeyPatch()
    patch.setattr(maker, "build_inputs", lambda: (plan, inputs, records))
    maker.build(tmp / "design", tmp / "notebook.ipynb", True)
    book = nb.read(tmp / "notebook.ipynb", as_version=4)
    content = tmp / "content"
    content.mkdir()
    space = {name: getattr(study_rq3_llama_bio, name) for name in (
        "VARIANTS", "archive_difference", "branch_ids", "branch_text", "planned_calls", "preflight",
        "probability_digest", "run", "technical")}
    space.update(json=json, os=__import__("os"), shutil=shutil, Path=Path, commit_record=commit_record,
                 sha256_file=sha256_file, plan=plan, inputs=inputs, design=read_record(tmp / "design/design.json"),
                 NAME=VERSION, env={"gpu_name": "NVIDIA L4", "packages": {}}, code_hashes={
                     p.name: sha256_file(p) for p in sorted((ROOT / "pilot").glob("*.py"))},
                 render=render, generate=_model, facts={"context_window": 32768})
    printed = []
    space["print"] = lambda *a, **k: printed.append(" ".join(str(x) for x in a))
    exec(cs.HELPERS, space)
    preflight = space["preflight"](plan, inputs, render, 32768)
    for source in book.cells[4:6]:
        code = source.source.replace("/content", str(content)).replace(
            'RUN_FULL = False  #@param {type:"boolean"}', "RUN_FULL = True")
        exec(code, space)
    yield tmp, content, printed, preflight
    patch.undo()


def test_smoke_and_run_cells(world):
    _, content, printed, preflight = world
    assert preflight["episodes"] == 841 and preflight["open_calls_equal_to_archive"] == 8410
    text = "\n".join(printed)
    assert '"calls": 120, "valid_labels": 120' in text and "Branch sets as planned: True" in text
    assert '"pass": true} ok' in text and "FAIL" not in text and "SMOKE_DONE" in text
    assert "SAME_AS_SMOKE [True, True, True]" in text and text.count("PART_DONE") == 6
    part = read_record(content / VERSION / "part-06" / "part.json")
    assert len(part["episodes"]) == 91 and part["technical"]["calls"] == 91 * 40
    manifest = read_record(content / VERSION / "part-01" / "manifest.json")
    assert manifest["version"] == VERSION
    first = read_record(next((content / VERSION / "part-01" / "episodes").glob("*.json")))
    assert first["version"] == VERSION


def test_collect_unpacks_verifies_and_analyses(world, capsys):
    tmp, content, _, _ = world
    run_dir = tmp / "collected"
    zips = [str(z) for z in sorted(content.glob(f"{VERSION}-part-*.zip"))]
    assert len(zips) == 6
    tool.main(["x", *zips[:3], "--run", str(run_dir), "--design", str(tmp / "design")])
    assert "parts verified [1, 2, 3] of 6; episodes 450 of 841" in capsys.readouterr().out
    with pytest.raises(AssertionError, match="not complete"):
        tool.main(["x", "--analyse", "--run", str(run_dir), "--design", str(tmp / "design")])
    tool.main(["x", *zips[3:], "--analyse", "--run", str(run_dir), "--design", str(tmp / "design")])
    out = capsys.readouterr().out
    assert "episodes 841 of 841" in out and "FAIL" not in out
    for needed in ("TESTED FAMILY (four: Holm over 4)", "TABLE 1 WORDS", "LABEL VALIDITY", "Qwen CS", "Llama CS",
                   "calls 33640 of 33640", "BY STRATUM"):
        assert needed in out, needed
    s = read_record(run_dir / "summary.json")["analysis"]
    assert s["episodes"] == 841 and s["groups"] == 242 and s["blocked"] == 2
    assert s["family"]["iia_gap"]["verdict"] == "replicated"      # The stand-in's R favours b.
    assert s["table_words"]["Restricted choice favours the peer"]["contrast"] == "iia_gap_balanced"


def test_collect_refuses_tampered_parts(world, tmp_path):
    tmp, content, _, _ = world

    def edit(path, change):
        record = json.loads(path.read_text())
        change(record)
        path.write_text(json.dumps(record))

    changes = (lambda f: edit(f / "manifest.json", lambda m: m["environment"].update(gpu_name="Tesla T4")),
               lambda f: edit(f / "manifest.json", lambda m: m["environment"].update(gpu_name="NVIDIA L40S")),
               lambda f: edit(f / "part.json", lambda p: p["smoke_check"].update({"pass": False})),
               lambda f: edit(sorted((f / "episodes").glob("*.json"))[0],
                              lambda r: r["calls"]["R|BARE"]["result"]["raw"]["raw"].update(A=0.123)),
               lambda f: sorted((f / "episodes").glob("*.json"))[0].unlink())
    for n, change in enumerate(changes):
        run_dir = tmp_path / str(n)
        shutil.copytree(content / VERSION, run_dir)
        change(run_dir / "part-02")
        with pytest.raises(Exception):
            tool.main(["x", "--run", str(run_dir), "--design", str(tmp / "design")])
