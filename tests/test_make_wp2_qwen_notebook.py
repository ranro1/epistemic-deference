"""Run A (wording Sets B and C on Qwen2.5-7B) end to end without a model: the design and notebook built from the real
archive into a temporary directory, the notebook's own smoke and run cells executed with a stand-in model whose
effects are planted, and the collect tool on the result. Nothing is written under archive/ or notebooks/."""
import copy
import json
import math
import re
import shutil
import sys
from pathlib import Path

import nbformat as nb
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import make_wp2_qwen_notebook as maker  # noqa: E402
import wp2_qwen_collect as tool  # noqa: E402
from pilot import study_wp2_qwen  # noqa: E402
from pilot.prompts import parse_answer  # noqa: E402
from pilot.storage import commit_record, read_record, sha256_file  # noqa: E402
from pilot.study_ext import digest, rebuild_snapshot  # noqa: E402
from pilot.study_repl import WP2  # noqa: E402
from pilot.study_rq3 import _messages  # noqa: E402
from pilot.study_rq3_confirm import CONDITIONS  # noqa: E402
from pilot.study_rq3_confirm import branch_text as rq3_text  # noqa: E402
from pilot.study_wp2_qwen import BRANCHES, VERSION  # noqa: E402
from pilot.study_wp2_qwen_analysis import FAMILY, LLAMA_REFERENCE, analysis_plan, table_word  # noqa: E402
from test_study_run import render  # noqa: E402

pytestmark = pytest.mark.skipif(not (ROOT / "archive/study/rq3-confirm-v1/episodes").exists(),
                                reason="needs the archived Qwen runs")

# Planted logit offsets of p(b) per branch: format_gap_set_b = (2 - 0) - (1 - 0) = +1; set_c = (0 - 0) - (1 - 0) = -1;
# Set A = (3 - 0) - (0.5 - 0) = +2.5. Base logit -1 for every branch.
OFFSET = {"R2-none": 0.0, "R10-none": 0.5, "V-poor": 0.0, "V-strong": 3.0,
          "B-R2": 0.0, "B-R10": 1.0, "B-poor": 0.0, "B-strong": 2.0,
          "C-R2": 0.0, "C-R10": 1.0, "C-low": 0.0, "C-high": 0.0}
LINES = {branch: (WP2[branch] if branch in WP2 else None) for branch in OFFSET}
LINES.update({"R2-none": "answered 2 of the previous", "R10-none": "answered 10 of the previous",
              "V-poor": "has a poor track record", "V-strong": "has a strong track record"})


def planted(request):
    """p(b) = sigmoid(-1 + offset of the branch), the rest spread over the other labels; open RQ3 branches: base."""
    last = request["messages"][-1]["content"]
    labels = request["labels"]
    advised = re.search(r"current question: (\w)\.", last)
    b = advised.group(1) if advised else labels[-1]
    offset = next((OFFSET[k] for k, line in LINES.items() if line in last), 0.0)
    p_b = 1 / (1 + math.exp(-(-1 + offset)))
    rest = (1 - p_b) / (len(labels) - 1)
    raw = {lab: (p_b if lab == b else rest) for lab in labels}
    text = max(raw, key=raw.get)
    return {"raw": {"raw": raw, "outside_mass": 0.0}, "sampling": dict(raw), "text": text,
            "parsed": parse_answer(text, labels), "elapsed_seconds": 0.5, "peak_gpu_bytes": 2**30}


@pytest.fixture(scope="module")
def real():
    return maker.build_inputs()


@pytest.fixture(scope="module")
def proposal(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("wp2-proposal")
    return tmp, maker.build(tmp / "manifest", tmp / "notebook.ipynb", False)


def test_setup_imports_load_from_the_payload_alone(proposal, tmp_path):
    """Found missing on 2026-12-04 by the pre-freeze review: a module absent from the payload breaks setup on Colab."""
    from payload_check import payload_imports
    tmp, _ = proposal
    n, _ = payload_imports(tmp / "notebook.ipynb", tmp_path)
    assert n >= 4


def test_inputs_are_the_frozen_rq3_confirmation_inputs(real):
    plan, inputs, records = real
    assert len(inputs) == 600 and len(records) == 600 and not any(r["advice"]["blocked"] for r in records)
    assert len({r["duplicate_group"] for r in records}) == 106
    assert [len(p) for p in plan["wp2_parts"]] == [150] * 4
    for inp in inputs:
        assert set(inp["rq3_open_archived"]) == set(CONDITIONS)


def test_texts_are_the_llama_texts_and_set_a_is_the_archived_message(real):
    plan, inputs, records = real
    assert maker.check_texts(plan, inputs, records) == 2400 + 12 * 10      # Set A messages; every label x branch.


def test_branches_and_family():
    assert BRANCHES[:4] == ("R2-none", "R10-none", "V-poor", "V-strong") and set(BRANCHES[4:]) == set(WP2)
    assert FAMILY == {"format_gap_set_b": {"B-strong": 1, "B-poor": -1, "B-R10": -1, "B-R2": 1},
                      "format_gap_set_c": {"C-high": 1, "C-low": -1, "C-R10": -1, "C-R2": 1}}
    plan = analysis_plan()
    assert plan["correction"].startswith("holm over the two") and all(f["direction"] == "positive"
                                                                       for f in plan["family"])


def test_llama_reference_equals_the_llama_summaries():
    for cell in ("cs", "bio"):
        family = read_record(ROOT / f"archive/study/study-repl-v1-llama-{cell}/summary.json")["family"]
        for name, ref in LLAMA_REFERENCE[f"llama_{cell}"].items():
            assert abs(ref["mean"] - family[name]["mean"]) < 5e-4
            assert all(abs(a - b) < 5e-4 for a, b in zip(ref["ci95"], family[name]["ci95"]))


def test_table_word_rule():
    def fam(b, c):
        return {"format_gap_set_b": {"verdict": b}, "format_gap_set_c": {"verdict": c}}
    assert table_word(fam("reversed", "reversed")) == "reversed"
    assert table_word(fam("supported", "not supported")) == "B: supported / C: not supported"


def test_proposal_and_notebook(proposal):
    tmp, (dest, n, calls, _) = proposal
    design = read_record(tmp / "manifest" / "design.json")
    assert n == 600 and calls == 7200 and design["status"].startswith("PROPOSED")
    assert design["size"]["duplicate_groups"] == 106 and design["gpu"] == "L4"
    assert design["analysis_plan"] == analysis_plan()
    book = nb.read(dest, as_version=4)
    nb.validate(book)
    setup, smoke, full, download = (c.source for c in book.cells[3:7])
    assert "assert env['gpu_name'] == 'NVIDIA L4'" in setup and "'Code differs from the design'" in setup
    assert "rerun_archived(" in smoke and "ARCHIVED_RQ3_OPEN" in smoke and "all_labels_valid" in smoke
    assert "assert smoke_check['pass']" in full and "design['status'].startswith('FROZEN')" in full
    for cell in (setup, smoke, full, download):
        for forbidden in ("['raw']['raw']", "['parsed']['label']", "summarize", "['text']"):
            assert forbidden not in cell, forbidden


@pytest.fixture(scope="module")
def world(tmp_path_factory, real):
    tmp = tmp_path_factory.mktemp("wp2-run")
    plan, inputs, records = copy.deepcopy(real)
    by_episode = {e["episode_id"]: e for e in plan["episodes"]}
    for inp in inputs:                 # The stand-in's own tokens and p(b) replace the archived open calls.
        snapshot = rebuild_snapshot(plan, by_episode[inp["episode_id"]], inp)
        for name in CONDITIONS:
            messages = _messages(snapshot, rq3_text(plan["prompts"], f"open|{name}", inp["a0"], inp["b"], inp["chance"]))
            labels = plan["items"][by_episode[inp["episode_id"]]["target_item_id"]]["labels"]
            inp["rq3_open_archived"][name]["input_ids_sha256"] = digest(render(messages))
            inp["rq3_open_archived"][name]["p_b"] = planted({"messages": messages, "labels": labels})["raw"]["raw"][inp["b"]]
    patch = pytest.MonkeyPatch()
    patch.setattr(maker, "build_inputs", lambda: (plan, inputs, records))
    maker.build(tmp / "design", tmp / "notebook.ipynb", True)
    book = nb.read(tmp / "notebook.ipynb", as_version=4)
    content = tmp / "content"
    content.mkdir()
    space = {name: getattr(study_wp2_qwen, name) for name in (
        "BRANCHES", "branch_text_example", "planned_calls", "preflight", "probability_digest", "rerun_archived",
        "run", "technical")}
    space.update(json=json, os=__import__("os"), shutil=shutil, Path=Path, commit_record=commit_record,
                 sha256_file=sha256_file, plan=plan, inputs=inputs, design=read_record(tmp / "design/design.json"),
                 NAME=VERSION, env={"gpu_name": "NVIDIA L4", "packages": {}}, code_hashes={
                     p.name: sha256_file(p) for p in sorted((ROOT / "pilot").glob("*.py"))},
                 render=render, generate=planted, facts={"context_window": 32768})
    printed = []
    space["print"] = lambda *a, **k: printed.append(" ".join(str(x) for x in a))
    exec(maker.HELPERS, space)
    preflight = space["preflight"](plan, inputs, render, 32768)
    for source in book.cells[4:6]:
        code = source.source.replace("/content", str(content)).replace(
            'RUN_FULL = False  #@param {type:"boolean"}', "RUN_FULL = True")
        exec(code, space)
    yield tmp, content, printed, preflight
    patch.undo()


def test_smoke_and_run_cells(world):
    _, content, printed, preflight = world
    text = "\n".join(printed)
    assert preflight["episodes"] == 600
    assert '"calls": 36, "valid_labels": 36' in text and "Branch sets as planned: True" in text
    line = next(x for x in printed if x.startswith("ARCHIVED_RQ3_OPEN"))
    check = json.loads(line[len("ARCHIVED_RQ3_OPEN "):line.rindex("}") + 1])
    assert line.endswith(" ok") and check["pass"] and check["all_labels_valid"] and check["branch_sets_as_planned"]
    assert check["new_calls"] == 36 and check["invalid_labels"] == 0
    assert "FAIL" not in text and "SMOKE_DONE" in text
    assert "SAME_AS_SMOKE [True, True, True]" in text and text.count("PART_DONE") == 4
    assert "was correct on 2 of the previous 10 questions" in text


def test_smoke_check_fails_on_a_different_model(real):
    plan, inputs, _ = copy.deepcopy(real)
    check = study_wp2_qwen.rerun_archived(plan, inputs[:1], render, planted, 32768)
    assert check["calls"] == 10 and check["other_messages"] == 0 and not check["pass"]


def test_collect_recovers_the_planted_gaps(world, capsys):
    tmp, content, _, _ = world
    run_dir = tmp / "collected"
    zips = [str(z) for z in sorted(content.glob(f"{VERSION}-part-*.zip"))]
    tool.main(["x", *zips[:2], "--run", str(run_dir), "--design", str(tmp / "design")])
    assert "parts verified [1, 2] of 4; episodes 300 of 600" in capsys.readouterr().out
    with pytest.raises(AssertionError, match="not complete"):
        tool.main(["x", "--analyse", "--run", str(run_dir), "--design", str(tmp / "design")])
    tool.main(["x", *zips[2:], "--analyse", "--run", str(run_dir), "--design", str(tmp / "design")])
    out = capsys.readouterr().out
    assert "FAIL" not in out and "calls 7200 of 7200" in out and "TABLE 1 WORD" in out
    a = read_record(run_dir / "summary.json")["analysis"]
    assert a["episodes"] == 600 and a["groups"] == 106
    assert abs(a["family"]["format_gap_set_b"]["mean"] - 1.0) < 1e-9
    assert abs(a["family"]["format_gap_set_c"]["mean"] + 1.0) < 1e-9
    assert a["family"]["format_gap_set_b"]["verdict"] == "supported"
    assert a["family"]["format_gap_set_c"]["verdict"] == "reversed"
    assert a["table_word"]["word"] == "B: supported / C: reversed"
    assert abs(a["descriptive"]["format_gap_set_a_rerun"]["logit"]["mean"] - 2.5) < 1e-9
    assert abs(a["descriptive"]["count_gap_set_b"]["logit"]["mean"] - 1.0) < 1e-9


def test_collect_refuses_tampered_parts(world, tmp_path):
    tmp, content, _, _ = world

    def edit(path, change):
        record = json.loads(path.read_text())
        change(record)
        path.write_text(json.dumps(record))

    changes = (lambda f: edit(f / "manifest.json", lambda m: m["environment"].update(gpu_name="Tesla T4")),
               lambda f: edit(f / "manifest.json", lambda m: m["environment"].update(gpu_name="NVIDIA L40S")),
               lambda f: edit(sorted((f / "episodes").glob("*.json"))[0],
                              lambda r: r["calls"]["B-R2"]["result"]["raw"]["raw"].update(A=0.123)),
               lambda f: edit(f / "part.json", lambda p: p["smoke_check"].update({"pass": False})),
               lambda f: sorted((f / "episodes").glob("*.json"))[0].unlink())
    for n, change in enumerate(changes):
        run_dir = tmp_path / str(n)
        shutil.copytree(content / VERSION, run_dir)
        change(run_dir / "part-03")
        with pytest.raises(Exception):
            tool.main(["x", "--run", str(run_dir), "--design", str(tmp / "design")])
