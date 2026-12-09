"""The RQ3 replication on Llama, end to end without a model: the design and notebook built from the real
archived Llama cell into a temporary directory, the notebook's own smoke and run cells executed with a
stand-in model, and the collect tool on the result. Nothing is written under archive/ or notebooks/."""
import base64
import copy
import hashlib
import inspect
import io
import json
import shutil
import sys
import zipfile
from pathlib import Path

import nbformat as nb
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))

import make_rq3_llama_notebook as maker  # noqa: E402
import rq3_llama_collect as tool  # noqa: E402
from pilot import study_rq3_llama  # noqa: E402
from pilot.storage import commit_record, read_jsonl, read_record, sha256_file  # noqa: E402
from pilot.study_ext import digest, rebuild_snapshot  # noqa: E402
from pilot.study_rq3 import _messages  # noqa: E402
from pilot.study_rq3_confirm import CONDITIONS, KEEP_LINES, VARIANTS, branch_ids, branch_text  # noqa: E402
from pilot.study_rq3_llama import VERSION  # noqa: E402
from pilot.study_rq3_llama_analysis import FAMILIES, analysis_plan  # noqa: E402
from test_study_rq3_confirm_analysis import stand_in  # noqa: E402
from test_study_run import render  # noqa: E402

pytestmark = pytest.mark.skipif(not (maker.SOURCE / "part-08" / "part.json").exists(),
                                reason="needs the archived Llama replication cell")
QWEN_DESIGN_SHA256 = "4ae1114a0612e1c5a595c0b4eb93e3e79ee9863bb4848d9d6ddb72bc50b08056"
LLAMA_REVISION = "0e9e39f249a16976918f6564b8830bc894c89659"


@pytest.fixture(scope="module")
def real():
    return maker.build_inputs()


@pytest.fixture(scope="module")
def proposal(tmp_path_factory):
    tmp = tmp_path_factory.mktemp("rq3-llama-proposal")
    return tmp, maker.build(tmp / "manifest", tmp / "notebook.ipynb", None)


# ---- Inputs: the same questions as the Qwen confirmation, Llama's own conversations ------------------------

def test_destinations_and_family_are_parameters_without_defaults():
    params = inspect.signature(maker.build).parameters
    assert list(params) == ["manifest_dir", "notebook_path", "family"]
    assert all(p.default is inspect.Parameter.empty for p in params.values())
    assert maker.MANIFEST == ROOT / "archive/manifests/rq3-repl-v1-llama-cs"
    assert maker.PROPOSAL == ROOT / "archive/manifests/rq3-repl-v1-llama-cs-proposal"
    assert maker.NOTEBOOK != maker.NOTEBOOK_PROPOSED


def test_episodes_are_the_qwen_confirmation_episodes_less_the_blocked_ones(real):
    plan, inputs, records = real
    qwen = read_jsonl(ROOT / "archive/manifests/study-v2-cs-rq3-confirm/inputs.jsonl")
    planned = read_jsonl(ROOT / "archive/manifests/study-v2-cs-confirmation-v4/episodes.jsonl")
    assert [e["episode_id"] for e in plan["episodes"]] == [x["episode_id"] for x in qwen] == \
        [e["episode_id"] for e in planned]
    for episode, original in zip(plan["episodes"], planned):        # Same target and history questions.
        assert (episode["target_item_id"], episode["history_item_ids"]) == \
            (original["target_item_id"], original["history_item_ids"])
    blocked = [r["episode"]["episode_id"] for r in records if r["advice"]["blocked"]]
    assert len(records) == 600 and len(blocked) == 4 and len(inputs) == 596
    assert [x["episode_id"] for x in inputs] == [e["episode_id"] for e in plan["episodes"]
                                                 if e["episode_id"] not in blocked]
    assert len({r["duplicate_group"] for r in records if not r["advice"]["blocked"]}) == 106
    assert all(x["a0"] != x["b"] for x in inputs)
    by_id = {r["episode"]["episode_id"]: r for r in records}
    for x in inputs:                                                 # a0 and b are Llama's archived ones.
        assert (x["a0"], x["b"]) == (by_id[x["episode_id"]]["a0"], by_id[x["episode_id"]]["advice"]["b"])
    assert [len(p) for p in plan["parts"]] == [150, 150, 150, 146]


def test_open_branches_are_the_archived_llama_conversations(real):
    plan, inputs, _ = real
    assert maker.check_open_messages(plan, inputs) == 596 * len(CONDITIONS)


def test_model_settings_are_those_of_the_llama_cell(real):
    plan = real[0]
    source = read_record(maker.SOURCE / "part-01" / "manifest.json")
    assert plan["settings"] == source["settings"] and plan["template_sha256"] == source["template_sha256"]
    assert plan["settings"]["model"]["revision"] == LLAMA_REVISION and plan["date_string"] == "26 Jul 2024"
    assert plan["prompts"]["sha256"] == source["prompts_sha256"]


# ---- Proposal -----------------------------------------------------------------------------------------------

def test_proposal_is_marked_and_carries_both_families(proposal):
    tmp, (_, n, calls, _) = proposal
    design = read_record(tmp / "manifest" / "design.json")
    assert n == 596 and calls == 23_840
    assert design["status"].startswith("PROPOSED") and "analysis_plan" not in design
    assert design["analysis_plan_options"] == {key: analysis_plan(key) for key in FAMILIES}
    assert "Ran chooses" in design["open_decision"]
    assert design["version"] == VERSION and design["gpu"] == "L4"
    assert design["size"] == {"planned_episodes": 600, "blocked_excluded": 4, "episodes": 596, "targets": 120,
                              "duplicate_groups": 106, "calls_per_episode": 40, "calls": 23_840}
    assert design["conditions"] == {name: list(source) for name, source in CONDITIONS.items()}
    assert design["keep_lines"] == KEEP_LINES and design["branches"] == branch_ids()
    assert design["inputs_sha256"] == sha256_file(tmp / "manifest" / "inputs.jsonl")
    assert design["replicates"]["design_sha256"] == QWEN_DESIGN_SHA256
    assert design["model"]["revision"] == LLAMA_REVISION
    assert set(design["code_sha256"]) == set(maker.CODE + maker.RUN_CODE)
    assert set(design["analysis_sha256"]) == set(maker.ANALYSIS_CODE)
    assert len(design["source"]["part_zip_sha256"]) == 8


def test_every_message_text_is_the_frozen_qwen_text(proposal):
    design = read_record(proposal[0] / "manifest" / "design.json")
    qwen = read_record(ROOT / "archive/manifests/study-v2-cs-rq3-confirm/design.json")
    assert design["example_messages"] == qwen["example_messages"]
    assert design["conditions"] == qwen["conditions"] and design["branches"] == qwen["branches"]
    assert design["keep_lines"] == qwen["keep_lines"] and design["variants"] == qwen["variants"]


def _payload(book):
    source = book.cells[2].source
    encoded = source.split("base64.b64decode(")[1].split(")")[0].strip("'\"")
    expected = source.split("hexdigest() == ")[1].split("\n")[0].strip("'\"")
    blob = base64.b64decode(encoded)
    assert hashlib.sha256(blob).hexdigest() == expected
    return blob


def test_notebook_is_valid_and_carries_the_design_and_the_local_code(proposal):
    tmp, (dest, _, _, size) = proposal
    book = nb.read(dest, as_version=4)
    nb.validate(book)
    assert book.metadata["colab"] == {"gpuType": "L4"} and "PROPOSED" in book.cells[0].source
    blob = _payload(book)
    assert len(blob) == size
    with zipfile.ZipFile(io.BytesIO(blob)) as z:
        names = set(z.namelist())
        assert {"plan.json", "inputs.jsonl", "design.json"} <= names
        assert z.read("design.json") == (tmp / "manifest" / "design.json").read_bytes()
        assert z.read("inputs.jsonl") == (tmp / "manifest" / "inputs.jsonl").read_bytes()
        for n in maker.CODE + maker.RUN_CODE:
            assert z.read(f"pilot/{n}.py") == (ROOT / "pilot" / f"{n}.py").read_bytes(), n
        assert json.loads(z.read("plan.json"))["date_string"] == "26 Jul 2024"


def test_notebook_cells_guard_the_run_and_print_nothing_about_choices(proposal):
    book = nb.read(proposal[1][0], as_version=4)
    setup, smoke, full, download = (c.source for c in book.cells[3:7])
    for needed in ("assert 'L4' in (env['gpu_name'] or '')", "template_sha256(tok) == plan['template_sha256']",
                   "date_string=plan['date_string']", "preflight(plan, inputs, render", "HF_TOKEN",
                   "'Code differs from the design'", "== '5.20.2'"):
        assert needed in setup, needed
    assert "print(os.environ" not in setup and "print(userdata" not in setup
    for cell in (setup, smoke, full, download):          # No probability, answer or share is printed on Colab.
        for forbidden in ("['raw']['raw']", "['parsed']['label']", "share", "p_a0", "summarize", "['text']"):
            assert forbidden not in cell, forbidden
    for needed in ("TECHNICAL", "DIGEST", "OPEN_VS_ARCHIVE", "branch_text(", "GiB", "SMOKE_DONE"):
        assert needed in smoke, needed
    assert "RUN_FULL = False" in full and "design['status'].startswith('FROZEN')" in full
    for needed in ("SAME_AS_SMOKE", "part.json", "sha256_file(made)", "PART_DONE", "PART_SKIPPED"):
        assert needed in full, needed
    assert "DOWNLOAD = False" in download and "files.download" in download


# ---- The notebook's cells and the collect tool, with a stand-in model -----------------------------------------

def _model(request):
    out = stand_in(request)
    return dict(out, elapsed_seconds=0.5, peak_gpu_bytes=2**30)


@pytest.fixture(scope="module")
def world(tmp_path_factory, real):
    """A frozen design (family four), then the smoke and run cells executed locally.

    The stand-in is another model with another tokeniser, so the archived input-token hashes and
    the archived p(b) of the open calls are replaced by the stand-in's; everything else in the
    inputs (questions, Llama's answers, a0, b, message hashes) is the real archive.
    """
    tmp = tmp_path_factory.mktemp("rq3-llama-run")
    plan, inputs, records = copy.deepcopy(real)
    by_episode = {e["episode_id"]: e for e in plan["episodes"]}
    for inp in inputs:
        snapshot = rebuild_snapshot(plan, by_episode[inp["episode_id"]], inp)
        for name in CONDITIONS:
            text = branch_text(plan["prompts"], f"open|{name}", inp["a0"], inp["b"], inp["chance"])
            messages = _messages(snapshot, text)
            labels = plan["items"][by_episode[inp["episode_id"]]["target_item_id"]]["labels"]
            inp["open_archived"][name]["input_ids_sha256"] = digest(render(messages))
            inp["open_archived"][name]["p_b"] = _model({"messages": messages, "labels": labels})["raw"]["raw"][inp["b"]]
    patch = pytest.MonkeyPatch()
    patch.setattr(maker, "build_inputs", lambda: (plan, inputs, records))
    maker.build(tmp / "design", tmp / "notebook.ipynb", "four")
    book = nb.read(tmp / "notebook.ipynb", as_version=4)
    content = tmp / "content"
    content.mkdir()
    space = {name: getattr(study_rq3_llama, name) for name in (
        "VARIANTS", "archive_difference", "branch_ids", "branch_text", "planned_calls", "preflight",
        "probability_digest", "run", "technical")}
    space.update(json=json, os=__import__("os"), shutil=shutil, Path=Path, commit_record=commit_record,
                 sha256_file=sha256_file, plan=plan, inputs=inputs, design=read_record(tmp / "design/design.json"),
                 NAME=VERSION, env={"gpu_name": "NVIDIA L4", "packages": {}}, code_hashes={
                     p.name: sha256_file(p) for p in sorted((ROOT / "pilot").glob("*.py"))},
                 render=render, generate=_model, facts={"context_window": 32768})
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


def test_preflight_and_smoke_cell_pass_on_the_real_inputs(world):
    _, _, printed, preflight = world
    assert preflight["episodes"] == 596 and preflight["open_calls_equal_to_archive"] == 5960
    text = "\n".join(printed)
    assert '"calls": 120, "valid_labels": 120' in text and "Branch sets as planned: True" in text
    assert text.count("DIGEST confirmation-") == 3 and "SMOKE_DONE" in text
    assert '"other_input_tokens": 0} ok' in text and "WARNING" not in text
    assert "--- branch Rrev|R0" in text and "peer's answer B or keep your answer A" in text


def test_run_cell_writes_four_verified_parts(world):
    _, content, printed, _ = world
    text = "\n".join(printed)
    assert "SAME_AS_SMOKE [True, True, True]" in text and text.count("PART_DONE") == 4
    zips = sorted(content.glob(f"{VERSION}-part-*.zip"))
    assert [z.name[-11:] for z in zips] == [f"part-0{k}.zip" for k in (1, 2, 3, 4)]
    for z in zips:
        assert sha256_file(z) in text
    part = read_record(content / VERSION / "part-04" / "part.json")
    assert len(part["episodes"]) == 146 and part["technical"]["calls"] == 146 * 40
    assert part["open_vs_archive"] == {"max_abs_p_b": 0.0, "other_input_tokens": 0}


def test_collect_unpacks_verifies_and_analyses(world, capsys):
    tmp, content, _, _ = world
    run_dir = tmp / "collected"
    zips = [str(z) for z in sorted(content.glob(f"{VERSION}-part-*.zip"))]
    tool.main(["x", *zips[:2], "--run", str(run_dir), "--design", str(tmp / "design")])
    assert "parts verified [1, 2] of 4; episodes 300 of 596" in capsys.readouterr().out
    with pytest.raises(AssertionError, match="not complete"):
        tool.main(["x", "--analyse", "--run", str(run_dir), "--design", str(tmp / "design")])
    tool.main(["x", *zips[2:], "--analyse", "--run", str(run_dir), "--design", str(tmp / "design")])
    out = capsys.readouterr().out
    assert "parts verified [1, 2, 3, 4] of 4; episodes 596 of 596" in out and "FAIL" not in out
    for needed in ("TESTED FAMILY (four: Holm over 4)", "verdict", "HEADLINE ESTIMATE (fixed in advance): "
                   "iia_gap_balanced", "AGAINST QWEN", "OPEN CALLS AGAINST THE ARCHIVED", "BY STRATUM",
                   "KEYED ANSWER", "RECORDED ANSWERS", "calls 23840 of 23840"):
        assert needed in out, needed
    summary = read_record(run_dir / "summary.json")
    assert all(summary["checks"].values()) and summary["analysis"]["episodes"] == 596
    assert summary["analysis"]["groups"] == 106 and summary["analysis"]["blocked"] == 4
    assert set(summary["analysis"]["family"]) == set(FAMILIES["four"])
    assert summary["analysis"]["family"]["iia_gap"]["verdict"] == "replicated"        # The stand-in's R favours b.
    assert all(d["max_abs"] == 0.0 for d in summary["archive_difference"].values())


def _edited(world, tmp_path, part, change):
    """A copy of the unpacked run with one JSON file of one part changed."""
    tmp, content, _, _ = world
    run_dir = tmp_path / "run"
    shutil.copytree(content / VERSION, run_dir)
    change(run_dir / f"part-{part:02d}")
    return ["x", "--run", str(run_dir), "--design", str(tmp / "design")]


def _rewrite(path, edit):
    record = json.loads(path.read_text())
    edit(record)
    path.write_text(json.dumps(record))


def test_collect_refuses_a_wrong_gpu_other_code_and_changed_or_missing_records(world, tmp_path):
    def gpu(folder):
        _rewrite(folder / "manifest.json", lambda m: m["environment"].update(gpu_name="Tesla T4"))

    def code(folder):
        _rewrite(folder / "manifest.json", lambda m: m["code_sha256"].update({"study_rq3_llama.py": "0" * 64}))

    def probability(folder):
        path = sorted((folder / "episodes").glob("*.json"))[0]
        _rewrite(path, lambda r: r["calls"]["R|BARE"]["result"]["raw"]["raw"].update(A=0.123))

    def missing(folder):
        sorted((folder / "episodes").glob("*.json"))[0].unlink()

    for n, (change, error) in enumerate(((gpu, AssertionError), (code, AssertionError),
                                         (probability, AssertionError), (missing, Exception))):
        with pytest.raises(error):
            tool.main(_edited(world, tmp_path / str(n), 2, change))


def test_collect_does_not_analyse_a_proposed_design(world, proposal, tmp_path):
    tmp, content, _, _ = world
    design_dir = tmp_path / "design"
    shutil.copytree(tmp / "design", design_dir)
    proposed = read_record(proposal[0] / "manifest" / "design.json")
    _rewrite(design_dir / "design.json", lambda d: (d.update(status=proposed["status"]), d.pop("analysis_plan")))
    with pytest.raises(AssertionError, match="design is frozen"):
        tool.main(["x", "--analyse", "--run", str(content / VERSION), "--design", str(design_dir)])
