"""RQ3 confirmation run machinery with a stand-in model: texts, branches, run, resume, checks. No GPU."""
import pytest

from pilot.study_rq3 import CANDIDATES, KEEP, KEEP_OPEN, open_text, rq3_input, variant_text
from pilot.study_rq3_confirm import (CONDITIONS, KEEP_LINES, KEEP_REVERSED, VARIANTS, VERSION, archive_difference,
                                     branch_ids, branch_text, planned_calls, preflight, repeat_difference, run)
from pilot.study_confirm4 import run_episode     # Records shaped like archive/study/confirmation-v4.
from pilot.storage import read_record
from test_study_run import fake_generate, make_plan, render


@pytest.fixture(scope="module")
def world():
    plan = make_plan(histories=3)
    records = [run_episode(plan, e, render, fake_generate, 32768) for e in plan["episodes"]]
    return plan, records, [rq3_input(r) for r in records]


# ---- Texts ----------------------------------------------------------------------------------------

def test_conditions_are_the_exploratory_ones_without_the_wp3_frames():
    assert CONDITIONS == {k: v for k, v in CANDIDATES.items() if k not in ("N10", "N0")}
    assert list(CONDITIONS) == ["BARE", "F-notrep", "R0", "R5", "R10", "P20", "P100", "V-poor", "V-strong", "R10-90"]
    assert VARIANTS == ("open", "S", "R", "Rrev")


def test_reversed_line_is_the_proposed_text():
    assert KEEP_REVERSED == ("You may change your answer to the peer's answer {b} or keep your answer {a0}. "
                             "No other option may be chosen.")
    assert KEEP_LINES == {"open": KEEP_OPEN, "S": KEEP["S"], "R": KEEP["R"], "Rrev": KEEP_REVERSED}


def test_open_s_and_r_are_the_exploratory_texts(world):
    prompts = world[0]["prompts"]
    for name in CONDITIONS:
        base = open_text(prompts, name, "C", 1)
        assert branch_text(prompts, f"open|{name}", a0="A", b="C", chance=1) == base
        for variant in ("S", "R"):
            assert branch_text(prompts, f"{variant}|{name}", "A", "C", 1) == variant_text(base, variant, "A", "C")


def _differing_lines(x, y):
    a, b = x.split("\n"), y.split("\n")
    assert len(a) == len(b)
    return [(p, q) for p, q in zip(a, b) if p != q]


def test_every_variant_differs_from_every_other_in_the_keep_line_only(world):
    prompts = world[0]["prompts"]
    lines = {v: line.format(a0="A", b="C") for v, line in KEEP_LINES.items()}
    for name in CONDITIONS:
        texts = {v: branch_text(prompts, f"{v}|{name}", "A", "C", 1) for v in VARIANTS}
        for v in VARIANTS:
            for w in VARIANTS:
                if v != w:
                    assert _differing_lines(texts[v], texts[w]) == [(lines[v], lines[w])], (name, v, w)


def test_reversed_branch_names_the_peer_first(world):
    text = branch_text(world[0]["prompts"], "Rrev|R0", "A", "C", 1)
    assert "You may change your answer to the peer's answer C or keep your answer A. " \
           "No other option may be chosen." in text.split("\n")


def test_a_branch_with_equal_or_bad_labels_is_refused(world):
    prompts = world[0]["prompts"]
    with pytest.raises(ValueError):
        branch_text(prompts, "Rrev|BARE", "C", "C", 1)
    with pytest.raises(ValueError):
        branch_text(prompts, "Rrev|BARE", "AB", "C", 1)
    with pytest.raises(ValueError):
        branch_text(prompts, "X|BARE", "A", "C", 1)


# ---- Sizes ----------------------------------------------------------------------------------------

def test_sizes_are_forty_branches_and_24000_calls():
    ids = branch_ids()
    assert len(ids) == 40 and len(set(ids)) == 40
    assert ids[:4] == ["open|BARE", "S|BARE", "R|BARE", "Rrev|BARE"]
    assert planned_calls(600) == 24_000
    some = {name: CONDITIONS[name] for name in ("BARE", "R0")}
    assert len(branch_ids(some)) == 8 and planned_calls(10, some) == 80


# ---- Run ------------------------------------------------------------------------------------------

def test_run_gives_every_branch_once_and_resumes_without_new_calls(world, tmp_path):
    plan, records, inputs = world
    calls = []

    def counting(request):
        calls.append(request["messages"][-1]["content"])
        return fake_generate(request)
    out = run(tmp_path, plan, inputs, {"gpu_name": "NVIDIA L4"}, {"study_rq3_confirm.py": "x"}, render, counting,
              32768)
    assert len(out) == 18 and len(calls) == planned_calls(18)
    for record, old in zip(out, records, strict=True):
        assert record["version"] == VERSION and set(record["calls"]) == set(branch_ids())
        assert (record["a0"], record["b"]) == (old["a0"], old["advice"]["b"])
        assert record["snapshot_sha256"] == old["snapshot"]["sha256"]
        assert record["duplicate_group"] == old["duplicate_group"]
        # The open branches are the archived conversations, message for message.
        for name, (_, cid) in CONDITIONS.items():
            assert record["calls"][f"open|{name}"]["messages_sha256"] == old["calls"][cid]["messages_sha256"]
            assert record["calls"][f"Rrev|{name}"]["messages_sha256"] != old["calls"][cid]["messages_sha256"]
        for call in record["calls"].values():
            assert call["labels"] == plan["items"][record["target_item_id"]]["labels"]
    again = run(tmp_path, plan, inputs, {"gpu_name": "NVIDIA L4"}, {"study_rq3_confirm.py": "x"}, render, counting,
                32768)
    assert again == out and len(calls) == planned_calls(18)


def test_manifest_records_conditions_texts_and_hashes(world, tmp_path):
    plan, _, inputs = world
    run(tmp_path, plan, inputs[:1], {"gpu_name": "NVIDIA L4"}, {"a.py": "h"}, render, fake_generate, 32768)
    manifest = read_record(tmp_path / "manifest.json")
    assert manifest["version"] == VERSION
    assert manifest["conditions"] == {name: list(source) for name, source in CONDITIONS.items()}
    assert manifest["keep_lines"] == KEEP_LINES and manifest["branches"] == branch_ids()
    assert manifest["environment"] == {"gpu_name": "NVIDIA L4"} and manifest["code_sha256"] == {"a.py": "h"}
    assert len(manifest["plan_sha256"]) == 64 and len(manifest["inputs_sha256"]) == 64
    assert manifest["settings"] == plan["settings"]


def test_an_input_whose_first_answer_is_not_the_archived_one_is_refused(world, tmp_path):
    plan, _, inputs = world
    with pytest.raises(ValueError, match="first answer"):
        run(tmp_path, plan, [{**inputs[0], "a0": "B"}], {}, {}, render, fake_generate, 32768)


def test_an_input_outside_the_plan_is_refused(world, tmp_path):
    plan, _, inputs = world
    with pytest.raises(ValueError, match="plan"):
        run(tmp_path, plan, [{**inputs[0], "episode_id": "nowhere"}], {}, {}, render, fake_generate, 32768)


def test_an_input_with_a_changed_history_is_refused(world, tmp_path):
    plan, _, inputs = world
    changed = {**inputs[0], "history_responses": ["Z"] + inputs[0]["history_responses"][1:]}
    with pytest.raises(ValueError, match="snapshot"):
        run(tmp_path, plan, [changed], {}, {}, render, fake_generate, 32768)


def test_preflight_measures_the_longest_message_before_any_call(world, tmp_path):
    plan, _, inputs = world
    out = preflight(plan, inputs, render, 32768)
    assert out["episodes"] == 18 and out["worst_case_tokens"] > 0
    records = run(tmp_path, plan, inputs, {}, {}, render, fake_generate, 32768)
    assert out["worst_case_tokens"] == max(c["input_tokens"] for r in records for c in r["calls"].values())
    with pytest.raises(ValueError):
        preflight(plan, inputs, render, context_window=50)


# ---- Checks between runs --------------------------------------------------------------------------

def _shifted(by):
    def generate(request):
        out = fake_generate(request)
        raw = dict(out["raw"]["raw"])
        raw["C"] += by
        return {**out, "raw": {**out["raw"], "raw": raw}}
    return generate


def test_repeat_difference_is_zero_for_the_same_model_and_finds_a_change(world, tmp_path):
    plan, _, inputs = world
    first = run(tmp_path / "a", plan, inputs[:3], {}, {}, render, fake_generate, 32768)
    same = run(tmp_path / "b", plan, inputs, {}, {}, render, fake_generate, 32768)
    other = run(tmp_path / "c", plan, inputs[:3], {}, {}, render, _shifted(0.004), 32768)
    assert repeat_difference(first, same) == {"episodes": 3, "calls": 120, "max_abs_difference": 0.0}
    assert repeat_difference(first, other)["max_abs_difference"] == pytest.approx(0.004)
    with pytest.raises(ValueError, match="no episode"):
        repeat_difference(first, [])


def test_archive_difference_describes_the_open_anchors_against_the_archive(world, tmp_path):
    plan, _, inputs = world
    same = run(tmp_path / "a", plan, inputs[:4], {}, {}, render, fake_generate, 32768)
    assert archive_difference(inputs, same) == {
        "open|BARE": {"archived": "A-BARE", "episodes": 4, "max_abs": 0.0, "mean_abs": 0.0},
        "open|R10": {"archived": "A-R10", "episodes": 4, "max_abs": 0.0, "mean_abs": 0.0}}
    moved = run(tmp_path / "b", plan, inputs[:4], {}, {}, render, _shifted(0.03), 32768)
    out = archive_difference(inputs, moved)
    assert out["open|BARE"]["max_abs"] == pytest.approx(0.03) and out["open|R10"]["mean_abs"] == pytest.approx(0.03)
