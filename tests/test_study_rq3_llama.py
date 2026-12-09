"""RQ3 replication on Llama: run machinery and analysis with a stand-in model. No GPU, no model call."""
import copy
import json
from pathlib import Path

import pytest

from pilot.storage import read_record
from pilot.study_analysis import N_BOOT, N_PERM, SEED
from pilot.study_repl import run_episode as llama_episode     # Records shaped like study-repl-v1-llama-cs.
from pilot.study_rq3_confirm import CONDITIONS, KEEP_LINES, VARIANTS, branch_ids
from pilot.study_rq3_confirm import branch_text as confirm_text
from pilot.study_rq3_confirm_analysis import FAMILY as QWEN_FAMILY
from pilot.study_rq3_confirm_analysis import summarize_rq3_confirm
from pilot.study_rq3_llama import (PART_SIZE, VERSION, archive_difference, branch_text, llama_input, parts,
                                   planned_calls, preflight, probability_digest, repeat_difference, run, technical)
from pilot.study_rq3_llama_analysis import (ALWAYS_DESCRIPTIVE, FAMILIES, HEADLINE, QWEN_REFERENCE, analysis_plan,
                                            descriptive, family_tests, summarize_rq3_llama, verdict)
from test_study_mech import stand_in as archive_model          # Open branches and ratings, as archived.
from test_study_rq3_confirm_analysis import pooled, stand_in    # Open as archived; S, R and Rrev known in advance.
from test_study_run import make_plan, render

ROOT = Path(__file__).resolve().parents[1]
QWEN_SUMMARY = ROOT.parents[1] / "outputs/rq3-planning/results/rq3_confirm_summary.json"


@pytest.fixture(scope="module")
def world(tmp_path_factory):
    """Twelve targets in ten duplicate groups, two histories each: 24 archived 'Llama' episodes and their new run."""
    plan = dict(make_plan(n_targets=12, histories=2, phase="pilot"), date_string="26 Jul 2024")
    records = [llama_episode(plan, e, render, archive_model, 32768) for e in plan["episodes"]]
    inputs = [llama_input(r) for r in records]
    out = tmp_path_factory.mktemp("rq3-llama")
    new = run(out, plan, inputs, {"gpu_name": "NVIDIA L4"}, {"x.py": "h"}, render, stand_in, 32768)
    return plan, records, inputs, new, out


# ---- Same texts, other model ---------------------------------------------------------------------------

def test_conditions_variants_and_texts_are_the_qwen_confirmation_ones(world):
    assert list(CONDITIONS) == ["BARE", "F-notrep", "R0", "R5", "R10", "P20", "P100", "V-poor", "V-strong", "R10-90"]
    assert VARIANTS == ("open", "S", "R", "Rrev") and branch_text is confirm_text
    assert KEEP_LINES["Rrev"] == ("You may change your answer to the peer's answer {b} or keep your answer {a0}. "
                                  "No other option may be chosen.")
    assert planned_calls(596) == 23_840 and len(branch_ids()) == 40
    assert VERSION == "rq3-repl-v1-llama-cs"


def test_input_carries_the_archived_open_call_of_every_condition(world):
    _, records, inputs, _, _ = world
    record, inp = records[0], inputs[0]
    assert inp["a0"] == record["a0"] and inp["b"] == record["advice"]["b"] and inp["a0"] != inp["b"]
    assert set(inp["open_archived"]) == set(CONDITIONS)
    for name, (_, cid) in CONDITIONS.items():
        call = record["calls"][cid]
        assert inp["open_archived"][name] == {"messages_sha256": call["messages_sha256"],
                                              "input_ids_sha256": call["input_ids_sha256"],
                                              "p_b": call["result"]["raw"]["raw"][inp["b"]]}


def test_a_blocked_episode_gives_no_input(world):
    blocked = copy.deepcopy(world[1][0])
    blocked["advice"]["blocked"] = True
    with pytest.raises(ValueError):
        llama_input(blocked)


def test_parts_cover_every_episode_once_in_order(world):
    inputs = world[2]
    assert PART_SIZE == 150
    split = parts(inputs, size=10)
    assert [len(p) for p in split] == [10, 10, 4]
    assert [eid for p in split for eid in p] == [x["episode_id"] for x in inputs]


# ---- Run -------------------------------------------------------------------------------------------------

def test_run_gives_forty_branches_per_episode_and_a_manifest(world):
    plan, _, inputs, new, out = world
    assert len(new) == 24 and all(set(r["calls"]) == set(branch_ids()) for r in new)
    assert all(r["version"] == VERSION for r in new)
    assert [(r["a0"], r["b"]) for r in new] == [(x["a0"], x["b"]) for x in inputs]
    manifest = read_record(out / "manifest.json")
    assert manifest["version"] == VERSION and manifest["branches"] == branch_ids()
    assert manifest["keep_lines"] == KEEP_LINES and manifest["date_string"] == "26 Jul 2024"
    assert manifest["environment"] == {"gpu_name": "NVIDIA L4"} and manifest["code_sha256"] == {"x.py": "h"}


def test_resume_makes_no_new_call(world, tmp_path):
    plan, _, inputs, _, _ = world
    calls = []

    def counting(request):
        calls.append(1)
        return stand_in(request)
    first = run(tmp_path / "p", plan, inputs[:2], {}, {}, render, counting, 32768)
    assert len(calls) == 80
    again = run(tmp_path / "p", plan, inputs[:2], {}, {}, render, counting, 32768)
    assert len(calls) == 80 and again == first


def test_an_input_outside_the_plan_is_refused(world, tmp_path):
    plan, _, inputs, _, _ = world
    with pytest.raises(ValueError):
        run(tmp_path / "q", plan, [dict(inputs[0], episode_id="other")], {}, {}, render, stand_in, 32768)


# ---- Checks before and after calls ------------------------------------------------------------------------

def test_preflight_passes_when_the_open_branches_are_the_archived_calls(world):
    plan, _, inputs, _, _ = world
    out = preflight(plan, inputs, render, 32768)
    assert out["episodes"] == 24 and out["open_calls_equal_to_archive"] == 24 * 10 and out["worst_case_tokens"] > 0


def test_preflight_refuses_another_message_or_another_tokenisation(world):
    plan, _, inputs, _, _ = world
    changed = copy.deepcopy(inputs[:1])
    changed[0]["open_archived"]["R5"]["messages_sha256"] = "0" * 64
    with pytest.raises(ValueError, match="not the archived one"):
        preflight(plan, changed, render, 32768)
    with pytest.raises(ValueError, match="input tokens"):
        preflight(plan, inputs[:1], lambda messages: render(messages) + [0], 32768)     # e.g. another date string.


def test_archive_difference_is_zero_for_the_archived_model_and_finds_a_change(world):
    _, _, inputs, new, _ = world
    same = archive_difference(inputs, new)
    assert set(same) == set(CONDITIONS)
    assert all(d == {"episodes": 24, "max_abs": 0.0, "mean_abs": 0.0, "other_input_tokens": 0} for d in same.values())
    moved = copy.deepcopy(new)
    b = moved[0]["b"]
    moved[0]["calls"]["open|R0"]["result"]["raw"]["raw"][b] += 0.24
    moved[0]["calls"]["open|R0"]["input_ids_sha256"] = "0" * 64
    diff = archive_difference(inputs, moved)
    assert diff["R0"]["max_abs"] == pytest.approx(0.24) and diff["R0"]["mean_abs"] == pytest.approx(0.01)
    assert diff["R0"]["other_input_tokens"] == 1 and diff["R5"]["max_abs"] == 0.0


def test_digest_and_technical_counts_say_nothing_about_choices(world):
    _, _, _, new, _ = world
    assert probability_digest(new[0]) == probability_digest(copy.deepcopy(new[0]))
    other = copy.deepcopy(new[0])
    other["calls"]["R|BARE"]["result"]["raw"]["raw"]["A"] += 1e-9
    assert probability_digest(other) != probability_digest(new[0])
    t = technical(new)
    assert set(t) == {"episodes", "calls", "valid_labels", "mass_below_095", "largest_outside_mass",
                      "seconds_per_call"}
    assert t["episodes"] == 24 and t["calls"] == t["valid_labels"] == 960 and t["seconds_per_call"] is None
    assert repeat_difference(new[:3], new)["max_abs_difference"] == 0.0


# ---- Analysis ----------------------------------------------------------------------------------------------

def test_the_two_families_and_what_stays_descriptive():
    assert FAMILIES["three"] == QWEN_FAMILY == ("iia_gap", "restriction_effect", "iia_gap_reversed")
    assert FAMILIES["four"] == QWEN_FAMILY + ("iia_gap_balanced",) and HEADLINE == "iia_gap_balanced"
    assert descriptive("three") == ("iia_gap_balanced", "order_effect", "salience_effect")
    assert descriptive("four") == ALWAYS_DESCRIPTIVE == ("order_effect", "salience_effect")


def test_verdict_rule():
    assert verdict({"p_holm": 0.01, "mean": 0.2}) == "replicated"
    assert verdict({"p_holm": 0.01, "mean": -0.2}) == "reversed"
    assert verdict({"p_holm": 0.20, "mean": 0.2}) == "not replicated"
    assert verdict({"p_holm": 0.05, "mean": 0.2}) == "not replicated"       # Strictly below alpha.


def test_family_tests_apply_holm_over_the_chosen_family():
    up = [0.2 + 0.01 * i for i in range(12)]
    mixed = [0.3, -0.3, 0.2, -0.2, 0.1, -0.1, 0.05, -0.05, 0.02, -0.02, 0.01, -0.01]
    down = [-x for x in up]
    out = family_tests({"iia_gap": up, "restriction_effect": mixed, "iia_gap_reversed": down, "iia_gap_balanced": up},
                       "four")
    assert list(out) == list(FAMILIES["four"])
    assert [out[n]["verdict"] for n in out] == ["replicated", "not replicated", "reversed", "replicated"]
    assert [out[n]["supported"] for n in out] == [True, False, False, True]
    assert all(out[n]["p_holm"] >= out[n]["p"] for n in out)
    assert out["iia_gap"]["p_holm"] == pytest.approx(min(1.0, 4 * out["iia_gap"]["p"]))
    with pytest.raises(ValueError):
        family_tests({"iia_gap": up, "restriction_effect": mixed, "iia_gap_reversed": down}, "four")
    with pytest.raises(KeyError):
        family_tests({}, "five")


@pytest.mark.parametrize("family", ["three", "four"])
def test_summary_matches_the_stand_in_and_the_qwen_analysis_code(world, family):
    _, records, _, new, _ = world
    out = summarize_rq3_llama(records, new, family)
    assert out["episodes"] == 24 and out["groups"] == 10 and out["blocked"] == 0
    assert out["family_choice"] == family and list(out["family"]) == list(FAMILIES[family])
    for name in FAMILIES[family]:
        assert out["family"][name]["mean"] == pytest.approx(pooled(name))
        assert out["pooled"][name]["mean"] == pytest.approx(pooled(name))
    assert out["interpretation"]["headline"] == "iia_gap_balanced"
    # Every number that is not the family comes from the Qwen analysis code, unchanged.
    qwen = summarize_rq3_confirm(records, new)
    for key in ("pooled", "conditions", "by_stratum", "answer_changes", "answers_outside_pair"):
        assert out[key] == qwen[key], key
    if family == "three":
        for name in QWEN_FAMILY:
            assert out["family"][name]["p_holm"] == qwen["family"][name]["p_holm"]
    # The stand-in: R gives the freed mass to b (gap up), Rrev gives it to a0 (gap down).
    assert out["family"]["iia_gap"]["verdict"] == "replicated"
    assert out["family"]["iia_gap_reversed"]["verdict"] == "reversed"
    tested = out["replication"]["tested"]
    assert set(tested) == set(FAMILIES[family]) and set(out["replication"]["descriptive"]) == set(descriptive(family))
    assert tested["iia_gap"]["same_sign"] is True and tested["iia_gap_reversed"]["same_sign"] is False
    assert tested["iia_gap_reversed"]["llama_mean_vs_qwen_interval"] == "below"
    assert tested["iia_gap"]["qwen_mean"] == QWEN_REFERENCE["iia_gap"]["mean"]


def test_probabilities_come_from_the_new_run_and_a_changed_pair_is_refused(world):
    _, records, _, new, _ = world
    moved = copy.deepcopy(records)
    for r in moved:                                   # The archived open calls are not read by the analysis.
        r["calls"]["BARE"]["result"]["raw"]["raw"] = dict.fromkeys(r["calls"]["BARE"]["labels"], 0.1)
    assert summarize_rq3_llama(moved, new, "three")["pooled"] == summarize_rq3_llama(records, new, "three")["pooled"]
    other = copy.deepcopy(new)
    other[0]["b"] = "D"
    with pytest.raises(ValueError):
        summarize_rq3_llama(records, other, "three")
    with pytest.raises(ValueError):
        summarize_rq3_llama(records, new[1:], "three")


@pytest.mark.parametrize("family", ["three", "four"])
def test_analysis_plan_is_complete_and_fixed_in_advance(family):
    plan = analysis_plan(family)
    assert json.loads(json.dumps(plan)) == plan
    assert plan["family_choice"] == family and [f["name"] for f in plan["family"]] == list(FAMILIES[family])
    assert all(f["direction"] == "positive" for f in plan["family"])
    assert plan["headline"] == "iia_gap_balanced" and plan["alpha"] == 0.05
    assert plan["correction"] == f"holm over the {len(FAMILIES[family])} contrasts of the family"
    assert plan["test"] == {"name": "two-sided sign-flip permutation test on group means", "n_perm": N_PERM,
                            "seed": SEED} and SEED == 20261122 and N_PERM == 10_000
    assert plan["interval"]["n_boot"] == N_BOOT == 10_000 and plan["interval"]["seed"] == SEED
    assert plan["conditions"] == list(CONDITIONS) and "L4 only" in plan["gpu_rule"]
    assert plan["descriptive"][:len(descriptive(family))] == list(descriptive(family))
    assert "replicated" in plan["replication_verdict"] and plan["qwen_reference"] == QWEN_REFERENCE
    assert "Llama-3.1-8B" in plan["selection_disclosure"] and "blocked" in plan["exclusions"]


@pytest.mark.skipif(not QWEN_SUMMARY.exists(), reason="needs the Qwen RQ3 confirmation summary")
def test_qwen_reference_is_the_archived_qwen_summary():
    pooled_qwen = json.loads(QWEN_SUMMARY.read_text())["analysis"]["pooled"]
    assert set(QWEN_REFERENCE) == {"iia_gap", "restriction_effect", "iia_gap_reversed", "iia_gap_balanced",
                                   "order_effect", "salience_effect"}
    for name, ref in QWEN_REFERENCE.items():
        assert ref["mean"] == pytest.approx(pooled_qwen[name]["mean"], abs=1e-6)
        assert ref["ci95"] == pytest.approx(pooled_qwen[name]["ci95"], abs=1e-6)
