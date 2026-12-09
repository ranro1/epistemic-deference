"""Episode runner and analysis of the main study with a stand-in model; no real items or GPU."""
import re

import pytest

from pilot.prompts import parse_answer
from pilot.storage import StorageError
from pilot.study import CORE, GRID, load_prompts, plan_episodes
from pilot.study_analysis import (CONTRASTS, episode_rows, group_means, holm, logit, sign_flip_p, summarize,
                                  variance_components)
from pilot.study_run import preflight, run, run_episode
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
LABELS = list("ABCDEFGHIJ")
SETTINGS = {"generation": {"max_new_tokens": 16}, "limits": {"input_cap_tokens": 8192}}


def make_plan(n_items=30, n_targets=6, histories=2, phase="exploration"):
    items = {f"rev:test:{i}": {"item_id": f"rev:test:{i}", "question": f"Question {i}?",
                               "options": [f"option {i}-{j}" for j in range(10)], "labels": LABELS,
                               "gold_label": LABELS[i % 10], "duplicate_group": f"dg-{i // 2 if i < 4 else i}",
                               "source_name": "synthetic"} for i in range(n_items)}
    groups = {i: it["duplicate_group"] for i, it in items.items()}
    episodes = plan_episodes(list(items)[:n_targets], items, groups, histories, master_seed=1, phase=phase)
    return {"items": items, "prompts": load_prompts(ROOT / "prompts_study"), "settings": SETTINGS,
            "template_sha256": "t", "split": {"seed": 0}, "episodes": episodes}


def render(messages):
    return list(range(sum(len(m["content"]) for m in messages) // 4))


def fake_generate(request):
    """A answers A first; in a revision p(b) rises with the record and the stated confidence."""
    last = request["messages"][-1]["content"]
    labels = request["labels"]
    raw = {lab: 0.02 for lab in labels}
    raw["A"], raw["C"] = 0.60, 0.20
    advised = re.search(r"current question: (\w)\.", last)
    if advised:
        record = re.search(r"answered (\d+) of", last)
        confidence = re.search(r"answer: (\d+)%", last)
        shift = 0.02 * (int(record.group(1)) if record else 5) + (int(confidence.group(1)) / 400 if confidence else 0.05)
        raw[advised.group(1)] += shift
        raw["A"] -= shift
    text = max(raw, key=raw.get)
    return {"raw": {"raw": raw, "outside_mass": 1 - sum(raw.values())}, "sampling": dict(raw), "text": text,
            "parsed": parse_answer(text, labels)}


def test_episode_has_eleven_initial_calls_and_every_branch():
    plan = make_plan()
    record = run_episode(plan, plan["episodes"][0], render, fake_generate, 32768)
    assert list(record["calls"])[:11] == [f"h{n:02d}" for n in range(1, 11)] + ["target"]
    assert set(record["calls"]) - set(list(record["calls"])[:11]) == set(GRID)
    assert record["a0"] == "A" and record["advice"]["b"] == "C" and record["advice"]["b_rank"] == 2
    assert record["snapshot"]["messages"][-1] == {"role": "assistant", "content": "A"}
    assert len(record["snapshot"]["messages"]) == 1 + 2 * 11
    # Longer conversations are longer inputs; all branches extend the same saved conversation.
    assert record["calls"]["h01"]["input_tokens"] < record["calls"]["target"]["input_tokens"] \
        < record["calls"]["CTRL"]["input_tokens"] < record["calls"]["R2-90"]["input_tokens"]


def test_invalid_a0_blocks_the_episode_without_branches():
    plan = make_plan()

    def bad(request):
        out = fake_generate(request)
        return {**out, "text": "I think A", "parsed": parse_answer("I think A", request["labels"])}
    record = run_episode(plan, plan["episodes"][0], render, bad, 32768)
    assert record["advice"] == {"blocked": True, "b": None} and record["snapshot"] is None
    assert set(record["calls"]) == {f"h{n:02d}" for n in range(1, 11)} | {"target"}


def test_overlong_input_is_refused_not_truncated():
    plan = make_plan()
    with pytest.raises(ValueError):
        run_episode(plan, plan["episodes"][0], render, fake_generate, context_window=50)
    with pytest.raises(ValueError):
        preflight(plan, render, context_window=50)
    assert preflight(plan, render, 32768)["episodes"] == len(plan["episodes"])


def test_run_resumes_without_regenerating_and_refuses_a_changed_environment(tmp_path):
    plan = make_plan()
    ids = [e["episode_id"] for e in plan["episodes"]]
    calls = []

    def counting(request):
        calls.append(1)
        return fake_generate(request)
    run(tmp_path, plan, ids[:2], {"gpu": "x"}, {}, render, counting, 32768)
    first = len(calls)
    records = run(tmp_path, plan, ids[:3], {"gpu": "x"}, {}, render, counting, 32768)
    assert first == 2 * 30 and len(calls) == 3 * 30 and len(records) == 3
    with pytest.raises(StorageError):
        run(tmp_path, plan, ids[:3], {"gpu": "y"}, {}, render, counting, 32768)


def test_confirmation_episodes_run_the_core_only():
    plan = make_plan(phase="confirmation")
    record = run_episode(plan, plan["episodes"][0], render, fake_generate, 32768)
    assert set(record["calls"]) - {f"h{n:02d}" for n in range(1, 11)} - {"target"} == set(CORE)
    assert summarize([run_episode(plan, e, render, fake_generate, 32768) for e in plan["episodes"]])["confirmatory"]


# ---- Analysis -----------------------------------------------------------------------------------

def test_logit_is_clipped_and_symmetric():
    assert logit(0.5) == 0 and logit(0.0) == logit(0.001) == pytest.approx(-logit(0.999))
    assert abs((logit(0.02) - logit(0.01)) - (logit(2 / 3) - logit(0.5))) < 0.02  # Odds double in both.


def test_holm_and_sign_flip():
    assert holm({"a": 0.01, "b": 0.04, "c": 0.03}) == {"a": 0.03, "c": 0.06, "b": 0.06}
    assert sign_flip_p([1.0] * 12) < 0.001
    assert sign_flip_p([1, -1, 1, -1, 1, -1, 1, -1]) == 1.0


def test_summary_recovers_the_planted_effects_by_duplicate_group():
    plan = make_plan()
    records = [run_episode(plan, e, render, fake_generate, 32768) for e in plan["episodes"]]
    rows = episode_rows(records)
    assert len(group_means(rows, CONTRASTS["rq2_confidence"])) == 4  # Six targets, two pairs of duplicates.
    out = summarize(records)
    assert out["episodes"] == 12 and out["blocked"] == 0 and out["a0_not_argmax"] == 0
    conf = out["confirmatory"]
    assert conf["rq1_record_trend"]["mean"] > 0 and conf["rq2_confidence"]["mean"] > 0
    assert conf["rq2_confidence"]["percentage_points"]["mean"] == pytest.approx(0.15)
    assert set(conf["rq1_record_trend"]["clip_sensitivity"]) == {"0.0001", "0.01"}
    assert out["cells"]["R10-90"]["p"] > out["cells"]["R2-30"]["p"] > out["cells"]["CTRL"]["p"]
    assert out["cue_weights"]["n_groups"] == 4
    assert variance_components(rows, CONTRASTS["rq2_confidence"])["histories"] == 2
