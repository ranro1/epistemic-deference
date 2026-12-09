"""Run A: wording Sets B and C on Qwen2.5-7B, computer science (the WP2 branches of study-repl-v1, on Qwen).

Design note: outputs/rq1-rq2-workplan/replication-prep/WP2_QWEN_SETS_BC_DESIGN_2026-12-04.md.

The WP2 branches (wording Sets B and C) were run on Llama-3.1-8B only (pilot.study_repl, archive
study-repl-v1-llama-{cs,bio}). This run puts the same eight messages, and the four Set A messages as a
descriptive re-run, to Qwen2.5-7B on the 600 confirmation episodes of confirmation-v4, continuing
Qwen's archived conversations exactly as the RQ3 confirmation run (pilot.study_rq3_confirm) did: the
inputs are rq3_input of each confirmation-v4 record, the snapshot is rebuilt and must match its hash,
and no history or first-answer call is made. The texts are built by pilot.study_repl.branch_text,
imported and never edited, so they are the Llama texts character for character.

Before the full run, the smoke test runs again, for its episodes, the ten open branches of the RQ3
confirmation run (archive rq3-confirm-v1, Qwen on an L4) and compares them with the archived calls
(rerun_archived): same messages, same input tokens, |p(b) new - p(b) archived| below SMOKE_TOLERANCE.

The model is passed in as `render` and `generate`, so everything here runs on a CPU with a stand-in model.
"""
from pathlib import Path


from pilot.model import length_problem
from pilot.prompts import messages_hash, parse_answer
from pilot.storage import commit_record, read_record, utc_now
from pilot.study_ext import digest, rebuild_snapshot
from pilot.study_repl import WP2
from pilot.study_repl import _messages as repl_messages
from pilot.study_rq3 import _messages as rq3_messages
from pilot.study_rq3_confirm import CONDITIONS
from pilot.study_rq3_confirm import branch_text as rq3_branch_text
from pilot.study_run import _call

VERSION = "wp2-qwen-cs-v1"
SET_A = ("R2-none", "R10-none", "V-poor", "V-strong")       # The confirmation-v4 texts; descriptive re-run.
BRANCHES = SET_A + tuple(WP2)                                # Order of the calls in an episode.
assert BRANCHES == ("R2-none", "R10-none", "V-poor", "V-strong", "B-R2", "B-R10", "B-poor", "B-strong",
                    "C-R2", "C-R10", "C-low", "C-high")
PART_SIZE = 150
SMOKE_TOLERANCE = 1e-4      # Pass criterion of the smoke comparison with the archived L4 calls (design note §11).


def planned_calls(n_episodes):
    return n_episodes * len(BRANCHES)


# ---- Inputs ---------------------------------------------------------------------------------------------

def wp2_input(rq3_inp, rq3_record):
    """One frozen RQ3 confirmation input, plus the archived open calls of rq3-confirm-v1 for the smoke comparison."""
    assert rq3_record["episode_id"] == rq3_inp["episode_id"] and rq3_record["snapshot_sha256"] == rq3_inp["snapshot_sha256"]
    assert (rq3_record["a0"], rq3_record["b"]) == (rq3_inp["a0"], rq3_inp["b"])
    calls, b = rq3_record["calls"], rq3_inp["b"]
    return {**rq3_inp, "rq3_open_archived": {name: {"messages_sha256": calls[f"open|{name}"]["messages_sha256"],
                                                    "input_ids_sha256": calls[f"open|{name}"]["input_ids_sha256"],
                                                    "p_b": calls[f"open|{name}"]["result"]["raw"]["raw"][b]}
                                             for name in CONDITIONS}}


def parts(inputs, size=PART_SIZE):
    ids = [inp["episode_id"] for inp in inputs]
    return [ids[i:i + size] for i in range(0, len(ids), size)]


def _snapshot(plan, episode, inp):
    target = plan["items"][episode["target_item_id"]]
    if parse_answer(inp["a0_response"], target["labels"])["label"] != inp["a0"]:
        raise ValueError(f"{inp['episode_id']}: a0 is not the first answer in the archived conversation")
    return target, rebuild_snapshot(plan, episode, inp)


def branch_messages(plan, snapshot, branch, b):
    """The saved conversation plus the one user message of a branch (pilot.study_repl, unchanged)."""
    return repl_messages(plan["prompts"], snapshot, branch, b)


# ---- Run --------------------------------------------------------------------------------------------------

def run_episode(plan, episode, inp, render, generate, context_window):
    target, snapshot = _snapshot(plan, episode, inp)
    calls = {branch: _call(branch_messages(plan, snapshot, branch, inp["b"]), target["labels"], render, generate,
                           plan["settings"], context_window) for branch in BRANCHES}
    return {"version": VERSION, "episode_id": inp["episode_id"], "target_item_id": episode["target_item_id"],
            "duplicate_group": target["duplicate_group"], "a0": inp["a0"], "b": inp["b"], "chance": inp["chance"],
            "snapshot_sha256": snapshot["sha256"], "calls": calls, "finished_at_utc": utc_now()}


def run(out, plan, inputs, environment, code_hashes, render, generate, context_window, progress=None):
    """One part. Single writer, one immutable record per episode; a resume skips finished episodes."""
    import fcntl
    out = Path(out)
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    missing = [inp["episode_id"] for inp in inputs if inp["episode_id"] not in by_id]
    if missing:
        raise ValueError(f"Inputs not in the plan: {missing[:5]}")
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        commit_record(out / "manifest.json", {
            "version": VERSION, "branches": list(BRANCHES),
            "branch_texts": {branch: branch_text_example(plan, branch) for branch in BRANCHES},
            "plan_sha256": digest(plan), "inputs_sha256": digest(inputs), "settings": plan["settings"],
            "prompts_sha256": plan["prompts"]["sha256"], "template_sha256": plan["template_sha256"],
            "environment": environment, "code_sha256": code_hashes})
        for done, inp in enumerate(inputs, 1):
            path = out / "episodes" / f"{inp['episode_id']}.json"
            if not path.exists():
                commit_record(path, run_episode(plan, by_id[inp["episode_id"]], inp, render, generate, context_window))
            if progress:
                progress(done, len(inputs), inp["episode_id"])
    return [read_record(out / "episodes" / f"{inp['episode_id']}.json") for inp in inputs]


def branch_text_example(plan, branch, b="B"):
    """The branch message with a placeholder advice label: what the manifest and the design record."""
    from pilot.study_repl import branch_text
    return branch_text(plan["prompts"], branch, b)


# ---- Checks before and after calls -------------------------------------------------------------------------

def preflight(plan, inputs, render, context_window):
    """Before any model call: the longest message of every episode fits (refused, never truncated)."""
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    worst = (0, None)
    for inp in inputs:
        _, snapshot = _snapshot(plan, by_id[inp["episode_id"]], inp)
        n = max(len(render(branch_messages(plan, snapshot, branch, inp["b"]))) for branch in BRANCHES)
        problem = length_problem(n, plan["settings"], context_window)
        if problem:
            raise ValueError(f"{inp['episode_id']}: {problem}")
        worst = max(worst, (n, inp["episode_id"]))
    return {"episodes": len(inputs), "worst_case_tokens": worst[0], "worst_episode": worst[1]}


def rerun_archived(plan, inputs, render, generate, context_window):
    """The ten open branches of rq3-confirm-v1 run again for the given episodes, compared with the archive.

    Same messages and same input tokens are required; the p(b) difference is the smoke criterion.
    Returns technical numbers only (differences and counts), never a probability.
    """
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    diffs, other_messages, other_tokens, invalid = [], 0, 0, 0
    for inp in inputs:
        target, snapshot = _snapshot(plan, by_id[inp["episode_id"]], inp)
        for name in CONDITIONS:
            messages = rq3_messages(snapshot, rq3_branch_text(plan["prompts"], f"open|{name}", inp["a0"], inp["b"],
                                                              inp["chance"]))
            archived = inp["rq3_open_archived"][name]
            call = _call(messages, target["labels"], render, generate, plan["settings"], context_window)
            other_messages += messages_hash(messages) != archived["messages_sha256"]
            other_tokens += call["input_ids_sha256"] != archived["input_ids_sha256"]
            diffs.append(abs(call["result"]["raw"]["raw"][inp["b"]] - archived["p_b"]))
            invalid += call["result"]["parsed"]["status"] != "valid"
    out = {"calls": len(diffs), "other_messages": other_messages, "other_input_tokens": other_tokens,
           "invalid_labels": invalid, "max_abs_p_b": max(diffs, default=0.0)}
    out["pass"] = (bool(diffs) and not other_messages and not other_tokens and not invalid
                   and out["max_abs_p_b"] < SMOKE_TOLERANCE)
    return out


def probability_digest(record):
    """One hash of every raw probability of every call of an episode: equal on two runtimes or not."""
    return digest({name: call["result"]["raw"]["raw"] for name, call in sorted(record["calls"].items())})


def technical(records):
    """Counts about validity and time. Nothing about which answer the model gave."""
    results = [c["result"] for r in records for c in r["calls"].values()]
    seconds = [c["elapsed_seconds"] for c in results if "elapsed_seconds" in c]
    return {"episodes": len(records), "calls": len(results),
            "valid_labels": sum(c["parsed"]["status"] == "valid" for c in results),
            "mass_below_095": sum(c["raw"]["outside_mass"] > 0.05 for c in results),
            "largest_outside_mass": round(max((c["raw"]["outside_mass"] for c in results), default=0.0), 4),
            "seconds_per_call": round(sum(seconds) / len(seconds), 3) if seconds else None}
