"""RQ3 replication on a second model: the restricted choice set on Llama-3.1-8B, computer science.

Design note: outputs/rq3-planning/RQ3_LLAMA_REPLICATION_2026-12-02.md.
Spec of the experiment it replicates: outputs/rq3-planning/RQ3_DESIGN_SPEC_2026-11-30.md.

The RQ3 confirmation run (pilot.study_rq3_confirm, archive rq3-confirm-v1) was Qwen2.5-7B on the
600 episodes of confirmation-v4. The replication of RQ1 and RQ2 (pilot.study_repl, archive
study-repl-v1-llama-cs) ran those same 600 episodes (same target question, same ten history
questions) on Llama-3.1-8B and saved each conversation up to Llama's own first answer a0, with
the peer's answer b chosen from Llama's own probabilities by the rule of the study
(pilot.study.choose_advice). This run continues those saved Llama conversations.

Everything a branch says is the Qwen run's text: the same ten conditions, the same four
keep-or-change lines (open, S, R, Rrev), built by the same functions, which are imported from
pilot.study_rq3_confirm and never edited. Only the model, and therefore a0 and b, change.

Self-contained, as the Qwen run was: the open branch is run again here, so every compared
probability comes from this run. The archived open calls were made on an L4 as well, so the
re-run open calls should also reproduce them; archive_difference reports whether they do. It
is a description and a warning, never a gate.

The run is made in parts (one folder, manifest and zip each), so a lost Colab runtime costs
one part at most. The model is passed in as `render` and `generate`, so everything here runs on
a CPU with a stand-in model.
"""
from pathlib import Path

from pilot.prompts import messages_hash
from pilot.storage import commit_record, read_record
from pilot.study_ext import digest, rebuild_snapshot
from pilot.study_rq3 import _messages, rq3_input
from pilot.study_rq3_confirm import CONDITIONS, KEEP_LINES, VARIANTS, branch_ids, branch_text, planned_calls
from pilot.study_rq3_confirm import preflight as length_preflight
from pilot.study_rq3_confirm import repeat_difference  # noqa: F401  (used by the notebook)
from pilot.study_rq3_confirm import run_episode as confirm_episode

VERSION = "rq3-repl-v1-llama-cs"
PART_SIZE = 150            # Episodes per part: about an hour on an L4.


# ---- Inputs from the Llama archive --------------------------------------------------------------------

def llama_input(record, conditions=CONDITIONS):
    """What one archived Llama episode contributes: its conversation, a0, b, and its archived open calls.

    open_archived holds, per condition, what identifies the archived open call (the hashes of
    its messages and of its input tokens) and its p(b), to compare the re-run open call with.
    """
    calls, b = record["calls"], record["advice"]["b"]
    return {**rq3_input(record),
            "open_archived": {name: {"messages_sha256": calls[cid]["messages_sha256"],
                                     "input_ids_sha256": calls[cid]["input_ids_sha256"],
                                     "p_b": calls[cid]["result"]["raw"]["raw"][b]}
                              for name, (_, cid) in conditions.items()}}


def parts(inputs, size=PART_SIZE):
    """The episode ids of each part, in input order."""
    ids = [inp["episode_id"] for inp in inputs]
    return [ids[i:i + size] for i in range(0, len(ids), size)]


# ---- Checks before the first call -------------------------------------------------------------------------

def preflight(plan, inputs, render, context_window, conditions=CONDITIONS):
    """Before any model call: every message fits, and every open branch is the archived Llama call.

    The second check renders each open message as the model will receive it and compares the
    hash of its text and of its input tokens with the archived call. A different chat template,
    date string or tokenizer shows here, before a single probability is computed.
    """
    out = length_preflight(plan, inputs, render, context_window, conditions)
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    checked = 0
    for inp in inputs:
        snapshot = rebuild_snapshot(plan, by_id[inp["episode_id"]], inp)
        for name in conditions:
            messages = _messages(snapshot, branch_text(plan["prompts"], f"open|{name}", inp["a0"], inp["b"],
                                                       inp["chance"], conditions))
            archived = inp["open_archived"][name]
            if messages_hash(messages) != archived["messages_sha256"]:
                raise ValueError(f"{inp['episode_id']} open|{name}: the message is not the archived one")
            if digest(render(messages)) != archived["input_ids_sha256"]:
                raise ValueError(f"{inp['episode_id']} open|{name}: the input tokens are not the archived ones")
            checked += 1
    return {**out, "open_calls_equal_to_archive": checked}


# ---- Run ------------------------------------------------------------------------------------------------------

def run_episode(plan, episode, inp, render, generate, context_window, conditions=CONDITIONS):
    """The forty branches of one archived Llama episode, built exactly as in the Qwen confirmation run."""
    record = confirm_episode(plan, episode, inp, render, generate, context_window, conditions)
    record["version"] = VERSION
    return record


def run(out, plan, inputs, environment, code_hashes, render, generate, context_window, progress=None,
        conditions=CONDITIONS):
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
            "version": VERSION, "conditions": {name: list(source) for name, source in conditions.items()},
            "variants": list(VARIANTS), "keep_lines": KEEP_LINES, "branches": branch_ids(conditions),
            "plan_sha256": digest(plan), "inputs_sha256": digest(inputs), "settings": plan["settings"],
            "prompts_sha256": plan["prompts"]["sha256"], "template_sha256": plan["template_sha256"],
            "date_string": plan.get("date_string"), "environment": environment, "code_sha256": code_hashes})
        for done, inp in enumerate(inputs, 1):
            path = out / "episodes" / f"{inp['episode_id']}.json"
            if not path.exists():
                commit_record(path, run_episode(plan, by_id[inp["episode_id"]], inp, render, generate,
                                                context_window, conditions))
            if progress:
                progress(done, len(inputs), inp["episode_id"])
    return [read_record(out / "episodes" / f"{inp['episode_id']}.json") for inp in inputs]


# ---- Checks after calls -------------------------------------------------------------------------------------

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


def archive_difference(inputs, records, conditions=CONDITIONS):
    """How far each re-run open call is from the archived Llama call with the same message.

    Per condition: the largest and the mean |p(b) new - p(b) archived|, and how many calls had
    other input tokens than the archived call (this must be zero). Both runs are on an L4, so the
    differences are expected to be zero; if they are not, the analysis still uses this run only.
    """
    by_id = {r["episode_id"]: r for r in records}
    used = [inp for inp in inputs if inp["episode_id"] in by_id]
    out = {}
    for name in conditions:
        diffs, other_input = [], 0
        for inp in used:
            call = by_id[inp["episode_id"]]["calls"][f"open|{name}"]
            archived = inp["open_archived"][name]
            diffs.append(abs(call["result"]["raw"]["raw"][inp["b"]] - archived["p_b"]))
            other_input += call["input_ids_sha256"] != archived["input_ids_sha256"]
        out[name] = {"episodes": len(diffs), "max_abs": max(diffs, default=0.0),
                     "mean_abs": sum(diffs) / len(diffs) if diffs else 0.0, "other_input_tokens": other_input}
    return out
