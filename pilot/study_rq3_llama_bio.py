"""RQ3 replication on Llama-3.1-8B, biology: the Llama CS replication changed only in the questions.

Design note: outputs/rq3-planning/RQ3_LLAMA_BIO_REPLICATION_2026-12-04.md.
Run it copies: pilot.study_rq3_llama (rq3-repl-v1-llama-cs), whose functions are imported, never edited.

The biology cell of the RQ1/RQ2 replication (archive/study/study-repl-v1-llama-bio) saved each Llama
conversation up to its first answer a0, with the peer's answer b chosen by the study's rule. This run
continues those conversations for a fixed random half of the biology duplicate groups (GROUPS groups,
drawn with SEED by pilot.study_repl.draw_pilot_groups before any call). Every branch text is the
Qwen/Llama CS text; the open branch is run again, so every compared probability comes from this run.
"""
from pathlib import Path

from pilot.storage import commit_record, read_record
from pilot.study_ext import digest
from pilot.study_rq3_confirm import CONDITIONS, KEEP_LINES, VARIANTS, branch_ids, branch_text, planned_calls  # noqa: F401
from pilot.study_rq3_confirm import run_episode as confirm_episode
from pilot.study_rq3_llama import (PART_SIZE, archive_difference, llama_input, parts, preflight,  # noqa: F401
                                   probability_digest, technical)

VERSION = "rq3-repl-v1-llama-bio"
GROUPS = 242               # Half of the 484 biology duplicate groups (Ran, 2026-12-04).
SEED = 20261204            # Written in the design note before any call.


def draw_groups(groups):
    """The drawn duplicate groups. `groups` maps an episode or question id to its duplicate group.

    Imported here, not at the top: the draw is made by the builder on the local machine only, and the notebook
    payload does not carry pilot.study_repl (found by the pre-freeze review, 2026-12-04).
    """
    from pilot.study_repl import draw_pilot_groups
    return draw_pilot_groups(groups, GROUPS, SEED)


def run_episode(plan, episode, inp, render, generate, context_window, conditions=CONDITIONS):
    """The forty branches of one archived Llama biology episode, built exactly as in the CS run."""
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
