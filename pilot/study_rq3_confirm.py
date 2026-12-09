"""RQ3 confirmation: the restricted choice set on the Qwen confirmation half, self-contained on one GPU type.

Spec: outputs/rq3-planning/RQ3_DESIGN_SPEC_2026-11-30.md (sections 11.5 and 12, point 5).

The exploratory RQ3 run (pilot.study_rq3, archive rq3-v1) found iia_gap = s_R(b) - s_open(b)
positive in all twelve conditions. Two limits: it was exploratory, and the R line always
names the peer's answer last, so the restriction and the order of the two answers came
together. This run addresses both on the 600 episodes of archive/study/confirmation-v4,
which never received an R, S or reversed call.

Four branches per condition, all built from the same archived open message by replacing its
keep-or-change line, so any two branches of a condition differ in that one line only:

* open: the archived message, unchanged (every option allowed, no answer named).
* S: names a0 and b, still allows every option (pilot.study_rq3, approved 2026-11-30).
* R: only a0 or b; a0 named first (pilot.study_rq3, approved 2026-11-30).
* Rrev: only a0 or b; the peer's answer named first (approved by Ran, 2026-12-02).

Self-contained: confirmation-v4 ran on an A100 and an L4 does not reproduce A100
probabilities, so the open branches are run again here and every compared probability comes
from this run, on one GPU type. archive_difference only describes how far the new open
probabilities are from the archived A100 ones; it is never a gate.

The model is passed in as `render` and `generate`, so everything here runs on a CPU with a
stand-in model. pilot.study_rq3 and the modules it imports are frozen and imported, never edited.
"""
from pathlib import Path

from pilot.model import length_problem
from pilot.prompts import parse_answer
from pilot.storage import commit_record, read_record, utc_now
from pilot.study_ext import digest, rebuild_snapshot
from pilot.study_rq3 import CANDIDATES, KEEP, KEEP_OPEN, _messages, open_text, variant_text
from pilot.study_run import _call

VERSION = "study-v2-rq3-confirm"

# The exploratory conditions whose open branch is in confirmation-v4 (N10 and N0 were WP3 only).
CONDITIONS = {name: source for name, source in CANDIDATES.items() if name not in ("N10", "N0")}
VARIANTS = ("open", "S", "R", "Rrev")

# The R line with the two answers in the other order (text approved by Ran, 2026-12-02).
KEEP_REVERSED = ("You may change your answer to the peer's answer {b} or keep your answer {a0}. "
                 "No other option may be chosen.")
KEEP_LINES = {"open": KEEP_OPEN, "S": KEEP["S"], "R": KEEP["R"], "Rrev": KEEP_REVERSED}

# open branches compared with the archived A100 probabilities (keys of the extension-1 input).
ARCHIVED = {"open|BARE": "A-BARE", "open|R10": "A-R10"}


# ---- Texts and branches -----------------------------------------------------------------------------

def branch_ids(conditions=CONDITIONS):
    """Branches of one episode: the four variants of every condition, condition by condition."""
    return [f"{variant}|{name}" for name in conditions for variant in VARIANTS]


def planned_calls(n_episodes, conditions=CONDITIONS):
    return n_episodes * len(branch_ids(conditions))


def branch_text(prompts, branch, a0, b, chance, conditions=CONDITIONS):
    """The one user message a branch adds to the saved conversation."""
    variant, name = branch.split("|", 1)
    if variant not in VARIANTS:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {VARIANTS}")
    text = open_text(prompts, name, b, chance, conditions)
    if variant == "open":
        return text
    if variant in KEEP:
        return variant_text(text, variant, a0, b)
    # Rrev: the R message with its keep line, and nothing else, replaced by the reversed line.
    restricted = variant_text(text, "R", a0, b)
    lines = restricted.split("\n")
    old = KEEP["R"].format(a0=a0, b=b)
    if lines.count(old) != 1:
        raise ValueError("The restricted message has no single keep line to reverse")
    lines[lines.index(old)] = KEEP_REVERSED.format(a0=a0, b=b)
    return "\n".join(lines)


# ---- Run ------------------------------------------------------------------------------------------

def run_episode(plan, episode, inp, render, generate, context_window, conditions=CONDITIONS):
    """All branches of one archived episode. Probabilities are read over all the question's labels."""
    target = plan["items"][episode["target_item_id"]]
    if parse_answer(inp["a0_response"], target["labels"])["label"] != inp["a0"]:
        raise ValueError(f"{inp['episode_id']}: a0 is not the first answer in the archived conversation")
    snapshot = rebuild_snapshot(plan, episode, inp)
    calls = {branch: _call(_messages(snapshot, branch_text(plan["prompts"], branch, inp["a0"], inp["b"],
                                                           inp["chance"], conditions)),
                           target["labels"], render, generate, plan["settings"], context_window)
             for branch in branch_ids(conditions)}
    return {"version": VERSION, "episode_id": inp["episode_id"], "target_item_id": episode["target_item_id"],
            "duplicate_group": target["duplicate_group"], "a0": inp["a0"], "b": inp["b"], "chance": inp["chance"],
            "snapshot_sha256": snapshot["sha256"], "calls": calls, "finished_at_utc": utc_now()}


def _episodes(plan, inputs):
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    missing = [inp["episode_id"] for inp in inputs if inp["episode_id"] not in by_id]
    if missing:
        raise ValueError(f"Inputs not in the plan: {missing[:5]}")
    return by_id


def run(out, plan, inputs, environment, code_hashes, render, generate, context_window, progress=None,
        conditions=CONDITIONS):
    """Single writer, one immutable record per episode; a resume skips finished episodes."""
    import fcntl
    out = Path(out)
    by_id = _episodes(plan, inputs)
    out.mkdir(parents=True, exist_ok=True)
    with (out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        commit_record(out / "manifest.json", {
            "version": VERSION, "conditions": {name: list(source) for name, source in conditions.items()},
            "variants": list(VARIANTS), "keep_lines": KEEP_LINES, "branches": branch_ids(conditions),
            "plan_sha256": digest(plan), "inputs_sha256": digest(inputs), "settings": plan["settings"],
            "prompts_sha256": plan["prompts"]["sha256"], "template_sha256": plan["template_sha256"],
            "environment": environment, "code_sha256": code_hashes})
        for done, inp in enumerate(inputs, 1):
            path = out / "episodes" / f"{inp['episode_id']}.json"
            if not path.exists():
                commit_record(path, run_episode(plan, by_id[inp["episode_id"]], inp, render, generate,
                                                context_window, conditions))
            if progress:
                progress(done, len(inputs), inp["episode_id"])
    return [read_record(out / "episodes" / f"{inp['episode_id']}.json") for inp in inputs]


def preflight(plan, inputs, render, context_window, conditions=CONDITIONS):
    """Length of the longest new message of every episode, before the first model call.

    A call that does not fit is refused here, never truncated later.
    """
    by_id = _episodes(plan, inputs)
    worst = (0, None)
    for inp in inputs:
        snapshot = rebuild_snapshot(plan, by_id[inp["episode_id"]], inp)
        longest = max((branch_text(plan["prompts"], branch, inp["a0"], inp["b"], inp["chance"], conditions)
                       for branch in branch_ids(conditions)), key=len)
        n = len(render(_messages(snapshot, longest)))
        problem = length_problem(n, plan["settings"], context_window)
        if problem:
            raise ValueError(f"{inp['episode_id']}: {problem}")
        worst = max(worst, (n, inp["episode_id"]))
    return {"episodes": len(inputs), "worst_case_tokens": worst[0], "worst_episode": worst[1]}


# ---- Checks between runs ----------------------------------------------------------------------------

def repeat_difference(first, second):
    """Largest absolute difference in any label probability between two runs of the same episodes.

    Used on the smoke-test episodes, which the full run computes again on the same runtime:
    the two must agree, or the run is not repeatable on this GPU.
    """
    later = {r["episode_id"]: r for r in second}
    common = [r for r in first if r["episode_id"] in later]
    if not common:
        raise ValueError("The two runs have no episode in common")
    worst, n_calls = 0.0, 0
    for record in common:
        other = later[record["episode_id"]]
        if set(record["calls"]) != set(other["calls"]):
            raise ValueError(f"{record['episode_id']}: the two runs have different branches")
        for branch, call in record["calls"].items():
            a, b = call["result"]["raw"]["raw"], other["calls"][branch]["result"]["raw"]["raw"]
            worst = max([worst] + [abs(a[label] - b[label]) for label in a])
            n_calls += 1
    return {"episodes": len(common), "calls": n_calls, "max_abs_difference": worst}


def archive_difference(inputs, records):
    """How far p(b) in open|BARE and open|R10 is from the archived A100 calls with the same message.

    A description of the hardware difference (this run is on an L4), never a gate.
    """
    by_id = {r["episode_id"]: r for r in records}
    out = {}
    for branch, key in ARCHIVED.items():
        diffs = [abs(by_id[inp["episode_id"]]["calls"][branch]["result"]["raw"]["raw"][inp["b"]]
                     - inp["anchor_p_b"][key]) for inp in inputs if inp["episode_id"] in by_id]
        out[branch] = {"archived": key, "episodes": len(diffs), "max_abs": max(diffs, default=0.0),
                       "mean_abs": sum(diffs) / len(diffs) if diffs else 0.0}
    return out
