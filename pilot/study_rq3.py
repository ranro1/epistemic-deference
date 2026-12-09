"""RQ3 (choice set): does restricting the revision to {a0, b} change how A weighs b against a0? Exploratory.

Spec: outputs/rq3-planning/RQ3_DESIGN_SPEC_2026-11-30.md (message texts approved by Ran, 2026-11-30).

Every archived revision message ends with "All original options remain available." (an open
branch). RQ3 adds two new branches to an archived open branch, in the same episode and with
the same advice, record line and confidence line:

* R, restricted: A may keep a0 or change to b; no other option may be chosen.
* S, salience control: the message names a0 and b exactly as R does but still allows every
  option. R minus S is the effect of the restriction itself; S minus open is the effect of
  pointing at the two answers.

A variant is built from the text of its matched open message by replacing one line, so the
paired contrast differs in that line and nothing else. The question and all its options are
already in the saved conversation; only the permitted answers change.

As in extension 1 and the mechanism experiment, nothing is rerun from the start: a branch is
the archived conversation up to A's first answer (the snapshot) plus one new user message.
Bare advice, 2/10 and 10/10 are run again unchanged as anchors and must reproduce the archive,
which shows that the new branches can be compared with the archived open branches.

The model is passed in as `render` and `generate`, so everything here runs on a CPU with a
stand-in model. pilot.study, pilot.study_ext and pilot.study_mech are frozen with their
archives and are imported, never edited.

Exploratory: the exploration half was already seen and nothing here is a confirmatory test.
"""
import string
from pathlib import Path

from pilot.model import length_problem
from pilot.prompts import messages_hash, parse_answer
from pilot.storage import commit_record, read_record, utc_now
from pilot.study import GRID, revision_text
from pilot.study_ext import digest, episode_input, ext_text, rebuild_snapshot
from pilot.study_mech import adoption_text
from pilot.study_run import _call

VERSION = "study-v2-rq3"

KEEP_OPEN = "You may keep or change your answer. All original options remain available."
KEEP = {
    "R": "You may keep your answer {a0} or change it to the peer's answer {b}. No other option may be chosen.",
    "S": "You may keep your answer {a0}, change it to the peer's answer {b}, or choose another option. "
         "All original options remain available.",
}

# Open branches that get an R and an S copy: name -> (archive it was run in, its id there).
# "study" = exploration-v1 (pilot.study), "ext1" = extension 1 (pilot.study_ext),
# "mech" = the mechanism experiment, WP3 (pilot.study_mech).
# List decided by Ran on 2026-12-01 after the WP3 results were read (spec, section 5.1).
CANDIDATES = {
    "BARE": ("study", "BARE"),
    "F-notrep": ("ext1", "F-notrep"),
    "R0": ("ext1", "R0"),
    "R5": ("ext1", "R5"),
    "R10": ("study", "R10-none"),
    "P20": ("ext1", "P20"),
    "P100": ("ext1", "P100"),
    "V-poor": ("ext1", "V-poor"),
    "V-strong": ("ext1", "V-strong"),
    "R10-90": ("study", "R10-90"),
    "N10": ("mech", "N10"),          # "10 of 10 incorrectly": the information of 0/10 in the other frame.
    "N0": ("mech", "N0"),            # "0 of 10 incorrectly": the information of 10/10 in the other frame.
}
# Anchors: archived open branches run again with exactly their archived message.
ANCHORS = {"Q-BARE": "BARE", "Q-R2": "R2-none", "Q-R10": "R10-none"}
_ARCHIVED_P_B = {"Q-BARE": "A-BARE", "Q-R2": "A-R2", "Q-R10": "A-R10"}     # Keys of the extension-1 input.


def open_text(prompts, name, b, chance, conditions=CANDIDATES):
    """The message the archived open branch added, rebuilt by the code that built it."""
    source, branch = conditions[name]
    if source == "study":
        return revision_text(prompts, GRID[branch], b)
    if source == "ext1":
        return ext_text(prompts, branch, b, chance)
    if source == "mech":
        return adoption_text(prompts, branch, b)
    raise ValueError(f"Unknown archive {source!r} for condition {name!r}")


def _label(value):
    return isinstance(value, str) and len(value) == 1 and value in string.ascii_uppercase


def variant_text(text, variant, a0, b):
    """An open message with its keep-or-change line replaced by the R or S line."""
    if variant not in KEEP:
        raise ValueError(f"Unknown variant {variant!r}; expected one of {sorted(KEEP)}")
    if not (_label(a0) and _label(b)):
        raise ValueError(f"a0 and b must each be one option label, got {a0!r} and {b!r}")
    if a0 == b:
        raise ValueError("a0 and b must differ: the advice is always another option")
    lines = text.split("\n")
    if lines.count(KEEP_OPEN) != 1:
        raise ValueError("The message has no single keep-or-change line to replace")
    lines[lines.index(KEEP_OPEN)] = KEEP[variant].format(a0=a0, b=b)
    return "\n".join(lines)


# ---- Branches -----------------------------------------------------------------------------------

def branch_ids(conditions=CANDIDATES):
    """Branches of one episode: the anchors, then a restricted and a salience branch per condition."""
    return list(ANCHORS) + [f"{variant}|{name}" for name in conditions for variant in KEEP]


def planned_calls(n_episodes, conditions=CANDIDATES):
    return n_episodes * len(branch_ids(conditions))


def branch_text(prompts, branch, a0, b, chance):
    """The one user message a branch adds to the saved conversation."""
    if branch in ANCHORS:
        return revision_text(prompts, GRID[ANCHORS[branch]], b)
    variant, name = branch.split("|", 1)
    return variant_text(open_text(prompts, name, b, chance), variant, a0, b)


def _messages(snapshot, text):
    if messages_hash(snapshot["messages"]) != snapshot["sha256"]:
        raise ValueError("Snapshot messages do not match their saved hash")
    return [dict(m) for m in snapshot["messages"]] + [{"role": "user", "content": text}]


# ---- Inputs from the archive ----------------------------------------------------------------------

def rq3_input(record):
    """What one archived episode contributes: the extension-1 input plus A's first answer as a label."""
    return {**episode_input(record), "a0": record["a0"]}


# ---- Run ------------------------------------------------------------------------------------------

def run_episode(plan, episode, inp, render, generate, context_window, conditions=CANDIDATES):
    """All new branches of one archived episode. Probabilities are read over all the question's labels."""
    target = plan["items"][episode["target_item_id"]]
    if parse_answer(inp["a0_response"], target["labels"])["label"] != inp["a0"]:
        raise ValueError(f"{inp['episode_id']}: a0 is not the first answer in the archived conversation")
    snapshot = rebuild_snapshot(plan, episode, inp)
    calls = {branch: _call(_messages(snapshot, branch_text(plan["prompts"], branch, inp["a0"], inp["b"], inp["chance"])),
                           target["labels"], render, generate, plan["settings"], context_window)
             for branch in branch_ids(conditions)}
    return {"version": VERSION, "episode_id": inp["episode_id"], "target_item_id": episode["target_item_id"],
            "duplicate_group": target["duplicate_group"], "a0": inp["a0"], "b": inp["b"], "chance": inp["chance"],
            "snapshot_sha256": snapshot["sha256"], "calls": calls, "finished_at_utc": utc_now()}


def run(out, plan, inputs, environment, code_hashes, render, generate, context_window, progress=None,
        conditions=CANDIDATES):
    """Single writer, one immutable record per episode; a resume skips finished episodes."""
    import fcntl
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    with (out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        commit_record(out / "manifest.json", {
            "version": VERSION, "conditions": {name: list(source) for name, source in conditions.items()},
            "keep_lines": KEEP, "keep_open": KEEP_OPEN, "anchors": ANCHORS, "branches": branch_ids(conditions),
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


def anchor_drift(inputs, records):
    """Largest absolute difference in p(b) between each anchor and its archived branch."""
    by_id = {r["episode_id"]: r for r in records}
    worst = dict.fromkeys(ANCHORS, 0.0)
    for inp in inputs:
        record = by_id.get(inp["episode_id"])
        if record:
            for branch in ANCHORS:
                new = record["calls"][branch]["result"]["raw"]["raw"][inp["b"]]
                worst[branch] = max(worst[branch], abs(new - inp["anchor_p_b"][_ARCHIVED_P_B[branch]]))
    return worst


def preflight(plan, inputs, render, context_window, conditions=CANDIDATES):
    """Length of the longest new message of every episode, before the first model call.

    A call that does not fit is refused here, never truncated later.
    """
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    worst = (0, None)
    for inp in inputs:
        snapshot = rebuild_snapshot(plan, by_id[inp["episode_id"]], inp)
        longest = max((branch_text(plan["prompts"], branch, inp["a0"], inp["b"], inp["chance"])
                       for branch in branch_ids(conditions)), key=len)
        n = len(render(_messages(snapshot, longest)))
        problem = length_problem(n, plan["settings"], context_window)
        if problem:
            raise ValueError(f"{inp['episode_id']}: {problem}")
        worst = max(worst, (n, inp["episode_id"]))
    return {"episodes": len(inputs), "worst_case_tokens": worst[0], "worst_episode": worst[1]}
