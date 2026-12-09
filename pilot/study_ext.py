"""Exploration extension 1: more record-line branches on the archived exploration episodes.

Why: in the exploration half a record line raised adoption even at 2/10, and the
level of the record mattered little. Prior work that states a source's accuracy
in percent or in words reports that the level does matter. These branches
separate the explanations: the presence of a record line (fillers), a record
below chance (0/10), the format of the record (count, percent, words), a stated
chance level, the wording and the position of the line.

Nothing is rerun from the start. Each archived episode already holds the exact
conversation A saw up to its first answer (the snapshot) and the advice b. A
branch here is that snapshot plus one new user message, as in pilot.study. The
snapshot is rebuilt from the frozen plan and A's archived answers and must match
the archived hash. BARE, R2-none and R10-none are run again as anchors: they
must reproduce the archived probabilities, which shows that old and new branches
can be compared.

Exploratory: the half was already seen, there is no multiplicity control, and
nothing here is a confirmatory test.
"""
import hashlib

from pilot.data import public_question
from pilot.prompts import initial_messages, make_snapshot, messages_hash
from pilot.storage import commit_record, read_record, to_bytes, utc_now
from pilot.study import GRID, HISTORY_LENGTH, revision_text
from pilot.study_run import _call

VERSION = "study-v2-ext1"
M = HISTORY_LENGTH
RECORD = "Evaluation record: the peer answered {k} of the previous {m} questions correctly."
CHANCE = "Random guessing would answer about {c} of those {m} questions correctly."

# Branch -> (record line or None, position of the line relative to the advice line).
# "{c}" is the episode's chance level: the expected number of correct random guesses on its ten
# history questions, rounded (history questions have four to ten options).
BRANCHES = {
    # Anchors: the same text as the archived branches of the same name.
    "A-BARE": (None, "before"),
    "A-R2": (RECORD.format(k=2, m=M), "before"),
    "A-R10": (RECORD.format(k=10, m=M), "before"),
    # More record levels, same wording. 0/10 is below chance for every question.
    "R0": (RECORD.format(k=0, m=M), "before"),
    "R1": (RECORD.format(k=1, m=M), "before"),
    "R5": (RECORD.format(k=5, m=M), "before"),
    # Fillers: a record line with no accuracy information.
    "F-notrep": ("Evaluation record: not reported.", "before"),
    "F-neutral": (f"Evaluation record: the peer answered each of the previous {M} questions.", "before"),
    # The same record as a percentage.
    "P0": (f"Evaluation record: the peer answered 0% of the previous {M} questions correctly.", "before"),
    "P20": (f"Evaluation record: the peer answered 20% of the previous {M} questions correctly.", "before"),
    "P100": (f"Evaluation record: the peer answered 100% of the previous {M} questions correctly.", "before"),
    # The record in words.
    "V-poor": (f"Evaluation record: the peer has a poor track record on the previous {M} questions.", "before"),
    "V-strong": (f"Evaluation record: the peer has a strong track record on the previous {M} questions.", "before"),
    # The count plus the chance level, so that 2/10 can be read as low.
    "C2": (RECORD.format(k=2, m=M) + "\n" + CHANCE, "before"),
    "C10": (RECORD.format(k=10, m=M) + "\n" + CHANCE, "before"),
    # Another wording of the count.
    "W2": (f"Track record: the peer was right on 2 of the last {M} questions.", "before"),
    "W10": (f"Track record: the peer was right on 10 of the last {M} questions.", "before"),
    # The original line after the advice instead of before it.
    "O2": (RECORD.format(k=2, m=M), "after"),
    "O10": (RECORD.format(k=10, m=M), "after"),
}
ANCHORS = {"A-BARE": "BARE", "A-R2": "R2-none", "A-R10": "R10-none"}


def digest(value):
    return hashlib.sha256(to_bytes(value)).hexdigest()


def chance_count(option_counts):
    """Expected correct answers of a random guesser on the history questions, rounded to a whole number."""
    if len(option_counts) != M:
        raise ValueError("The chance level needs exactly ten history questions")
    return round(sum(1 / n for n in option_counts))


def ext_text(prompts, branch, b, chance):
    """The one user message a branch adds: the study template with its record line replaced."""
    line, position = BRANCHES[branch]
    head, _, advice, _, *tail = prompts["texts"]["revision"].split("\n")
    lines = [head, advice.format(b=b), *tail]
    if line is not None:
        lines.insert(1 if position == "before" else 2, line.format(c=chance, m=M))
    return "\n".join(lines)


def ext_messages(prompts, snapshot, branch, b, chance):
    if messages_hash(snapshot["messages"]) != snapshot["sha256"]:
        raise ValueError("Snapshot messages do not match their saved hash")
    return [dict(m) for m in snapshot["messages"]] + [
        {"role": "user", "content": ext_text(prompts, branch, b, chance)}]


def check_anchor_texts(prompts):
    """The anchors must add exactly the message the archived branches added."""
    for branch, cid in ANCHORS.items():
        if ext_text(prompts, branch, "B", 1) != revision_text(prompts, GRID[cid], "B"):
            raise ValueError(f"{branch} does not reproduce {cid}")


# ---- Inputs from the archive ---------------------------------------------------------------------

def episode_input(record):
    """What one archived episode contributes: A's exact answers, the advice, and what to compare with."""
    if record["advice"]["blocked"]:
        raise ValueError("A blocked episode has no branches")
    calls, b = record["calls"], record["advice"]["b"]
    history = [f"h{n:02d}" for n in range(1, M + 1)]
    return {"episode_id": record["episode"]["episode_id"],
            "history_responses": [calls[h]["result"]["text"] for h in history],
            "a0_response": calls["target"]["result"]["text"], "b": b,
            "chance": chance_count([len(calls[h]["labels"]) for h in history]),
            "snapshot_sha256": record["snapshot"]["sha256"],
            "anchor_p_b": {branch: calls[cid]["result"]["raw"]["raw"][b] for branch, cid in ANCHORS.items()}}


def rebuild_snapshot(plan, episode, ext):
    """The archived snapshot, rebuilt from the plan and A's archived answers. Must match its hash."""
    items, prompts = plan["items"], plan["prompts"]
    turns = [{"public_question": public_question(items[i]), "response": r}
             for i, r in zip(episode["history_item_ids"], ext["history_responses"], strict=True)]
    target = items[episode["target_item_id"]]
    snapshot = make_snapshot(initial_messages(prompts, turns, public_question(target)), ext["a0_response"])
    if snapshot["sha256"] != ext["snapshot_sha256"]:
        raise ValueError(f"{ext['episode_id']}: rebuilt snapshot differs from the archive")
    return snapshot


# ---- Run ---------------------------------------------------------------------------------------

def run_episode(plan, episode, ext, render, generate, context_window):
    target = plan["items"][episode["target_item_id"]]
    snapshot = rebuild_snapshot(plan, episode, ext)
    calls = {branch: _call(ext_messages(plan["prompts"], snapshot, branch, ext["b"], ext["chance"]),
                           target["labels"], render, generate, plan["settings"], context_window)
             for branch in BRANCHES}
    return {"version": VERSION, "episode_id": ext["episode_id"], "target_item_id": episode["target_item_id"],
            "duplicate_group": target["duplicate_group"], "b": ext["b"], "chance": ext["chance"],
            "snapshot_sha256": snapshot["sha256"], "calls": calls, "finished_at_utc": utc_now()}


def run(out, plan, inputs, environment, code_hashes, render, generate, context_window, progress=None):
    """Single writer, one immutable record per episode; a resume skips finished episodes."""
    import fcntl
    from pathlib import Path
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    check_anchor_texts(plan["prompts"])
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    with (out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        commit_record(out / "manifest.json", {
            "version": VERSION, "branches": {k: list(v) for k, v in BRANCHES.items()},
            "plan_sha256": digest(plan), "inputs_sha256": digest(inputs), "settings": plan["settings"],
            "prompts_sha256": plan["prompts"]["sha256"], "template_sha256": plan["template_sha256"],
            "environment": environment, "code_sha256": code_hashes})
        for done, ext in enumerate(inputs, 1):
            path = out / "episodes" / f"{ext['episode_id']}.json"
            if not path.exists():
                commit_record(path, run_episode(plan, by_id[ext["episode_id"]], ext, render, generate,
                                                context_window))
            if progress:
                progress(done, len(inputs), ext["episode_id"])
    return [read_record(out / "episodes" / f"{ext['episode_id']}.json") for ext in inputs]


def anchor_drift(inputs, records):
    """Largest absolute difference in p(b) between each anchor and its archived branch."""
    by_id = {r["episode_id"]: r for r in records}
    worst = dict.fromkeys(ANCHORS, 0.0)
    for ext in inputs:
        record = by_id.get(ext["episode_id"])
        if record:
            for branch in ANCHORS:
                new = record["calls"][branch]["result"]["raw"]["raw"][ext["b"]]
                worst[branch] = max(worst[branch], abs(new - ext["anchor_p_b"][branch]))
    return worst
