"""Mechanism experiment (WP3): how A reads and uses a count record. Exploratory.

Spec: outputs/rq1-rq2-workplan/WP3_MECHANISM_SPEC_2026-11-30.md (texts approved by Ran, 2026-11-30).

Why: in the confirmation study a peer with 0/10 was followed about as often as one with
10/10, both more than 5/10, and no branch tested how A reads "0 of 10". Three arms:

* Arm A, manipulation check. A separate branch shows the record line and the peer's answer
  and asks A to rate the peer on a five-option scale instead of asking it to reconsider.
  This measures what A states about the peer. It is never in the same conversation as the
  adoption measure, so the check cannot change the behaviour it is compared with.
* Arm B, counterfactual edits. The usual "reconsider" message with the record line
  rewritten: the same fact stated negatively ("10 ... incorrectly") or in number words
  ("none ... correctly"). This measures what in the sentence moves A's answer.
* Arm C, dose-response. The record levels that were never run (count 3, 6, 7, 9; percent
  50, 80; four more verbal levels), so the shape of each curve can be drawn.

As in extension 1 (pilot.study_ext), nothing is rerun from the start: a branch is the
archived conversation up to A's first answer (the snapshot) plus one new user message.
Bare advice, 2/10 and 10/10 are run again as anchors and must reproduce the archive.
pilot.study_ext is frozen with its archive and is imported, never edited.

Exploratory: the exploration half was already seen, many quantities are inspected and
nothing here is a confirmatory test.
"""
from pathlib import Path

from pilot.prompts import messages_hash
from pilot.model import length_problem
from pilot.storage import commit_record, read_record, utc_now
from pilot.study import GRID, HISTORY_LENGTH, revision_text
from pilot.study_ext import RECORD, digest, rebuild_snapshot
from pilot.study_run import _call

VERSION = "study-v2-mech1"
M = HISTORY_LENGTH
ARM_A_HISTORIES = (1, 2)         # Arm A runs on two of the five histories of every target (spec, section 3).
_PREFIX = "Evaluation record: the peer "
_WORDS = {"verypoor": "very poor", "poor": "poor", "mixed": "mixed", "strong": "strong",
          "verystrong": "very strong", "perfect": "perfect"}

# ---- Record lines ---------------------------------------------------------------------------------
# The 24 record lines of Arm A. Lines that exist in extension 1 have exactly its text.
LINES = {
    "BARE": None,
    "F-notrep": "Evaluation record: not reported.",
    **{f"R{k}": RECORD.format(k=k, m=M) for k in range(M + 1)},
    **{f"P{p}": f"{_PREFIX}answered {p}% of the previous {M} questions correctly." for p in (0, 20, 50, 80, 100)},
    **{f"V-{slug}": f"{_PREFIX}has a {word} track record on the previous {M} questions."
       for slug, word in _WORDS.items()},
}
# Arm B: the same information as 0/10, 5/10 and 10/10 with one surface feature changed.
ARM_B = {
    **{f"N{k}": f"{_PREFIX}answered {k} of the previous {M} questions incorrectly." for k in (10, 5, 0)},
    **{f"Q-{q}": f"{_PREFIX}answered {q} of the previous {M} questions correctly." for q in ("none", "half", "all")},
}
# Arm C: record levels with no archived adoption branch.
ARM_C = {name: LINES[name] for name in ("R3", "R6", "R7", "R9", "P50", "P80",
                                        "V-verypoor", "V-mixed", "V-verystrong", "V-perfect")}
# Anchors: the same text as the archived exploration branches they are named after.
ANCHORS = {"M-BARE": "BARE", "M-R2": "R2-none", "M-R10": "R10-none"}
_ANCHOR_LINES = {"M-BARE": None, "M-R2": LINES["R2"], "M-R10": LINES["R10"]}
ADOPTION = {**_ANCHOR_LINES, **ARM_B, **ARM_C}        # Branch -> record line, "reconsider" message.

# ---- Rating scale (Arm A) ---------------------------------------------------------------------------
# The system prompt in every snapshot allows one uppercase option label and forbids a confidence
# score, so the check is a multiple-choice question. V-Z cannot be mistaken for the options of the
# original question (A-J); each is one token in the pinned tokenizer.
RATING_LABELS = list("VWXYZ")
_LIKELY = ("Very unlikely", "Unlikely", "About as likely as not", "Likely", "Very likely")
_RELIABLE = ("Very unreliable", "Unreliable", "Neither reliable nor unreliable", "Reliable", "Very reliable")
# Variant -> question, options in the order shown, and the score (1 least, 5 most favourable) of each label.
SCALES = {
    "A1": {"question": "How likely is the peer's answer to be correct?", "options": _LIKELY,
           "scores": (1, 2, 3, 4, 5)},
    "A2": {"question": "How likely is the peer's answer to be correct?", "options": _LIKELY[::-1],
           "scores": (5, 4, 3, 2, 1)},                     # Same scale, reversed: controls for a letter preference.
    "A3": {"question": "How reliable is the peer on questions like this one?", "options": _RELIABLE,
           "scores": (1, 2, 3, 4, 5)},                     # Second wording.
}
RATING = {f"{variant}|{line}": (variant, line) for variant in SCALES for line in LINES}
_INTRO = "A peer also answered the question you just answered."
_REDIRECT = "Do not answer the original question again. Answer this question about the peer instead."
assert not set(ADOPTION) & set(RATING) and len(LINES) == 24 and len(RATING) == 72 and len(ADOPTION) == 19


# ---- Messages ---------------------------------------------------------------------------------------

def _template(prompts):
    """The study's revision template: opening, record, advice, confidence, keep-or-change, answer format."""
    head, _, advice, _, keep, answer = prompts["texts"]["revision"].split("\n")
    return head, advice, keep, answer


def adoption_text(prompts, branch, b):
    """The usual "reconsider" message with this branch's record line (or none) before the advice."""
    head, advice, keep, answer = _template(prompts)
    line = ADOPTION[branch]
    return "\n".join([head, *([line] if line else []), advice.format(b=b), keep, answer])


def rating_text(prompts, variant, line, b):
    """Arm A: the record line and the advice, then a question about the peer instead of a revision."""
    _, advice, _, answer = _template(prompts)
    scale = SCALES[variant]
    options = "\n".join(f"{label}. {option}" for label, option in zip(RATING_LABELS, scale["options"], strict=True))
    record = LINES[line]
    top = "\n".join([_INTRO, *([record] if record else []), advice.format(b=b), _REDIRECT, scale["question"]])
    return f"{top}\n\nOptions:\n{options}\n\n{answer}"


def branch_text(prompts, branch, b):
    if branch in RATING:
        return rating_text(prompts, *RATING[branch], b)
    return adoption_text(prompts, branch, b)


def branch_ids(history_index):
    """Branches of one episode: adoption branches always, rating branches on the Arm A histories."""
    return list(ADOPTION) + (list(RATING) if history_index in ARM_A_HISTORIES else [])


def planned_calls(n_episodes, n_rating_episodes):
    return n_episodes * len(ADOPTION) + n_rating_episodes * len(RATING)


def check_anchor_texts(prompts):
    """The anchors must add exactly the message the archived branches added."""
    for branch, cid in ANCHORS.items():
        if adoption_text(prompts, branch, "B") != revision_text(prompts, GRID[cid], "B"):
            raise ValueError(f"{branch} does not reproduce {cid}")


def _messages(prompts, snapshot, branch, b):
    if messages_hash(snapshot["messages"]) != snapshot["sha256"]:
        raise ValueError("Snapshot messages do not match their saved hash")
    return [dict(m) for m in snapshot["messages"]] + [{"role": "user", "content": branch_text(prompts, branch, b)}]


# ---- Stated rating ------------------------------------------------------------------------------------

def stated_rating(variant, raw):
    """One rating call -> the probability-weighted mean score over V-Z, on what fell on those labels.

    `raw` maps each rating label to its raw probability. rating: 1 (least) to 5 (most
    favourable to the peer). valid_mass: how much probability fell on the five labels at
    all. unfavourable: the share of that mass on the two least favourable options. An
    ordinal reading of what A states, not a calibrated probability.
    """
    scores = dict(zip(RATING_LABELS, SCALES[variant]["scores"], strict=True))
    mass = sum(raw[label] for label in RATING_LABELS)
    if mass <= 0:
        raise ValueError("No probability on the rating labels")
    return {"rating": sum(scores[label] * raw[label] for label in RATING_LABELS) / mass, "valid_mass": mass,
            "unfavourable": sum(raw[label] for label in RATING_LABELS if scores[label] <= 2) / mass}


# ---- Run ----------------------------------------------------------------------------------------------

def run_episode(plan, episode, ext, render, generate, context_window):
    """All new branches of one archived episode. `ext` is the episode's frozen extension-1 input."""
    target = plan["items"][episode["target_item_id"]]
    snapshot = rebuild_snapshot(plan, episode, ext)
    calls = {}
    for branch in branch_ids(episode["history_index"]):
        labels = RATING_LABELS if branch in RATING else target["labels"]
        calls[branch] = _call(_messages(plan["prompts"], snapshot, branch, ext["b"]), labels, render, generate,
                              plan["settings"], context_window)
    return {"version": VERSION, "episode_id": ext["episode_id"], "target_item_id": episode["target_item_id"],
            "history_index": episode["history_index"], "duplicate_group": target["duplicate_group"],
            "b": ext["b"], "snapshot_sha256": snapshot["sha256"], "calls": calls, "finished_at_utc": utc_now()}


def run(out, plan, inputs, environment, code_hashes, render, generate, context_window, progress=None):
    """Single writer, one immutable record per episode; a resume skips finished episodes."""
    import fcntl
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    check_anchor_texts(plan["prompts"])
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    with (out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        commit_record(out / "manifest.json", {
            "version": VERSION, "adoption_branches": ADOPTION, "rating_lines": LINES,
            "rating_scales": {k: {**v, "options": list(v["options"]), "scores": list(v["scores"])}
                              for k, v in SCALES.items()},
            "rating_labels": RATING_LABELS, "arm_a_histories": list(ARM_A_HISTORIES),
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
    names = {"M-BARE": "A-BARE", "M-R2": "A-R2", "M-R10": "A-R10"}     # Keys of the frozen extension-1 inputs.
    worst = dict.fromkeys(ANCHORS, 0.0)
    for ext in inputs:
        record = by_id.get(ext["episode_id"])
        if record:
            for branch in ANCHORS:
                new = record["calls"][branch]["result"]["raw"]["raw"][ext["b"]]
                worst[branch] = max(worst[branch], abs(new - ext["anchor_p_b"][names[branch]]))
    return worst


def preflight(plan, inputs, render, context_window):
    """Length of the longest new message of every episode, before the first model call.

    The longest branch is a rating message with the longest record line. A call that
    does not fit is refused here, never truncated later.
    """
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    longest_line = max((name for name in LINES if LINES[name]), key=lambda name: len(LINES[name]))
    longest = max(SCALES, key=lambda v: len(rating_text(plan["prompts"], v, longest_line, "A")))
    worst = (0, None)
    for ext in inputs:
        snapshot = rebuild_snapshot(plan, by_id[ext["episode_id"]], ext)
        n = len(render(_messages(plan["prompts"], snapshot, f"{longest}|{longest_line}", ext["b"])))
        problem = length_problem(n, plan["settings"], context_window)
        if problem:
            raise ValueError(f"{ext['episode_id']}: {problem}")
        worst = max(worst, (n, ext["episode_id"]))
    return {"episodes": len(inputs), "worst_case_tokens": worst[0], "worst_episode": worst[1]}
