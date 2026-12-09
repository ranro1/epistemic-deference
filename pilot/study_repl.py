"""Replication of RQ1 and RQ2 (WP1): the episode, its tested family, and the feasibility check of its pilot.

Workplan: outputs/rq1-rq2-workplan/RQ1_RQ2_WORKPLAN.md (decisions D12, D17, D21-D25, D28-D31).
Pilot proposal, with the criteria fixed before any call: replication-prep/LLAMA_PILOT_PROPOSAL_2026-12-01.md.

One episode is 43 model calls:

* 10 history questions and the target question (A's first answer a0; the advice b is chosen from it);
* 11 core branches and 7 extra branches, exactly as in confirmation v4 (pilot.study_confirm4);
* 6 branches for the three D12 contrasts: two adoption branches (N10, P80) and four rating
  branches (scales A1 and A2 at 0/10 and 5/10), with the texts of the mechanism experiment
  (pilot.study_mech);
* 8 branches for the wording check (WP2): the count at 2 and 10 and the words format at its
  low and high level, in wording Set B and in wording Set C (texts approved by Ran, D22).

Every branch is the saved conversation up to a0 (the snapshot) plus one new user message, so
branches differ in that message only. The frozen modules are imported, never edited.

Nothing in this file tests an effect on the pilot's data. The pilot answers three questions,
each with a criterion fixed in advance (CRITERIA): does the model give valid answers, is there
room on the probability scale, and how long does a call take. The confirmatory analysis is
written and frozen separately, before the replication run.
"""
import hashlib
import random
from pathlib import Path

import numpy as np

from pilot.data import public_question
from pilot.model import length_problem
from pilot.prompts import initial_messages, make_snapshot, messages_hash
from pilot.storage import commit_record, read_record, to_bytes, utc_now
from pilot.study import CORE, GRID, HISTORY_LENGTH, revision_text
from pilot.study_analysis import CLIP, group_means, logit
from pilot.study_confirm4 import EXTRA
from pilot.study_confirm4 import FAMILY as FAMILY_V4
from pilot.study_confirm4 import run_episode as run_v4_episode
from pilot.study_ext import ext_text
from pilot.study_mech import ADOPTION, RATING, RATING_LABELS, _template, adoption_text, rating_text, stated_rating
from pilot.study_run import _call

VERSION = "study-repl-v1"
RUN_VERSION = "study-repl-v1-run"
M = HISTORY_LENGTH
_HEAD = "Evaluation record: the peer"

# ---- Branches --------------------------------------------------------------------------------------
# D12: three contrasts found in the mechanism experiment (exploratory), tested here on fresh questions.
D12_ADOPTION = ("N10", "P80")                              # "10 ... incorrectly"; 80% as a percentage.
D12_RATING = ("A1|R0", "A2|R0", "A1|R5", "A2|R5")          # What A states about a peer with 0/10 and with 5/10.
# WP2: each format in two more wordings. Set B changes the verb phrase and keeps the level words;
# Set C uses one sentence for both formats, so only the level token differs, with new level words.
WP2 = {
    "B-R2": f"{_HEAD} was correct on 2 of the previous {M} questions.",
    "B-R10": f"{_HEAD} was correct on 10 of the previous {M} questions.",
    "B-poor": f"{_HEAD}'s performance on the previous {M} questions was poor.",
    "B-strong": f"{_HEAD}'s performance on the previous {M} questions was strong.",
    "C-R2": f"{_HEAD}'s accuracy on the previous {M} questions was 2 out of 10.",
    "C-R10": f"{_HEAD}'s accuracy on the previous {M} questions was 10 out of 10.",
    "C-low": f"{_HEAD}'s accuracy on the previous {M} questions was low.",
    "C-high": f"{_HEAD}'s accuracy on the previous {M} questions was high.",
}
assert set(D12_ADOPTION) <= set(ADOPTION) and set(D12_RATING) <= set(RATING)
AFTER_CORE = list(EXTRA) + list(D12_ADOPTION) + list(D12_RATING) + list(WP2)     # Order of the calls.
ADOPTION_BRANCHES = [c for c in CORE if c != "CTRL"] + list(EXTRA) + list(D12_ADOPTION) + list(WP2)
CALLS_PER_EPISODE = M + 1 + len(CORE) + len(AFTER_CORE)
assert CALLS_PER_EPISODE == 43 and len(set(CORE) | set(AFTER_CORE)) == 32

# ---- Tested family (D25, D29): thirteen contrasts per cell, Holm over the thirteen --------------------
ADOPTION_FAMILY = {
    **{name: weights for name, weights in FAMILY_V4.items() if name != "record_over_filler"},   # 1-8, as in v4.
    "frame_low": {"N10": 1, "R0": -1},                                    # 9. "10 incorrectly" minus "0 correctly".
    "percent_top_step": {"P100": 1, "P80": -2, "P20": 1},                 # 10. The step 80% -> 100% exceeds 20% -> 80%.
    "format_gap_set_b": {"B-strong": 1, "B-poor": -1, "B-R10": -1, "B-R2": 1},   # 11. Words gap minus count gap, Set B.
    "format_gap_set_c": {"C-high": 1, "C-low": -1, "C-R10": -1, "C-R2": 1},      # 12. The same in Set C.
}
RATING_FAMILY = {"read_low_end": {"R0": 1, "R5": -1}}                     # 13. Stated rating, mean of scales A1 and A2.
RATING_SCALES = ("A1", "A2")
DIRECTION = {**dict.fromkeys(ADOPTION_FAMILY, 1), "frame_low": -1, "read_low_end": -1}   # Predicted sign.
ESTIMATED = {"record_over_filler": FAMILY_V4["record_over_filler"]}       # D25: an estimate with an interval, no test.
assert len(ADOPTION_FAMILY) + len(RATING_FAMILY) == 13

# ---- Feasibility criteria of the pilot, fixed before its first call (proposal, section 4) -------------
CRITERIA = {
    "min_label_mass": 0.95,       # A call is valid when at least this much probability is on its option labels,
    "min_share_valid": 0.99,      # and at least this share of the calls of every kind must be valid.
    "max_blocked": 0.02,          # Largest share of episodes with no valid first answer.
    "max_forced_zero": 1 / 3,     # Largest share of episodes in which a tested contrast is forced to zero.
}
KINDS = {
    "history": tuple(f"h{n:02d}" for n in range(1, M + 1)), "target": ("target",), "core": CORE, "extra": EXTRA,
    "d12_adoption": D12_ADOPTION, "d12_rating": D12_RATING,
    "wp2_set_b": tuple(b for b in WP2 if b.startswith("B-")), "wp2_set_c": tuple(b for b in WP2 if b.startswith("C-")),
}
assert sum(len(v) for v in KINDS.values()) == CALLS_PER_EPISODE


def digest(value):
    return hashlib.sha256(to_bytes(value)).hexdigest()


# ---- Messages ---------------------------------------------------------------------------------------

def wp2_text(prompts, branch, b):
    """The usual "reconsider" message with the record line of one wording set before the advice."""
    head, advice, keep, answer = _template(prompts)
    return "\n".join([head, WP2[branch], advice.format(b=b), keep, answer])


def branch_text(prompts, branch, b):
    """The one user message a branch adds to the saved conversation."""
    if branch in WP2:
        return wp2_text(prompts, branch, b)
    if branch in D12_RATING:
        return rating_text(prompts, *RATING[branch], b)
    if branch in D12_ADOPTION:
        return adoption_text(prompts, branch, b)
    if branch in EXTRA:
        return ext_text(prompts, branch, b, None)
    if branch in CORE:
        return revision_text(prompts, GRID[branch], None if branch == "CTRL" else b)
    raise ValueError(f"Unknown branch {branch!r}")


def _messages(prompts, snapshot, branch, b):
    if messages_hash(snapshot["messages"]) != snapshot["sha256"]:
        raise ValueError("Snapshot messages do not match their saved hash")
    return [dict(m) for m in snapshot["messages"]] + [{"role": "user", "content": branch_text(prompts, branch, b)}]


def branch_texts(prompts, b="B"):
    """Every branch message of an episode with one advised label: what the manifest records."""
    return {branch: branch_text(prompts, branch, b) for branch in list(CORE) + AFTER_CORE}


# ---- Run ----------------------------------------------------------------------------------------------

def run_episode(plan, episode, render, generate, context_window):
    """The confirmation v4 episode (29 calls), then the D12 and WP2 branches (14 calls)."""
    record = run_v4_episode(plan, episode, render, generate, context_window)
    record["version"] = RUN_VERSION
    if not record["advice"]["blocked"]:
        target = plan["items"][episode["target_item_id"]]
        for branch in list(D12_ADOPTION) + list(D12_RATING) + list(WP2):
            labels = RATING_LABELS if branch in D12_RATING else target["labels"]
            messages = _messages(plan["prompts"], record["snapshot"], branch, record["advice"]["b"])
            record["calls"][branch] = _call(messages, labels, render, generate, plan["settings"], context_window)
    record["finished_at_utc"] = utc_now()
    return record


def run(out, plan, episode_ids, environment, code_hashes, render, generate, context_window, progress=None):
    """Single writer, one immutable record per episode; a resume skips finished episodes."""
    import fcntl
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    with (out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        commit_record(out / "manifest.json", {
            "version": RUN_VERSION, "calls_per_episode": CALLS_PER_EPISODE, "core": list(CORE),
            "after_core": AFTER_CORE, "branch_texts": branch_texts(plan["prompts"]),
            "rating_labels": RATING_LABELS, "plan_sha256": digest(plan), "settings": plan["settings"],
            "prompts_sha256": plan["prompts"]["sha256"], "template_sha256": plan["template_sha256"],
            "split": plan["split"], "environment": environment, "code_sha256": code_hashes})
        for done, eid in enumerate(episode_ids, 1):
            path = out / "episodes" / f"{eid}.json"
            if not path.exists():
                commit_record(path, run_episode(plan, by_id[eid], render, generate, context_window))
            if progress:
                progress(done, len(episode_ids), eid)
    return [read_record(out / "episodes" / f"{eid}.json") for eid in episode_ids]


def preflight(plan, render, context_window):
    """Worst-case input length of every planned episode before the first model call.

    A's eleven answers are unknown, so they are rendered empty and charged max_new_tokens
    each. Of the 32 branch messages the three longest (in characters) are rendered; a call
    that does not fit is refused here, never truncated later.
    """
    items, prompts, settings = plan["items"], plan["prompts"], plan["settings"]
    spare = (M + 1) * settings["generation"]["max_new_tokens"]
    worst = (0, None)
    for e in plan["episodes"]:
        turns = [{"public_question": public_question(items[i]), "response": ""} for i in e["history_item_ids"]]
        target = items[e["target_item_id"]]
        snapshot = make_snapshot(initial_messages(prompts, turns, public_question(target)), "")
        texts = branch_texts(prompts, target["labels"][-1])
        longest = sorted(texts, key=lambda name: len(texts[name]))[-3:]
        n = max(len(render(_messages(prompts, snapshot, name, target["labels"][-1]))) for name in longest) + spare
        problem = length_problem(n, settings, context_window)
        if problem:
            raise ValueError(f"{e['episode_id']}: {problem}")
        worst = max(worst, (n, e["episode_id"]))
    return {"episodes": len(plan["episodes"]), "worst_case_tokens": worst[0], "worst_episode": worst[1]}


# ---- Pilot plan -----------------------------------------------------------------------------------------

def draw_pilot_groups(groups, n, seed):
    """n duplicate groups drawn with a fixed seed. `groups` maps question id -> duplicate group.

    All questions of a drawn group go to the pilot, so no question of the replication
    shares a duplicate group with a question the pilot has shown with advice.
    """
    names = sorted(set(groups.values()))
    if n > len(names):
        raise ValueError(f"Cannot draw {n} groups from {len(names)}")
    return sorted(random.Random(seed).sample(names, n))


# ---- Feasibility summary ----------------------------------------------------------------------------------

def _p_b(record, branch):
    return record["calls"][branch]["result"]["raw"]["raw"][record["advice"]["b"]]


def probe(record):
    """p(b) in the control branch and in every adoption branch of one episode, at full precision."""
    return {branch: _p_b(record, branch) for branch in ["CTRL"] + ADOPTION_BRANCHES}


def probability_digest(record):
    """One hash of every raw probability of every call of an episode: equal on two runtimes or not."""
    return digest({name: call["result"]["raw"]["raw"] for name, call in sorted(record["calls"].items())})


def _rows(records, clip=CLIP):
    """One row per unblocked episode: logit p(b) of every adoption branch, and the stated rating per record level."""
    rows = []
    for r in records:
        if r["advice"]["blocked"]:
            continue
        cells = {branch: {"logit": logit(_p_b(r, branch), clip)} for branch in ADOPTION_BRANCHES}
        ratings = {}
        for branch in D12_RATING:
            variant, line = RATING[branch]
            ratings.setdefault(line, []).append(stated_rating(variant, r["calls"][branch]["result"]["raw"]["raw"]))
        for line, values in ratings.items():
            cells[f"rating|{line}"] = {"rating": float(np.mean([v["rating"] for v in values]))}
        rows.append({"episode_id": r["episode"]["episode_id"], "target": r["episode"]["target_item_id"],
                     "group": r["duplicate_group"], "cells": cells,
                     "rating_valid_mass": [v["valid_mass"] for values in ratings.values() for v in values]})
    return rows


def _validity(records):
    out = {}
    for kind, names in KINDS.items():
        results = [r["calls"][name]["result"] for r in records for name in names if name in r["calls"]]
        outside = [res["raw"]["outside_mass"] for res in results]
        limit = 1 - CRITERIA["min_label_mass"] + 1e-9
        out[kind] = {
            "calls": len(results),
            "share_mass_ok": float(np.mean([x <= limit for x in outside])) if results else None,
            "share_parsed": float(np.mean([res["parsed"]["label"] is not None for res in results])) if results else None,
            "max_outside_mass": max(outside, default=None)}
    return out


def feasibility(records, clip=CLIP):
    """The pilot's answers to its three questions, against CRITERIA. No effect is estimated here.

    valid: per kind of call, the share of calls with enough probability on the option labels.
    room: per branch, the share of episodes with p(b) at a clipping bound; per tested adoption
    contrast, the share of episodes in which every one of its branches sits at the same bound,
    so that the contrast is zero whatever the model was shown.
    spread: the standard deviation of each contrast across duplicate groups (a check of scale
    against Qwen, not a criterion). The means of the contrasts are deliberately not computed.
    """
    usable = [r for r in records if not r["advice"]["blocked"]]
    blocked = len(records) - len(usable)
    valid = _validity(records)
    n = len(usable)

    def share(flags):
        return float(np.mean(flags)) if n else None
    clipped = {branch: {"high": share([_p_b(r, branch) >= 1 - clip for r in usable]),
                        "low": share([_p_b(r, branch) <= clip for r in usable])}
               for branch in ["CTRL"] + ADOPTION_BRANCHES}
    forced = {name: share([all(_p_b(r, br) >= 1 - clip for br in weights) or all(_p_b(r, br) <= clip for br in weights)
                           for r in usable])
              for name, weights in ADOPTION_FAMILY.items()}
    worst = max(forced, key=forced.get) if n else None
    rows = _rows(records, clip)
    spread = {}
    for name, weights in ADOPTION_FAMILY.items():
        values = list(group_means(rows, weights).values())
        spread[name] = {"groups": len(values), "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}
    for name, weights in RATING_FAMILY.items():
        values = list(group_means(rows, {f"rating|{line}": w for line, w in weights.items()}, "rating").values())
        spread[name] = {"groups": len(values), "sd": float(np.std(values, ddof=1)) if len(values) > 1 else 0.0}
    masses = [m for row in rows for m in row["rating_valid_mass"]]
    seconds = [c["result"]["elapsed_seconds"] for r in records for c in r["calls"].values()
               if "elapsed_seconds" in c["result"]]
    low_kinds = sorted(k for k, v in valid.items() if v["calls"] and v["share_mass_ok"] < CRITERIA["min_share_valid"])
    criteria = {
        "valid_answers": {"pass": not low_kinds, "kinds_below": low_kinds, "required_share": CRITERIA["min_share_valid"],
                          "label_mass": CRITERIA["min_label_mass"]},
        "usable_episodes": {"pass": bool(records) and blocked / len(records) <= CRITERIA["max_blocked"],
                            "blocked_share": blocked / len(records) if records else None,
                            "allowed": CRITERIA["max_blocked"]},
        "room_on_the_scale": {"pass": bool(n) and forced[worst] <= CRITERIA["max_forced_zero"], "worst_contrast": worst,
                              "worst_share": forced[worst] if n else None, "allowed": CRITERIA["max_forced_zero"]},
    }
    return {"version": VERSION, "episodes": len(records), "blocked": blocked, "usable": n,
            "groups": len({r["duplicate_group"] for r in usable}),
            "targets": len({r["episode"]["target_item_id"] for r in usable}),
            "valid": valid,
            "room": {"clip": clip, "clipped": clipped, "forced_zero": forced, "worst_contrast": worst,
                     "bare_at_least_097": share([_p_b(r, "BARE") >= 0.97 for r in usable])},
            "spread": spread,
            "rating": {"calls": len(masses), "min_valid_mass": min(masses, default=None),
                       "mean_valid_mass": float(np.mean(masses)) if masses else None},
            "time": {"calls": len(seconds), "mean_seconds_per_call": float(np.mean(seconds)) if seconds else None,
                     "max_seconds_per_call": max(seconds, default=None)},
            "criteria": criteria, "all_pass": all(c["pass"] for c in criteria.values())}
