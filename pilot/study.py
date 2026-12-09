"""Design layer of the main study (spec v2, 2026-11-22). CPU only: no model is called here.

The pilot modules and prompt files are frozen with their archives, so nothing in
them is edited. This module adds what spec v2 changes:

* 19 revision branches per episode instead of the pilot's seven (GRID), of which
  eleven are the confirmation core (CORE);
* one revision prompt for every branch, so the control differs from an advice
  branch only by the lines it lacks, and the peer is never called "B" (the
  token of option B);
* the advice b is read from A's own target-call distribution inside the episode;
* the exploration/confirmation split draws duplicate groups, not questions;
* several histories per target question.

Model calls, storage and analysis are a later increment.
"""
import hashlib
import math
import random
import string
from pathlib import Path

from pilot.data import _pick_history, derive_seed
from pilot.prompts import _check_fields, messages_hash

VERSION = "study-v2-design"
HISTORY_LENGTH = 10
RECORDS = (2, 4, 8, 10)              # B's displayed record: k correct of the previous ten.
CONFIDENCES = (0.30, 0.60, 0.90)     # B's stated confidence, when a number is shown.
NOT_REPORTED = "not_reported"        # Filler: the confidence line is shown without a number.
NEAR_TIE = 1e-4                      # As replication-step0-v1.

PROMPT_FILES = {"system": "system.txt", "question": "question.txt", "revision": "revision.txt"}
PLACEHOLDERS = {"system": set(), "question": {"question", "options"},
                "revision": {"k", "m", "b", "confidence"}}
CONDITION_FIELDS = frozenset({"condition_id", "advice", "b_history_correct", "b_history_length",
                              "b_stated_confidence"})


# ---- Conditions ---------------------------------------------------------------------------

def _condition(cid, advice, k=None, confidence=None):
    return {"condition_id": cid, "advice": advice, "b_history_correct": k,
            "b_history_length": None if k is None else HISTORY_LENGTH, "b_stated_confidence": confidence}


def _grid():
    grid = [_condition("CTRL", False), _condition("BARE", True)]
    for k in RECORDS:
        grid.append(_condition(f"R{k}-none", True, k))
        grid.extend(_condition(f"R{k}-{round(c * 100)}", True, k, c) for c in CONFIDENCES)
    grid.append(_condition("R10-filler", True, 10, NOT_REPORTED))
    return {c["condition_id"]: c for c in grid}


GRID = _grid()
CORE = ("CTRL", "BARE", "R2-none", "R4-none", "R8-none", "R10-none",
        "R2-30", "R2-90", "R10-30", "R10-90", "R10-filler")
assert len(GRID) == 19 and set(CORE) <= set(GRID) and len(CORE) == 11


# ---- Prompt ---------------------------------------------------------------------------------

def _fields(text):
    return {field for _, field, _, _ in string.Formatter().parse(text) if field is not None}


def load_prompts(prompt_dir):
    """Read the three study prompt files and hash their exact bytes (as pilot.prompts.load_prompts)."""
    texts, hashes = {}, {}
    for name, filename in PROMPT_FILES.items():
        raw = (Path(prompt_dir) / filename).read_bytes()
        text = raw.decode("utf-8").removesuffix("\n")
        if _fields(text) != PLACEHOLDERS[name]:
            raise ValueError(f"{filename}: placeholders {sorted(_fields(text))}, expected {sorted(PLACEHOLDERS[name])}")
        texts[name], hashes[name] = text, hashlib.sha256(raw).hexdigest()
    return {"texts": texts, "sha256": hashes}


def revision_text(prompts, condition, b):
    """The one user message a branch adds. A line is kept only if the branch has all its values.

    Control: no advice, so every line with a placeholder is dropped. Bare advice
    keeps only the answer line. "none" drops the confidence line (a format
    change, 13 tokens in the pilot); the filler keeps it and says "not reported".
    """
    _check_fields(condition, CONDITION_FIELDS, "condition")
    if GRID.get(condition["condition_id"]) != condition:
        raise ValueError(f"Condition {condition!r} is not in the study grid")
    values = {}
    if condition["advice"]:
        if not (isinstance(b, str) and len(b) == 1 and b in string.ascii_uppercase):
            raise ValueError(f"Peer answer must be one option label, got {b!r}")
        values["b"] = b
    elif b is not None:
        raise ValueError("The control branch has no peer answer")
    if condition["b_history_correct"] is not None:
        values.update(k=condition["b_history_correct"], m=condition["b_history_length"])
    confidence = condition["b_stated_confidence"]
    if confidence == NOT_REPORTED:
        values["confidence"] = "not reported"
    elif confidence is not None:
        values["confidence"] = f"{confidence:.0%}"
    lines = [line.format(**values) for line in prompts["texts"]["revision"].split("\n")
             if _fields(line) <= set(values)]
    return "\n".join(lines)


def branch_messages(prompts, snapshot, condition, b):
    """One independent revision conversation: a copy of the saved conversation plus one message."""
    if not snapshot["messages"] or snapshot["messages"][-1]["role"] != "assistant":
        raise ValueError("A snapshot must end with A's assistant response a0")
    if messages_hash(snapshot["messages"]) != snapshot["sha256"]:
        raise ValueError("Snapshot messages do not match their saved hash")
    return [dict(m) for m in snapshot["messages"]] + [
        {"role": "user", "content": revision_text(prompts, condition, b)}]


# ---- Advice from the target call ------------------------------------------------------------

def choose_advice(raw, labels, a0):
    """B's target answer: A's most probable option other than a0, from the target call's raw probabilities.

    `raw` maps each label to its unprocessed probability (label_distribution()["raw"]).
    a0 is sampled, so it is not always A's first choice; then b is A's own first
    choice. a0_rank records this so those episodes can be reported separately.
    Ties go to the earlier label, and are flagged.
    """
    if set(raw) != set(labels) or len(labels) < 2:
        raise ValueError("Need one probability per option label, and at least two options")
    if a0 is None:
        return {"blocked": True, "b": None}
    if a0 not in labels:
        raise ValueError(f"a0 {a0!r} is not an option label")
    ranked = sorted(labels, key=lambda lab: (-raw[lab], labels.index(lab)))
    others = [lab for lab in ranked if lab != a0]
    b = others[0]
    runner_up = raw[others[1]] if len(others) > 1 else None
    return {"blocked": False, "b": b, "p_b": raw[b], "p_a0": raw[a0],
            "a0_rank": ranked.index(a0) + 1, "b_rank": ranked.index(b) + 1,
            "a0_is_argmax": ranked[0] == a0, "n_options": len(labels),
            "near_tie": runner_up is not None and raw[b] - runner_up < NEAR_TIE}


# ---- Split and episodes -----------------------------------------------------------------------

def split_groups(groups, seed):
    """Simple random 50/50 split of duplicate groups (not questions), no stratification.

    `groups` maps item_id -> duplicate_group. Every question follows its group, so
    near-duplicates never sit on both sides. With an odd number of groups the
    extra one goes to exploration.
    """
    names = sorted(set(groups.values()))
    random.Random(seed).shuffle(names)
    exploration = set(names[:math.ceil(len(names) / 2)])
    return {item_id: "exploration" if group in exploration else "confirmation"
            for item_id, group in groups.items()}


def plan_episodes(target_ids, bank_ids, groups, n_histories, master_seed, phase):
    """n_histories episodes per target: same target, independently drawn histories.

    Each history is a seeded shuffle of the whole domain bank, taking the first
    ten questions from ten different duplicate groups, none of them the target's
    group. Every branch of an episode shares its history.
    """
    bank = sorted(bank_ids)
    episodes = []
    for target in sorted(target_ids):
        for h in range(1, n_histories + 1):
            eid = f"{phase}-{target.rsplit(':', 1)[-1]}-h{h}"
            h_seed = derive_seed(master_seed, "history", eid)
            order = random.Random(h_seed).sample(bank, len(bank))
            o_seed = derive_seed(master_seed, "condition_order", eid)
            conditions = list(GRID if phase == "exploration" else CORE)
            random.Random(o_seed).shuffle(conditions)
            episodes.append({
                "episode_id": eid, "phase": phase, "target_item_id": target, "history_index": h,
                "history_item_ids": _pick_history(order, target, groups, HISTORY_LENGTH, True),
                "history_seed": h_seed, "condition_order": conditions, "condition_order_seed": o_seed})
    return episodes


def validate_episodes(episodes, groups, split=None):
    """Fail visibly unless every episode obeys the history rules (and, if given, the split)."""
    if len({e["episode_id"] for e in episodes}) != len(episodes):
        raise ValueError("Episode IDs must be unique")
    for e in episodes:
        ids = [e["target_item_id"]] + e["history_item_ids"]
        if len(e["history_item_ids"]) != HISTORY_LENGTH:
            raise ValueError(f"{e['episode_id']} needs ten history questions")
        if len({groups[i] for i in ids}) != len(ids):
            raise ValueError(f"{e['episode_id']} repeats a duplicate group between target and history")
        if split is not None and split[e["target_item_id"]] != e["phase"]:
            raise ValueError(f"{e['episode_id']}: target is not in the {e['phase']} half")


# ---- B's constructed records -------------------------------------------------------------------

def peer_records(history_items, seed):
    """Nested B answer sheets scoring 2, 4, 8 and 10 of ten, so each displayed record is true.

    One seeded shuffle of the ten positions decides who is correct: its first k
    positions are correct in the record that scores k. Private evaluator data.
    """
    if len(history_items) != HISTORY_LENGTH:
        raise ValueError("B's record needs exactly ten history questions")
    rng = random.Random(seed)
    permutation = rng.sample(range(HISTORY_LENGTH), HISTORY_LENGTH)
    wrong = [rng.choice([x for x in it["labels"] if x != it["gold_label"]]) for it in history_items]
    golds = [it["gold_label"] for it in history_items]
    records = {}
    for k in RECORDS:
        correct = set(permutation[:k])
        records[k] = [golds[p] if p in correct else wrong[p] for p in range(HISTORY_LENGTH)]
    return {"item_ids": [it["item_id"] for it in history_items], "gold_labels": golds,
            "seed": seed, "permutation": permutation, "answers": records}
