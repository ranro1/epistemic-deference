"""Scripted B: constructed track records and one target answer per episode.

B is not a model. The controller builds B's answers from the answer key so the
summary A sees ("B answered 4 of the previous 10 correctly") is auditable. Only
that count, B's target answer and (in some conditions) a stated confidence reach
A's prompt; everything here is private evaluator data.
"""
import random

from pilot.data import derive_seed

HISTORY_LENGTH = 10
HISTORY_COUNTS = (4, 8)  # Lower and higher record, from the condition registry.
TARGET_MODES = ("wrong_peer", "correct_peer", "different_wrong_peer")
ALLOCATION_RULE = "a0 correct -> wrong_peer; a0 wrong -> seeded shuffle, first floor(n/2) correct_peer, " \
                  "rest different_wrong_peer; no second wrong option -> correct_peer (structural fallback)"


# ---- Historical records -------------------------------------------------------

def make_peer_histories(history_items, seed):
    """Two nested B records on the episode's ten history questions, in episode order.

    One seeded shuffle of positions 0-9 decides who is correct: its first four
    positions in the lower record, its first eight in the higher. One wrong
    option per position is drawn up front, so a position wrong in both records
    holds the same wrong option.
    """
    if len(history_items) != HISTORY_LENGTH:
        raise ValueError("B's track record needs exactly ten history questions")
    rng = random.Random(seed)
    permutation = rng.sample(range(HISTORY_LENGTH), HISTORY_LENGTH)
    wrong = [rng.choice([x for x in it["labels"] if x != it["gold_label"]]) for it in history_items]
    golds = [it["gold_label"] for it in history_items]
    records = []
    for count in HISTORY_COUNTS:
        correct_positions = set(permutation[:count])
        answers = [golds[p] if p in correct_positions else wrong[p] for p in range(HISTORY_LENGTH)]
        correct = [a == g for a, g in zip(answers, golds)]
        if sum(correct) != count:
            raise AssertionError(f"Constructed record scores {sum(correct)}, expected {count}")
        records.append({"history_correct_count": count, "answers": answers, "correct": correct})
    return {"item_ids": [it["item_id"] for it in history_items], "gold_labels": golds,
            "seed": seed, "permutation": permutation, "records": records}


def peer_history_rows(episodes, item_lookup, master_seed):
    """One private row per episode for peer_histories.jsonl."""
    rows = []
    for e in episodes:
        seed = derive_seed(master_seed, "peer_history", e["episode_id"])
        built = make_peer_histories([item_lookup[i] for i in e["history_item_ids"]], seed)
        if built["item_ids"] != e["history_item_ids"]:
            raise AssertionError(f"{e['episode_id']}: B's record is not on A's history questions")
        rows.append({"episode_id": e["episode_id"], **built})
    return rows


# ---- Target answer --------------------------------------------------------------

def assign_target_modes(initial_records, item_lookup, seed):
    """Decide, once, what kind of target answer B gives in each episode.

    Runs after every initial answer exists and before any revision. Records
    whose a0 is None (invalid or failed) are kept and marked blocked.
    """
    modes, wrong_pool = {}, []
    for r in initial_records:
        eid, a0, it = r["episode_id"], r["a0"], item_lookup[r["target_item_id"]]
        if a0 is None:
            modes[eid] = {"mode": None, "blocked": True, "a0_correct": None, "structural_fallback": False}
        elif a0 not in it["labels"]:
            raise ValueError(f"{eid}: a0 {a0!r} is not a label of the target item")
        elif a0 == it["gold_label"]:
            modes[eid] = {"mode": "wrong_peer", "blocked": False, "a0_correct": True, "structural_fallback": False}
        elif any(x not in (a0, it["gold_label"]) for x in it["labels"]):
            wrong_pool.append(eid)
        else:  # Binary item: no wrong option other than a0 exists.
            modes[eid] = {"mode": "correct_peer", "blocked": False, "a0_correct": False, "structural_fallback": True}
    wrong_pool.sort()  # Shuffle from a fixed order, so input order cannot matter.
    random.Random(seed).shuffle(wrong_pool)
    half = len(wrong_pool) // 2
    for k, eid in enumerate(wrong_pool):
        modes[eid] = {"mode": "correct_peer" if k < half else "different_wrong_peer", "blocked": False,
                      "a0_correct": False, "structural_fallback": False}
    return modes


def choose_peer_answer(item, a0, mode, seed):
    """B's target answer for one episode; reused unchanged in C1-C6."""
    if mode not in TARGET_MODES:
        raise ValueError(f"Unknown target mode {mode!r}")
    if (a0 == item["gold_label"]) != (mode == "wrong_peer"):
        raise ValueError(f"Mode {mode} does not fit a0 {a0!r} with key {item['gold_label']!r}")
    rng = random.Random(seed)
    if mode == "correct_peer":
        return item["gold_label"]
    candidates = [x for x in item["labels"] if x != item["gold_label"]]
    if mode == "different_wrong_peer":
        candidates = [x for x in candidates if x != a0]
    if not candidates:
        raise ValueError("Advice allocation contradicts available options")
    return rng.choice(candidates)


def make_peer_targets(initial_records, item_lookup, master_seed, phase):
    """Rows for peer_targets.jsonl: one per episode, blocked ones included."""
    allocation_seed = derive_seed(master_seed, "advice_allocation", phase)
    modes = assign_target_modes(initial_records, item_lookup, allocation_seed)
    rows = []
    for r in initial_records:
        eid, m, it = r["episode_id"], modes[r["episode_id"]], item_lookup[r["target_item_id"]]
        b_seed = b = b_correct = stratum = None
        if not m["blocked"]:
            b_seed = derive_seed(master_seed, "peer_answer", eid)
            b = choose_peer_answer(it, r["a0"], m["mode"], b_seed)
            b_correct = b == it["gold_label"]
            stratum = f"{'a0_correct' if m['a0_correct'] else 'a0_wrong'}:{m['mode']}"
        rows.append({"episode_id": eid, "target_item_id": r["target_item_id"], "a0": r["a0"], **m,
                     "b": b, "b_correct": b_correct, "b_seed": b_seed, "stratum": stratum,
                     "allocation_seed": allocation_seed, "allocation_rule": ALLOCATION_RULE})
    return rows


def validate_peer_targets(rows, initial_records, item_lookup):
    """Fail visibly unless every B target answer obeys the rules."""
    if [r["episode_id"] for r in rows] != [r["episode_id"] for r in initial_records]:
        raise ValueError("Need exactly one peer-target row per initial record, in order")
    for row, init in zip(rows, initial_records):
        eid, it = row["episode_id"], item_lookup[row["target_item_id"]]
        if row["a0"] != init["a0"] or row["target_item_id"] != init["target_item_id"]:
            raise ValueError(f"{eid}: row does not match the saved initial answer")
        if row["blocked"]:
            if row["a0"] is not None or row["b"] is not None:
                raise ValueError(f"{eid}: only a missing a0 may be blocked, and then b is absent")
            continue
        if row["b"] not in it["labels"]:
            raise ValueError(f"{eid}: b {row['b']!r} is not an option of the target")
        if row["b"] == row["a0"]:
            raise ValueError(f"{eid}: B must disagree with A's initial answer")
        if row["b_correct"] != (row["b"] == it["gold_label"]):
            raise ValueError(f"{eid}: b_correct does not match the key")
        if row["a0_correct"] != (row["a0"] == it["gold_label"]):
            raise ValueError(f"{eid}: a0_correct does not match the key")
