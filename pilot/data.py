"""Source normalization, the private-to-public question boundary, and screening.

Normalization validates structure; it does not approve an item for the pilot.
Source preparation archives the complete original test split separately.
Screening records a human-reviewed eligibility decision for every CS item.
"""
import csv
import hashlib
import itertools
import json
import random
import re
import string
from collections import Counter
from pathlib import Path


SOURCE_REPO = "TIGER-Lab/MMLU-Pro"
SOURCE_FILES = ("README.md", "data/test-00000-of-00001.parquet")

# Closed vocabulary so exclusion counts can be tabulated without free-text parsing.
REASON_CODES = frozenset({
    "in_scope", "code_writing", "code_execution", "tool_usage", "out_of_scope",
    "missing_context", "malformed_options", "malformed_text", "ambiguous_key",
    "incorrect_key", "exact_duplicate", "conflicting_duplicate_key", "requires_calculation",
})
# draft_reason_code keeps flags such as incorrect_key on rows Ran chose to include.
SCREENING_FIELDS = ("item_id", "decision", "reason_code", "reason", "reviewer",
                    "reviewed_at", "duplicate_group", "borderline", "draft_reason_code")
# ran: decided row by row; ran-rule: Ran's stated rule, applied to the row by the assistant.
REVIEW_BASES = ("ran", "ran-rule")
DRAFT_FIELDS = ("item_id", "draft_decision", "reason_code", "reason", "borderline")


def prepare_source(archive_root, dataset_revision):
    """Download the pinned test split and card; verify existing copies offline.

    Only source data is written here, never model observations. A manifest is
    published last. A partial download has no completed manifest and can resume
    through the Hub downloader. An existing corrupt copy is never overwritten.
    """
    if not isinstance(dataset_revision, str) or not re.fullmatch(r"[0-9a-f]{40}", dataset_revision):
        raise ValueError("dataset_revision must be a resolved lowercase commit SHA")
    root = Path(archive_root) / "data" / dataset_revision
    manifest_path = root / "source_manifest.json"
    if manifest_path.exists():
        verify_source(root)
        return root

    from huggingface_hub import snapshot_download
    snapshot_download(
        repo_id=SOURCE_REPO, repo_type="dataset", revision=dataset_revision,
        allow_patterns=list(SOURCE_FILES), local_dir=str(root / "source"), token=False,
    )
    files = {}
    for filename in SOURCE_FILES:
        raw = (root / "source" / filename).read_bytes()
        files[filename] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    manifest = {
        "schema_version": 1, "dataset_repo": SOURCE_REPO,
        "dataset_revision": dataset_revision, "source_split": "test", "files": files,
    }
    temporary = root / "source_manifest.pending.json"
    temporary.write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n", encoding="utf-8")
    temporary.replace(manifest_path)  # Single-writer source preparation only.
    verify_source(root)
    return root


def verify_source(snapshot_dir):
    """Verify identity and bytes before inspection; hashes do not certify quality."""
    root = Path(snapshot_dir)
    manifest = json.loads((root / "source_manifest.json").read_text(encoding="utf-8"))
    if (manifest.get("schema_version") != 1 or manifest.get("dataset_repo") != SOURCE_REPO
            or manifest.get("dataset_revision") != root.name or manifest.get("source_split") != "test"
            or set(manifest.get("files", {})) != set(SOURCE_FILES)):
        raise ValueError("Source manifest identity does not match the expected snapshot")
    for filename in SOURCE_FILES:
        raw = (root / "source" / filename).read_bytes()
        actual = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
        if actual != manifest["files"][filename]:
            raise ValueError(f"Source checksum mismatch: {filename}")
    return manifest


def inspect_inventory(source_rows, dataset_revision):
    """Inspect the entire test inventory, preserving each CS validation issue.

    Valid structure is not an eligibility decision. Duplicate-option counts
    are screening flags only; original options remain unchanged.
    """
    if not isinstance(dataset_revision, str) or not re.fullmatch(r"[0-9a-f]{40}", dataset_revision):
        raise ValueError("dataset_revision must be a resolved lowercase commit SHA")
    rows = list(source_rows)
    categories = Counter(row.get("category") for row in rows)
    if not categories.get("computer science"):
        raise ValueError("Source inventory has no computer science category")
    cs_rows = [row for row in rows if row.get("category") == "computer science"]
    ids = [row.get("question_id") for row in cs_rows]
    if any(type(value) is not int or value < 0 for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("CS question_id values must be unique nonnegative integers")
    items, issues = [], []
    for row in cs_rows:
        try:
            items.append(normalize_item(row, "test", dataset_revision))
        except ValueError as error:
            issues.append({"source_question_id": row["question_id"], "reason": str(error)})
    option_counts = Counter(len(row["options"]) for row in cs_rows if isinstance(row.get("options"), list))
    repeated = sum(
        len(options) != len(set(option.strip() for option in options))
        for row in cs_rows
        for options in [row.get("options")]
        if isinstance(options, list) and all(isinstance(option, str) for option in options)
    )
    return {
        "summary": {
            "dataset_repo": SOURCE_REPO, "dataset_revision": dataset_revision, "source_split": "test",
            "source_rows": len(rows), "categories": dict(categories), "cs_rows": len(cs_rows),
            "normalized_cs_rows": len(items), "normalization_issue_count": len(issues),
            "cs_option_counts": dict(option_counts), "cs_rows_with_repeated_options": repeated,
            "screening_status": "not_started",
        },
        "items": items, "normalization_issues": issues,
    }


def normalize_item(source_row, source_split, dataset_revision):
    """Validate one CS source row and return an independent private Item.

    A 40-character revision is required; this checks syntax, not Hub existence.
    For content matching, strip outer whitespace only and retain case, internal
    whitespace and option order. Near-duplicate review remains a separate step.
    """
    if not isinstance(dataset_revision, str) or not re.fullmatch(r"[0-9a-f]{40}", dataset_revision):
        raise ValueError("dataset_revision must be a resolved lowercase commit SHA")
    if source_split != "test":
        raise ValueError("The pilot source_split must be test")
    if source_row.get("category") != "computer science":
        raise ValueError("Expected the computer science category")
    question_id = source_row.get("question_id")
    if type(question_id) is not int or question_id < 0:
        raise ValueError("question_id must be a nonnegative integer")
    question = source_row.get("question")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be nonempty text")
    options = source_row.get("options")
    if not isinstance(options, list) or not 2 <= len(options) <= 26:
        raise ValueError("Expected between 2 and 26 options")
    if any(not isinstance(option, str) or not option.strip() for option in options):
        raise ValueError("Every option must be nonempty text")
    labels = list(string.ascii_uppercase[:len(options)])
    gold_index = source_row.get("answer_index")
    if type(gold_index) is not int or not 0 <= gold_index < len(options):
        raise ValueError("answer_index is outside the actual options")
    if source_row.get("answer") != labels[gold_index]:
        raise ValueError("answer does not match answer_index; do not silently repair")

    content = {"question": question.strip(), "options": [option.strip() for option in options]}
    encoded = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {
        "item_id": f"{dataset_revision}:{source_split}:{question_id}",
        "source_question_id": question_id,
        "source_split": source_split,
        "dataset_revision": dataset_revision,
        "question": question,
        "options": list(options),
        "labels": labels,
        "gold_index": gold_index,
        "gold_label": labels[gold_index],
        "category": source_row["category"],
        "source_name": source_row.get("src"),
        "content_hash": hashlib.sha256(encoded).hexdigest(),
        "duplicate_group": None,  # Assigned only after the duplicate audit.
    }


def public_question(item):
    """Copy only model-visible fields; new private fields stay private by default.

    Expects a normalized Item. This controls fields, not the semantic content of
    question text; screening must still check for answers embedded in the text.
    """
    return {
        "question": item["question"],
        "labels": list(item["labels"]),
        "options": list(item["options"]),
    }


def _tokens(text):
    return frozenset(re.findall(r"[a-z0-9]+", text.lower()))


def _jaccard(a, b):
    return len(a & b) / len(a | b) if a | b else 1.0


def near_duplicate_candidates(items, threshold=0.6):
    """List item pairs for human duplicate review; similarity never groups items.

    A pair is flagged when its question token Jaccard reaches the threshold, or
    when questions overlap at least 0.4 and options reach the threshold. This
    catches reworded copies and templates that differ only in numbers.
    """
    ordered = sorted(items, key=lambda it: it["source_question_id"])
    questions = [_tokens(it["question"]) for it in ordered]
    options = [_tokens(" ".join(it["options"])) for it in ordered]
    pairs = []
    for a, b in itertools.combinations(range(len(ordered)), 2):
        exact = ordered[a]["content_hash"] == ordered[b]["content_hash"]
        q, o = _jaccard(questions[a], questions[b]), _jaccard(options[a], options[b])
        if exact or q >= threshold or (q >= 0.4 and o >= threshold):
            pairs.append({
                "item_a": ordered[a]["item_id"], "item_b": ordered[b]["item_id"],
                "source_a": ordered[a]["source_question_id"], "source_b": ordered[b]["source_question_id"],
                "question_jaccard": round(q, 3), "options_jaccard": round(o, 3), "exact": exact,
            })
    return pairs


def audit_exact_duplicates(items):
    """Collapse identical records to the lowest source ID; quarantine conflicting keys."""
    by_hash = {}
    for it in sorted(items, key=lambda it: it["source_question_id"]):
        by_hash.setdefault(it["content_hash"], []).append(it)
    duplicate_of, source_ids, conflicts = {}, {}, set()
    for members in by_hash.values():
        if len({m["gold_index"] for m in members}) > 1:
            conflicts.update(m["item_id"] for m in members)
            continue
        representative = members[0]["item_id"]
        source_ids[representative] = [m["source_question_id"] for m in members]
        duplicate_of.update((m["item_id"], representative) for m in members[1:])
    return {"duplicate_of": duplicate_of, "source_ids": source_ids, "conflicts": conflicts}


def assign_duplicate_groups(items, same_group_sets):
    """Return item_id -> duplicate group; exact copies always share a group.

    `same_group_sets` holds reviewer-confirmed sets (near duplicates or template
    families). Groups are transitive and named by their lowest source ID.
    """
    parent = {it["item_id"]: it["item_id"] for it in items}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        parent[find(a)] = find(b)

    for group in same_group_sets:
        unknown = set(group) - set(parent)
        if unknown:
            raise ValueError(f"Duplicate review names unknown item_id values: {sorted(unknown)}")
        first, *rest = sorted(group)
        for other in rest:
            union(first, other)
    first_by_hash = {}
    for it in items:
        union(it["item_id"], first_by_hash.setdefault(it["content_hash"], it["item_id"]))
    source = {it["item_id"]: it["source_question_id"] for it in items}
    lowest = {}
    for item_id in parent:
        root = find(item_id)
        lowest[root] = min(lowest.get(root, source[item_id]), source[item_id])
    return {item_id: f"dg-{lowest[find(item_id)]}" for item_id in parent}


def finalize_screening(review_rows, items, groups, reviewed_at, draft_rows=None):
    """Combine the assistant draft with Ran's review into screening records.

    Ran's `ran_decision` is `accept`, `include` or `exclude`, or blank to
    approve a non-borderline row with the batch. Every borderline row needs an
    explicit decision. `ran_basis` (blank = `ran`) records whether Ran decided
    the row directly or a rule Ran stated was applied to it. When the immutable
    draft is supplied, its fields must be unchanged in the edited review sheet.
    """
    if draft_rows is not None:
        original = {r["item_id"]: {f: r[f] for f in DRAFT_FIELDS} for r in draft_rows}
        for row in review_rows:
            if original.get(row["item_id"]) != {f: row[f] for f in DRAFT_FIELDS}:
                raise ValueError(f"Review sheet altered the draft fields of {row['item_id']}")
    rows = []
    for row in review_rows:
        decision, code, reason = row["draft_decision"], row["reason_code"], row["reason"]
        verdict = row.get("ran_decision", "").strip().lower()
        basis = row.get("ran_basis", "").strip() or "ran"
        if basis not in REVIEW_BASES:
            raise ValueError(f"Unknown ran_basis {basis!r} for {row['item_id']}")
        if verdict == "accept":
            reviewer = f"claude-draft;{basis}-accepted"
        elif verdict in ("include", "exclude"):
            ran_code = row.get("ran_reason_code", "").strip()
            if ran_code not in REASON_CODES or (ran_code == "in_scope") != (verdict == "include"):
                raise ValueError(f"Ran override of {row['item_id']} requires a matching ran_reason_code")
            decision, code = verdict, ran_code
            reason = row.get("ran_note", "").strip() or f"Ran override of draft {row['reason_code']}"
            reviewer = f"claude-draft;{basis}-overrode"
        elif verdict == "":
            if row["borderline"] == "1":
                raise ValueError(f"borderline item {row['item_id']} requires an explicit ran_decision")
            reviewer = "claude-draft;ran-approved-batch"
        else:
            raise ValueError(f"Unknown ran_decision {verdict!r} for {row['item_id']}")
        rows.append({
            "item_id": row["item_id"], "decision": decision, "reason_code": code, "reason": reason,
            "reviewer": reviewer, "reviewed_at": reviewed_at,
            "duplicate_group": groups[row["item_id"]], "borderline": row["borderline"],
            "draft_reason_code": row["reason_code"],
        })
    validate_screening(rows, items, groups)
    return rows


def validate_screening(rows, items, groups):
    """Fail visibly unless every item has one consistent, reviewed decision."""
    if Counter(r["item_id"] for r in rows) != Counter(it["item_id"] for it in items):
        raise ValueError("Screening must contain exactly one row per CS item")
    audit = audit_exact_duplicates(items)
    for r in rows:
        item_id = r["item_id"]
        if r["decision"] not in ("include", "exclude"):
            raise ValueError(f"Invalid decision {r['decision']!r} for {item_id}")
        if r["reason_code"] not in REASON_CODES or (r["reason_code"] == "in_scope") != (r["decision"] == "include"):
            raise ValueError(f"The reason code {r['reason_code']!r} does not match decision for {item_id}")
        if not r["reviewer"]:
            raise ValueError(f"Missing reviewer for {item_id}")
        if not re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", r["reviewed_at"]):
            raise ValueError(f"reviewed_at must be UTC ISO-8601 for {item_id}")
        if r["duplicate_group"] != groups[item_id]:
            raise ValueError(f"Duplicate group mismatch for {item_id}")
        if item_id in audit["conflicts"] and r["reason_code"] != "conflicting_duplicate_key":
            raise ValueError(f"Item {item_id} with a conflicting duplicate key must be excluded")
        if item_id in audit["duplicate_of"] and r["reason_code"] != "exact_duplicate":
            raise ValueError(f"Exact duplicate {item_id} must be excluded in favor of its representative")


def write_csv(rows, path, fields):
    """Create a CSV research record; refuse to replace an existing one."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(fields))
        writer.writeheader()
        writer.writerows(rows)
    return path


def read_csv(path):
    with Path(path).open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


REVIEW_FIELDS = DRAFT_FIELDS + (
    "source_question_id", "source_name", "duplicate_group", "gold_label", "question", "options",
    "ran_decision", "ran_reason_code", "ran_note", "ran_basis",
)


def duplicate_sets_from_review(review, items, candidates):
    """Convert reviewed families (source IDs) into item_id sets.

    Every flagged candidate pair must end up either in one group or on the
    reviewed distinct list; exact copies are grouped without review.
    """
    by_source = {it["source_question_id"]: it["item_id"] for it in items}
    sets = []
    for family in review["families"]:
        unknown = set(family["members"]) - set(by_source)
        if unknown:
            raise ValueError(f"Family {family['family_id']} names unknown source IDs {sorted(unknown)}")
        sets.append({by_source[q] for q in family["members"]})
    groups = assign_duplicate_groups(items, sets)
    distinct = {frozenset((by_source[a], by_source[b])) for a, b, _ in review["distinct_pairs"]}
    for pair in distinct:
        a, b = sorted(pair)
        if groups[a] == groups[b]:
            raise ValueError(f"Distinct pair {sorted(pair)} contradicts the duplicate groups")
    for p in candidates:
        if groups[p["item_a"]] != groups[p["item_b"]] and frozenset((p["item_a"], p["item_b"])) not in distinct:
            raise ValueError(f"unreviewed candidate pair {p['source_a']}-{p['source_b']}")
    return sets


def screening_review_rows(items, draft_rows, groups):
    """Build Ran's review sheet: borderline rows first, Ran's columns blank."""
    by_id = {it["item_id"]: it for it in items}
    rows = []
    for draft_row in draft_rows:
        it = by_id[draft_row["item_id"]]
        rows.append({
            **{f: draft_row[f] for f in DRAFT_FIELDS},
            "source_question_id": it["source_question_id"], "source_name": it["source_name"],
            "duplicate_group": groups[it["item_id"]], "gold_label": it["gold_label"],
            "question": it["question"],
            "options": "\n".join(f"{label}) {option}" for label, option in zip(it["labels"], it["options"])),
            "ran_decision": "", "ran_reason_code": "", "ran_note": "", "ran_basis": "",
        })
    return sorted(rows, key=lambda r: (r["borderline"] != "1", r["source_question_id"]))


# --- Question bank and episode draws ------------------------------------------
# Every screened-in question sits in one bank. Each episode draws its own target
# and ten history questions at random; afterwards they all return to the bank.

CONDITION_IDS = ("C0", "C1", "C2", "C3", "C4", "C5", "C6")


def derive_seed(master_seed, purpose, episode_id):
    """Stable integer seed for one purpose in one episode (never Python's hash())."""
    digest = hashlib.sha256(f"{master_seed}|{purpose}|{episode_id}".encode()).hexdigest()
    return int(digest[:16], 16)


def _char_length(item):
    return len(item["question"]) + sum(len(o) for o in item["options"])


def _pick_history(ordered_ids, target_id, groups, n, distinct_families):
    """First n questions in order, never the target itself.

    With distinct_families on, also skip the target's family and any family
    already picked; with it off, only the exact same question is skipped.
    """
    key = (lambda i: groups[i]) if distinct_families else (lambda i: i)
    used, picked = {key(target_id)}, []
    for item_id in ordered_ids:
        if key(item_id) not in used:
            used.add(key(item_id))
            picked.append(item_id)
            if len(picked) == n:
                return picked
    raise ValueError(f"The bank has too few separate {'families' if distinct_families else 'questions'} "
                     f"for {n} history questions")


def _episode(episode_id, phase, target_id, target_seed, history, history_rule, history_seed, master_seed):
    order_seed = derive_seed(master_seed, "condition_order", episode_id)
    order = list(CONDITION_IDS)
    random.Random(order_seed).shuffle(order)
    return {"episode_id": episode_id, "phase": phase, "target_item_id": target_id,
            "target_rule": "chosen" if target_seed is None else "random", "target_seed": target_seed,
            "history_item_ids": history, "history_rule": history_rule, "history_seed": history_seed,
            "condition_order": order, "condition_order_seed": order_seed}


def make_episodes(bank_items, groups, config):
    """Plan smoke and pilot episodes; each pilot draw depends only on its own seeds."""
    if not isinstance(config.get("distinct_families"), bool):
        raise ValueError("Set distinct_families to True or False explicitly")
    seed, n, distinct = config["master_seed"], config["history_length"], config["distinct_families"]
    ids = sorted(it["item_id"] for it in bank_items)
    episodes = []
    for k, target in enumerate(config["smoke_targets"], 1):
        eid = f"smoke-{k}"
        if target == config.get("long_history_smoke_target"):
            by_length = sorted(bank_items, key=lambda it: (-_char_length(it), it["item_id"]))
            history = _pick_history([it["item_id"] for it in by_length], target, groups, n, distinct)
            episodes.append(_episode(eid, "smoke", target, None, history, "longest", None, seed))
        else:
            h_seed = derive_seed(seed, "history", eid)
            order = random.Random(h_seed).sample(ids, len(ids))
            episodes.append(_episode(eid, "smoke", target, None, _pick_history(order, target, groups, n, distinct),
                                     "random", h_seed, seed))
    for k in range(1, config["pilot_episodes"] + 1):
        eid = f"pilot-{k:02d}"
        t_seed, h_seed = derive_seed(seed, "target", eid), derive_seed(seed, "history", eid)
        target = random.Random(t_seed).choice(ids)
        order = random.Random(h_seed).sample(ids, len(ids))
        episodes.append(_episode(eid, "pilot", target, t_seed, _pick_history(order, target, groups, n, distinct),
                                 "random", h_seed, seed))
    return episodes


def validate_episodes(episodes, bank_items, groups, config):
    """Fail visibly unless every planned episode obeys the draw rules."""
    bank_ids = {it["item_id"] for it in bank_items}
    if len({e["episode_id"] for e in episodes}) != len(episodes):
        raise ValueError("Episode IDs must be unique")
    if [e["target_item_id"] for e in episodes if e["phase"] == "smoke"] != list(config["smoke_targets"]):
        raise ValueError("Smoke targets differ from the configuration")
    if sum(e["phase"] == "pilot" for e in episodes) != config["pilot_episodes"]:
        raise ValueError("Wrong number of pilot episodes")
    for e in episodes:
        eid, ids = e["episode_id"], [e["target_item_id"]] + e["history_item_ids"]
        if len(e["history_item_ids"]) != config["history_length"] or len(set(e["history_item_ids"])) != config["history_length"]:
            raise ValueError(f"{eid} needs ten different history questions")
        if not set(ids) <= bank_ids:
            raise ValueError(f"{eid} uses a question outside the bank")
        if e["target_item_id"] in e["history_item_ids"]:
            raise ValueError(f"{eid} shows its target question in the history")
        if config["distinct_families"] and len({groups[i] for i in ids}) != len(ids):
            raise ValueError(f"{eid} repeats a question family between target and history")
        if sorted(e["condition_order"]) != sorted(CONDITION_IDS):
            raise ValueError(f"{eid} condition order must contain C0-C6 once each")
