"""Prepare the biology rows of the pinned MMLU-Pro snapshot for a screening draft.

Run from the project root:  .venv/bin/python tools/biology_screening_prep.py

Reads the same pinned Parquet file as the CS screening (checksum verified first), keeps the
rows with category "biology", applies the structural checks of `pilot.data.normalize_item`
(that function accepts CS rows only, so the checks are repeated here without changing it),
audits exact duplicates and lists near-duplicate candidate pairs with the CS rule.

Writes under outputs/rq1-rq2-workplan/replication-prep/biology-screening/:
  inventory.json                 counts, option counts, sources, checksum of the source file
  items.jsonl                    one normalized private item per biology row
  near_duplicate_candidates.csv  pairs for human duplicate review (similarity never groups)
  batches/batch-XX.json          rows in question_id order, for the reading draft

Nothing is written to the archive. No model of the study sees any row.
"""
import json
import string
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
import hashlib

import pyarrow.parquet as pq

from pilot.data import audit_exact_duplicates, near_duplicate_candidates, verify_source, write_csv

CATEGORY = "biology"
BATCH_SIZE = 90
OUT = ROOT.parent.parent / "outputs/rq1-rq2-workplan/replication-prep/biology-screening"


def normalize(row, revision):
    """The structural checks of pilot.data.normalize_item, for one biology row."""
    qid, question, options = row.get("question_id"), row.get("question"), row.get("options")
    if type(qid) is not int or qid < 0:
        raise ValueError("question_id must be a nonnegative integer")
    if not isinstance(question, str) or not question.strip():
        raise ValueError("question must be nonempty text")
    if not isinstance(options, list) or not 2 <= len(options) <= 26:
        raise ValueError("Expected between 2 and 26 options")
    if any(not isinstance(o, str) or not o.strip() for o in options):
        raise ValueError("Every option must be nonempty text")
    labels = list(string.ascii_uppercase[:len(options)])
    gold = row.get("answer_index")
    if type(gold) is not int or not 0 <= gold < len(options):
        raise ValueError("answer_index is outside the actual options")
    if row.get("answer") != labels[gold]:
        raise ValueError("answer does not match answer_index; do not silently repair")
    content = {"question": question.strip(), "options": [o.strip() for o in options]}
    encoded = json.dumps(content, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return {"item_id": f"{revision}:test:{qid}", "source_question_id": qid, "source_split": "test",
            "dataset_revision": revision, "question": question, "options": list(options), "labels": labels,
            "gold_index": gold, "gold_label": labels[gold], "category": row["category"],
            "source_name": row.get("src"), "content_hash": hashlib.sha256(encoded).hexdigest(),
            "duplicate_group": None}


if __name__ == "__main__":
    revision = json.loads((ROOT / "configs/source.json").read_text())["dataset_revision"]
    snapshot = ROOT / "archive/data" / revision
    manifest = verify_source(snapshot)                       # Raises on any checksum mismatch.
    rows = pq.read_table(snapshot / "source/data/test-00000-of-00001.parquet").to_pylist()
    bio = sorted((r for r in rows if r.get("category") == CATEGORY), key=lambda r: r["question_id"])
    items, issues = [], []
    for row in bio:
        try:
            items.append(normalize(row, revision))
        except ValueError as error:
            issues.append({"source_question_id": row.get("question_id"), "reason": str(error)})
    audit = audit_exact_duplicates(items)
    pairs = near_duplicate_candidates(items)
    stripped_repeat = [it["source_question_id"] for it in items
                       if len({o.strip() for o in it["options"]}) != len(it["options"])]
    outer_space = [it["source_question_id"] for it in items if any(o != o.strip() for o in it["options"])]
    placeholder = [it["source_question_id"] for it in items
                   if any(o.strip().lower() in ("nan", "n/a", "none", "") for o in it["options"])]

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "batches").mkdir(exist_ok=True)
    inventory = {
        "dataset_repo": manifest["dataset_repo"], "dataset_revision": revision, "source_split": "test",
        "source_file_sha256": manifest["files"]["data/test-00000-of-00001.parquet"]["sha256"],
        "source_rows": len(rows), "category": CATEGORY, "category_rows": len(bio),
        "normalized_rows": len(items), "normalization_issues": issues,
        "option_counts": dict(sorted(Counter(len(it["options"]) for it in items).items())),
        "sources": dict(Counter(it["source_name"] for it in items).most_common()),
        "question_id_range": [bio[0]["question_id"], bio[-1]["question_id"]],
        "exact_duplicates": {k: v for k, v in audit["duplicate_of"].items()},
        "conflicting_duplicate_keys": sorted(audit["conflicts"]),
        "near_duplicate_candidate_pairs": len(pairs),
        "rows_with_repeated_option_text": stripped_repeat,
        "rows_with_outer_whitespace_in_an_option": outer_space,
        "rows_with_placeholder_like_option": placeholder,
    }
    (OUT / "inventory.json").write_text(json.dumps(inventory, indent=1) + "\n", encoding="utf-8")
    with (OUT / "items.jsonl").open("w", encoding="utf-8") as handle:
        for it in items:
            handle.write(json.dumps(it, ensure_ascii=False, sort_keys=True) + "\n")
    candidates = OUT / "near_duplicate_candidates.csv"
    candidates.unlink(missing_ok=True)                        # A draft, regenerated on every run.
    if pairs:
        write_csv(pairs, candidates, pairs[0].keys())
    for k in range(0, len(items), BATCH_SIZE):
        batch = [{"question_id": it["source_question_id"], "source": it["source_name"],
                  "question": it["question"],
                  "options": [f"{label}) {option}" for label, option in zip(it["labels"], it["options"])],
                  "gold_label": it["gold_label"]} for it in items[k:k + BATCH_SIZE]]
        (OUT / "batches" / f"batch-{k // BATCH_SIZE + 1:02d}.json").write_text(
            json.dumps(batch, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in inventory.items() if k not in ("exact_duplicates",)}, indent=1))
    print("exact duplicates:", len(audit["duplicate_of"]), "| batches:", -(-len(items) // BATCH_SIZE))
