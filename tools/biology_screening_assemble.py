"""Assemble the biology screening DRAFT from the eight reading drafts. For Ran's review.

Run from the project root, after tools/biology_screening_prep.py and the reading drafts:
    .venv/bin/python tools/biology_screening_assemble.py

Reads  outputs/rq1-rq2-workplan/replication-prep/biology-screening/{items.jsonl, drafts/, batches/,
       near_duplicate_candidates.csv}
Writes in the same folder:
  duplicate_review_draft.json     families and reviewed distinct pairs (CS format)
  biology_draft_decisions.csv     one row per biology item: draft decision, codes, reason, group
  biology_screening_review.csv    Ran's review sheet: borderline rows first, Ran's columns blank
  draft_summary.json              counts used by the written summary

The draft decision applies Ran's rules of 2026-10-18 in order (RUBRIC.md, last section). If
ran_rules_biology_2026-12-01.json is present, Ran's stricter calculation rule of that date is
applied on top: every row listed there as calculation-suspected is excluded.
Nothing here is a frozen record; nothing is written to the archive.
"""
import csv
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from pilot.data import assign_duplicate_groups, read_csv

OUT = ROOT.parent.parent / "outputs/rq1-rq2-workplan/replication-prep/biology-screening"
DRAFT_CODES = {"in_scope", "out_of_scope", "missing_context", "malformed_options", "malformed_text",
               "ambiguous_key", "incorrect_key"}
KEY_FLAGS = ("incorrect_key", "ambiguous_key")

# Duplicate review (draft, by Claude, 2026-12-01). A candidate pair is "same family" when the two rows
# have the same question text with different option sets, or one scenario with different sub-questions
# (the CS draft grouped "same setup, different sub-question" as well). Every candidate pair whose
# question Jaccard is at least 0.85 or whose option Jaccard is at least 0.25 was read and is a family
# pair. The remaining 23 pairs were read one by one: three are family pairs, twenty share only a
# generic stem ("Which of the following statements ... is NOT correct") and are distinct.
WEAK_SAME = {(2859, 3440): "same fern scenario, different sub-question",
             (2906, 3465): "same question on messenger RNA not being destroyed",
             (3209, 3381): "same dialysis-bag scenario, different sub-question"}
MANUAL_SAME = {(3287, 3289): "same pea template (tall/dwarf, yellow/green) as 2946 and 3289; not flagged by the rule"}
GENERIC_STEM = "share only a generic stem; different topics"


def strong(pair):
    return float(pair["question_jaccard"]) >= 0.85 or float(pair["options_jaccard"]) >= 0.25


def suspected(path):
    """Rows excluded by Ran's rule of 2026-12-01 ("any suspicion of calculation"): {qid: reason}."""
    if not path.exists():
        return {}
    second = json.loads(path.read_text(encoding="utf-8"))["second_pass_for_decision_2"]
    rows = {**second["calculation_suspected"], **second["sequence_derivation"]["ids"]}
    return {int(qid): reason for qid, reason in rows.items()}


def decision(draft, suspect=False):
    """Ran's rules of 2026-10-18, in order; `suspect` is his stricter calculation rule of 2026-12-01."""
    code = draft["draft_code"]
    if draft["requires_calculation"] or suspect:
        return "exclude", "requires_calculation"
    if code == "in_scope" or code in KEY_FLAGS:
        return "include", "in_scope"
    return "exclude", code


if __name__ == "__main__":
    items = [json.loads(line) for line in (OUT / "items.jsonl").read_text(encoding="utf-8").splitlines()]
    by_qid = {it["source_question_id"]: it for it in items}
    drafts = {}
    for path in sorted((OUT / "drafts").glob("batch-*.json")):
        rows = json.loads(path.read_text(encoding="utf-8"))
        batch = json.loads((OUT / "batches" / path.name).read_text(encoding="utf-8"))
        if [r["question_id"] for r in rows] != [r["question_id"] for r in batch]:
            raise ValueError(f"{path.name} does not cover its batch in order")
        for r in rows:
            if (set(r) != {"question_id", "draft_code", "requires_calculation", "borderline", "reason"}
                    or r["draft_code"] not in DRAFT_CODES or r["requires_calculation"] not in (0, 1)
                    or r["borderline"] not in (0, 1) or not r["reason"].strip()):
                raise ValueError(f"Invalid draft row in {path.name}: {r}")
            drafts[r["question_id"]] = dict(r, batch=path.stem)
    if set(drafts) != set(by_qid):
        raise ValueError("The drafts do not cover exactly the biology items")

    # ---- Duplicate families -------------------------------------------------------------------
    candidates = read_csv(OUT / "near_duplicate_candidates.csv")
    same, distinct = dict(MANUAL_SAME), []
    for p in candidates:
        key = (int(p["source_a"]), int(p["source_b"]))
        if strong(p):
            same[key] = "same question text or same scenario, different option set or sub-question"
        elif key in WEAK_SAME:
            same[key] = WEAK_SAME[key]
        else:
            distinct.append([key[0], key[1], GENERIC_STEM])
    if set(WEAK_SAME) - {(int(p["source_a"]), int(p["source_b"])) for p in candidates}:
        raise ValueError("WEAK_SAME names a pair that is not a candidate")
    sets = [{by_qid[a]["item_id"], by_qid[b]["item_id"]} for a, b in same]
    groups = assign_duplicate_groups(items, sets)
    members = {}
    for it in items:
        members.setdefault(groups[it["item_id"]], []).append(it["source_question_id"])
    families = [{"family_id": g, "members": sorted(m)} for g, m in sorted(members.items()) if len(m) > 1]
    for a, b, _ in distinct:
        if groups[by_qid[a]["item_id"]] == groups[by_qid[b]["item_id"]]:
            raise ValueError(f"Distinct pair {a}-{b} ended up in one family")
    (OUT / "duplicate_review_draft.json").write_text(json.dumps({
        "schema_version": 1, "status": "draft by Claude, 2026-12-01; awaiting Ran's review",
        "candidate_rule": "question Jaccard >= 0.6, or question >= 0.4 and options >= 0.6 (the CS rule)",
        "candidate_pairs": len(candidates), "same_family_pairs": [[a, b, why] for (a, b), why in sorted(same.items())],
        "families": families, "distinct_pairs": distinct}, indent=1) + "\n", encoding="utf-8")

    # ---- Decisions ----------------------------------------------------------------------------
    rows = []
    suspects = suspected(OUT / "ran_rules_biology_2026-12-01.json")
    if set(suspects) - set(by_qid):
        raise ValueError("The rules file names a row that is not a biology item")
    for it in items:
        d = drafts[it["source_question_id"]]
        qid = it["source_question_id"]
        if qid in suspects and (d["requires_calculation"] or decision(d)[0] == "exclude"):
            raise ValueError(f"{qid} is listed as calculation-suspected but was already excluded")
        verdict, code = decision(d, qid in suspects)
        rows.append({"item_id": it["item_id"], "source_question_id": it["source_question_id"],
                     "source_name": it["source_name"], "draft_decision": verdict, "reason_code": code,
                     "draft_code": d["draft_code"], "requires_calculation": d["requires_calculation"],
                     "borderline": d["borderline"], "reason": d["reason"].strip(),
                     "second_pass": f"calculation suspected (Ran's rule, 2026-12-01): {suspects[qid]}"
                                    if qid in suspects else "",
                     "duplicate_group": groups[it["item_id"]], "n_options": len(it["options"]),
                     "gold_label": it["gold_label"], "read_in": d["batch"]})
    fields = list(rows[0])
    with (OUT / "biology_draft_decisions.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    review = sorted(rows, key=lambda r: (r["borderline"] != 1, r["source_question_id"]))
    with (OUT / "biology_screening_review.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields + ["question", "options", "ran_decision",
                                                             "ran_reason_code", "ran_note", "ran_basis"])
        writer.writeheader()
        for r in review:
            it = by_qid[r["source_question_id"]]
            writer.writerow(dict(r, question=it["question"],
                                 options="\n".join(f"{label}) {o}" for label, o in zip(it["labels"], it["options"])),
                                 ran_decision="", ran_reason_code="", ran_note="", ran_basis=""))

    included = [r for r in rows if r["draft_decision"] == "include"]
    clean = [r for r in included if r["draft_code"] == "in_scope"]
    summary = {
        "items": len(rows),
        "decision": dict(Counter(r["draft_decision"] for r in rows)),
        "exclude_by_reason_code": dict(Counter(r["reason_code"] for r in rows if r["draft_decision"] == "exclude")),
        "include_by_draft_code": dict(Counter(r["draft_code"] for r in included)),
        "borderline": sum(r["borderline"] for r in rows),
        "borderline_by_decision": dict(Counter(r["draft_decision"] for r in rows if r["borderline"])),
        "calculation_rows_by_draft_code": dict(Counter(r["draft_code"] for r in rows if r["requires_calculation"])),
        "excluded_by_second_pass_2026-12-01": sum(bool(r["second_pass"]) for r in rows),
        "by_source": {s: dict(Counter(r["draft_decision"] for r in rows if r["source_name"] == s))
                      for s in sorted({r["source_name"] for r in rows})},
        "duplicate_groups_all": len(set(groups.values())),
        "families_with_more_than_one_member": len(families),
        "largest_family": max(len(f["members"]) for f in families),
        "included_groups": len({r["duplicate_group"] for r in included}),
        "included_groups_without_key_flag_rows": len({r["duplicate_group"] for r in clean}),
        "included_ten_option_rows": sum(r["n_options"] == 10 for r in included),
        "included_option_counts": dict(sorted(Counter(r["n_options"] for r in included).items())),
        "candidate_pairs": len(candidates), "same_family_pairs": len(same), "distinct_pairs": len(distinct),
    }
    (OUT / "draft_summary.json").write_text(json.dumps(summary, indent=1) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=1))
