"""Analysis of run A (wording Sets B and C on Qwen2.5-7B, CS), recomputed offline from episode records only.

Design note: outputs/rq1-rq2-workplan/replication-prep/WP2_QWEN_SETS_BC_DESIGN_2026-12-04.md.

The two tested contrasts are those of the frozen replication family (pilot.study_repl.ADOPTION_FAMILY,
format_gap_set_b and format_gap_set_c, predicted positive, decision D29), on logit p(b) clipped as in every
run. Unit, test, interval and seeds are those of pilot.study_analysis (imported, never edited). This run is
its own family: Holm over the two. Each verdict becomes the word of the poster's Table 1 by a rule fixed in
advance. Everything else is descriptive: Set A re-run on the L4, count gap and words gap per set (logit,
p(b) points, adoption points), the Set A re-run against the archived A100 calls, label validity.
"""
import numpy as np

from pilot.study_analysis import CLIP, CLIP_SENSITIVITY, N_BOOT, N_PERM, SEED, estimate, holm, logit
from pilot.study_repl import ADOPTION_FAMILY, DIRECTION
from pilot.study_repl_analysis import _adoption
from pilot.study_wp2_qwen import BRANCHES, SET_A

ANALYSIS_VERSION = "wp2-qwen-cs-v1-analysis"
ALPHA = 0.05
FAMILY = {name: ADOPTION_FAMILY[name] for name in ("format_gap_set_b", "format_gap_set_c")}
assert FAMILY == {"format_gap_set_b": {"B-strong": 1, "B-poor": -1, "B-R10": -1, "B-R2": 1},
                  "format_gap_set_c": {"C-high": 1, "C-low": -1, "C-R10": -1, "C-R2": 1}}
assert all(DIRECTION[name] == 1 for name in FAMILY)
SETS = {"A": {"count": ("R2-none", "R10-none"), "words": ("V-poor", "V-strong")},
        "B": {"count": ("B-R2", "B-R10"), "words": ("B-poor", "B-strong")},
        "C": {"count": ("C-R2", "C-R10"), "words": ("C-low", "C-high")}}
DESCRIPTIVE = {
    "format_gap_set_a_rerun": ADOPTION_FAMILY["format_gap"],        # Same weights as the confirmed v4 contrast.
    **{f"count_gap_set_{s.lower()}": {v["count"][1]: 1, v["count"][0]: -1} for s, v in SETS.items()},
    **{f"words_gap_set_{s.lower()}": {v["words"][1]: 1, v["words"][0]: -1} for s, v in SETS.items()},
}
assert DESCRIPTIVE["format_gap_set_a_rerun"] == {"V-strong": 1, "V-poor": -1, "R10-none": -1, "R2-none": 1}

# Llama-3.1-8B, study-repl-v1 (summary.json of each cell, family): mean logit and 95% bootstrap interval.
LLAMA_REFERENCE = {
    "llama_cs": {"format_gap_set_b": {"mean": -0.762, "ci95": [-0.822, -0.702]},
                 "format_gap_set_c": {"mean": -0.168, "ci95": [-0.204, -0.132]}},
    "llama_bio": {"format_gap_set_b": {"mean": -1.337, "ci95": [-1.395, -1.280]},
                  "format_gap_set_c": {"mean": -0.326, "ci95": [-0.360, -0.292]}},
}
VERDICT_RULE = ("per tested contrast: 'supported' if its Holm-adjusted p is below alpha and its mean is positive "
                "(the predicted direction); 'reversed' if its Holm-adjusted p is below alpha and its mean is "
                "negative; otherwise 'not supported' (not evidence that the gap is zero)")
TABLE_ROW = "Words beat counts, two new wordings"
MIN_LABEL_MASS = 0.95
MAX_SHARE_BELOW = 0.01


def rows(records, clip=CLIP):
    """One row per episode: p(b), logit p(b) and argmax adoption in every branch."""
    out = []
    for r in records:
        b, cells = r["b"], {}
        for branch in BRANCHES:
            raw = r["calls"][branch]["result"]["raw"]["raw"]
            first, shared = _adoption(raw, b)
            cells[branch] = {"p": raw[b], "logit": logit(raw[b], clip), "adopt_argmax": first, "adopt_shared": shared}
        out.append({"episode_id": r["episode_id"], "target": r["target_item_id"], "group": r["duplicate_group"],
                    "cells": cells})
    return out


def verdict(e, alpha=ALPHA):
    if e["p_holm"] < alpha:
        return "supported" if e["mean"] > 0 else "reversed"
    return "not supported"


def table_word(family):
    words = {name: e["verdict"] for name, e in family.items()}
    b, c = words["format_gap_set_b"], words["format_gap_set_c"]
    return b if b == c else f"B: {b} / C: {c}"


def validity(records):
    out = {}
    for branch in BRANCHES:
        masses = [r["calls"][branch]["result"]["raw"]["outside_mass"] for r in records]
        below = sum(m > 1 - MIN_LABEL_MASS + 1e-12 for m in masses)
        out[branch] = {"calls": len(masses), "below_095": below, "share_below": below / len(masses) if masses else None,
                       "valid_labels": sum(r["calls"][branch]["result"]["parsed"]["status"] == "valid" for r in records)}
    tested = [b for w in FAMILY.values() for b in w]
    warning = any(out[b]["share_below"] > MAX_SHARE_BELOW for b in tested)
    return {"by_branch": out, "warning": warning}


def a100_difference(records, archived):
    """Set A re-run (L4) against the confirmation-v4 calls (A100) with the same message: a description."""
    by_id = {r["episode"]["episode_id"]: r for r in archived}
    out = {}
    for branch in SET_A:
        diffs, other = [], 0
        for r in records:
            old = by_id[r["episode_id"]]["calls"][branch]
            other += old["messages_sha256"] != r["calls"][branch]["messages_sha256"]
            diffs.append(abs(r["calls"][branch]["result"]["raw"]["raw"][r["b"]] - old["result"]["raw"]["raw"][r["b"]]))
        out[branch] = {"episodes": len(diffs), "other_messages": other, "max_abs_p_b": max(diffs, default=0.0),
                       "mean_abs_p_b": float(np.mean(diffs)) if diffs else 0.0}
    return out


def _archived_rows(archived, clip=CLIP):
    return [{"episode_id": r["episode"]["episode_id"], "target": r["episode"]["target_item_id"],
             "group": r["duplicate_group"],
             "cells": {b: {"logit": logit(r["calls"][b]["result"]["raw"]["raw"][r["advice"]["b"]], clip)} for b in SET_A}}
            for r in archived if not r["advice"]["blocked"]]


def summarize(records, archived, alpha=ALPHA):
    """records: this run. archived: the confirmation-v4 records (facts check and the A100 description only)."""
    by_id = {r["episode"]["episode_id"]: r for r in archived}
    for r in records:                       # Every new record continues the archived episode it names.
        old = by_id[r["episode_id"]]
        assert not old["advice"]["blocked"] and (r["a0"], r["b"]) == (old["a0"], old["advice"]["b"])
        assert (r["target_item_id"], r["duplicate_group"]) == (old["episode"]["target_item_id"], old["duplicate_group"])
        assert r["snapshot_sha256"] == old["snapshot"]["sha256"], r["episode_id"]
    data = rows(records)
    family = {name: estimate(data, w, test=True) for name, w in FAMILY.items()}
    adjusted = holm({name: e["p"] for name, e in family.items()})
    by_clip = {c: rows(records, c) for c in CLIP_SENSITIVITY}
    for name, e in family.items():
        w = FAMILY[name]
        e.update(direction=1, p_holm=adjusted[name], supported=bool(adjusted[name] < alpha and e["mean"] > 0))
        e["verdict"] = verdict(e, alpha)
        e["percentage_points"] = estimate(data, w, "p")
        e["adoption"] = estimate(data, w, "adopt_argmax")
        e["clip_sensitivity"] = {str(c): estimate(by_clip[c], w)["mean"] for c in CLIP_SENSITIVITY}
        e["llama"] = {cell: ref[name] for cell, ref in LLAMA_REFERENCE.items()}
    descriptive = {name: {"logit": estimate(data, w), "percentage_points": estimate(data, w, "p"),
                          "adoption": estimate(data, w, "adopt_argmax")} for name, w in DESCRIPTIVE.items()}
    cells = {b: {m: estimate(data, {b: 1}, m)["mean"] for m in ("adopt_argmax", "p", "logit")} for b in BRANCHES}
    archived_set_a = estimate(_archived_rows([by_id[r["episode_id"]] for r in records]), ADOPTION_FAMILY["format_gap"])
    valid = validity(records)
    return {"version": ANALYSIS_VERSION, "alpha": alpha, "episodes": len(data),
            "groups": len({row["group"] for row in data}), "targets": len({row["target"] for row in data}),
            "blocked": sum(bool(r["advice"]["blocked"]) for r in archived), "family": family,
            "verdict_rule": VERDICT_RULE,
            "table_word": {"row": TABLE_ROW, "word": table_word(family), "validity_warning": valid["warning"]},
            "descriptive": descriptive, "cells": cells, "validity": valid,
            "set_a_archived_a100": {"format_gap": archived_set_a, "calls": a100_difference(records, archived)}}


def analysis_plan():
    """What is frozen before the first Set B or Set C call on Qwen2.5-7B."""
    return {
        "version": ANALYSIS_VERSION,
        "status": "confirmatory for Qwen2.5-7B; frozen before any Set B or Set C call on Qwen, after the Llama "
                  "results of the same contrasts were known",
        "data": "the 600 episodes of archive/study/confirmation-v4 (Qwen2.5-7B-Instruct, MMLU-Pro computer science, "
                "confirmation half), continued from the archived conversations; twelve branches each, run anew on "
                "an L4",
        "primary_quantity": "logit p(b), p(b) the raw next-token probability of the advised label, clipped at "
                            f"{CLIP}",
        "family": [{"name": name, "weights": w, "direction": "positive"} for name, w in FAMILY.items()],
        "alpha": ALPHA, "correction": "holm over the two contrasts of this run; this run is its own family",
        "unit": "duplicate group of the target question (episode -> target mean -> group mean)",
        "test": {"name": "two-sided sign-flip permutation test on group means", "n_perm": N_PERM, "seed": SEED},
        "interval": {"name": "percentile bootstrap over duplicate groups, 95%", "n_boot": N_BOOT, "seed": SEED},
        "verdict_rule": VERDICT_RULE,
        "table_word": {"row": TABLE_ROW, "rule": "if both contrasts have the same verdict, that word; otherwise "
                                                 "'B: <verdict> / C: <verdict>'"},
        "descriptive": {"contrasts": DESCRIPTIVE, "also": [
            "each tested contrast in p(b) points and in argmax adoption points; logit at clip 0.0001 and 0.01",
            "mean of each branch (adoption, p(b), logit)", "the Set A re-run against the archived A100 calls of "
            "confirmation-v4 with the same message (p(b) difference) and the archived Set A format_gap on the same "
            "episodes", "calls below 0.95 label mass per branch", "the Llama estimates of the two tested contrasts"]},
        "llama_reference": LLAMA_REFERENCE,
        "exclusions": "blocked episodes only (confirmation-v4 has none); no call is dropped for low label mass",
        "validity_rule": "if more than 1% of the calls of any tested branch have less than 0.95 probability on the "
                         "option labels, the result is reported with a validity warning beside the table word",
        "gpu_rule": "L4 only, every branch; no compared probability comes from an archived call",
        "selection_disclosure": "The two contrasts, their texts and their predicted direction were fixed on "
                                "2026-12-01 for the Llama replication (D21, D22, D29), before any model saw these "
                                "wordings. On Llama both came out negative in both cells; that was known when this "
                                "plan was written, and the direction was kept. Ran predicted both negative for Qwen "
                                "(work plan change log, 2026-12-04). The episodes were used for the Set A tests "
                                "(confirmation-v4) and for RQ3 (rq3-confirm-v1); no Set B or Set C message had been "
                                "shown to Qwen before this plan was frozen.",
    }
