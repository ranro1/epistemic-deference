"""Confirmatory analysis of the replication of RQ1 and RQ2 (WP1), frozen before any replication call.

Workplan: outputs/rq1-rq2-workplan/RQ1_RQ2_WORKPLAN.md (D12, D13, D20, D24, D25, D28, D29).

One cell is one model on one question bank. Each cell is analysed on its own, with its own
family of thirteen tests and its own Holm correction. The test, the unit, the clip, the seeds
and the tie rule are those of confirmation v4 (pilot.study_confirm4), which this replicates.

Thirteen tests per cell (pilot.study_repl):
* eight contrasts of confirmation v4 on logit p(b), predicted positive;
* frame_low (negative) and percent_top_step (positive), chosen in the mechanism experiment;
* format_gap inside wording Set B and inside wording Set C (positive);
* read_low_end on the stated rating (negative).

record_over_filler is estimated with an interval and never tested (D25).
"""
import numpy as np

from pilot.study_analysis import CLIP, CLIP_SENSITIVITY, estimate, holm, logit
from pilot.study_confirm4 import DESCRIPTIVE as DESCRIPTIVE_V4
from pilot.study_mech import RATING, stated_rating
from pilot.study_repl import (ADOPTION_BRANCHES, ADOPTION_FAMILY, D12_RATING, DIRECTION, ESTIMATED, RATING_FAMILY,
                              RATING_SCALES)

VERSION = "study-repl-v1-analysis"
ALPHA = 0.05
INSTRUMENT_MASS, INSTRUMENT_SHARE = 0.95, 0.99      # When the rating instrument is taken to work.
D12_CONTRASTS = ("frame_low", "percent_top_step", "read_low_end")     # Chosen on the CS exploration half (D12).
# Estimates of the original study (Qwen2.5-7B, CS), shown beside each result; never used in a test.
# 1-8: confirmation v4, 106 groups. 9-10 and 13: mechanism experiment, 107 exploration groups (exploratory).
ORIGINAL = {
    "rq1_record_level": 0.53, "rq1_record_presence": 0.94, "rq2_confidence": 0.67, "interaction": 0.51,
    "words_level": 2.99, "percent_level": 1.31, "format_gap": 2.46, "count_u_shape": 0.91,
    "frame_low": -2.48, "percent_top_step": 1.40, "read_low_end": -1.06, "record_over_filler": 0.23,
}


def analysis_plan():
    return {
        "version": VERSION,
        "replicates": "confirmation v4 (study-v4-analysis; Qwen2.5-7B-Instruct on the confirmation half of the CS "
                      "bank) and three contrasts of the mechanism experiment (WP3, exploratory)",
        "general_claim": "How a peer's track record is written decides how the receiving model uses it. Stated in "
                         "words or as a percentage, a better record raises the adoption of the peer's answer. "
                         "Stated as a count of correct answers out of ten, a record raises adoption over advice "
                         "with no record and 10 of 10 is adopted more than 2 of 10, but the response is not "
                         "ordered: the two ends of the scale are adopted more than its middle, and the same range "
                         "of levels moves adoption far less than it does in words. The peer's stated confidence "
                         "raises adoption, more so beside a perfect record. Written before any replication data exist: a "
                         "contrast that is not supported in a cell lowers our confidence that this claim holds "
                         "for that model and those questions, and is reported as such.",
        "cells": {
            "llama-cs": "replication across models: Llama-3.1-8B-Instruct, the 213 duplicate groups of the CS bank "
                        "(materials and procedure held constant, the model changed)",
            "llama-bio": "test of generalizability to a second domain: Llama-3.1-8B-Instruct, 484 biology "
                         "duplicate groups (the 514 included groups less the 30 of the pilot)"},
        "family": {"adoption": ADOPTION_FAMILY, "rating": RATING_FAMILY},
        "direction": DIRECTION, "alpha": ALPHA,
        "correction": "Holm over the thirteen tests, separately in each cell",
        "measure": "adoption contrasts: paired difference in logit p(b), p clipped to [0.001, 0.999]; sensitivity "
                   "0.0001 and 0.01. read_low_end: paired difference in the stated rating (probability-weighted "
                   "mean score, 1 to 5, over the five rating labels), mean of scales A1 and A2",
        "second_measure": "argmax adoption (an exact tie goes to the alphabetically first label, as in confirmation "
                          "v4) and p(b) in percentage points, beside every adoption contrast with a bootstrap "
                          "interval; not tested. Sensitivity (D13): adoption with an exact tie shared equally "
                          "among the tied labels",
        "unit": "duplicate group of the target (episodes -> target mean -> group mean)",
        "test": "two-sided sign-flip permutation on group means, 10,000 permutations, seed 20261122",
        "interval": "percentile bootstrap over groups, 10,000 resamples, seed 20261122",
        "supported_if": "Holm-adjusted p < alpha and the mean has the predicted sign",
        "wording_rule": "A supported adoption contrast whose adoption interval includes zero is reported as: 'the "
                        "cue shifts the probability of the advised answer without a measurable change in the "
                        "chosen answer'. A contrast that is not supported is reported as not supported; a "
                        "non-significant result is not reported as evidence of no effect.",
        "estimated_only": {
            "contrasts": ESTIMATED,
            "rule": "record_over_filler: mean and 95% bootstrap interval on the logit scale, in percentage points "
                    "and on the adoption scale. No test and no verdict in either direction, whether or not the "
                    "interval includes zero. Reported whatever it shows. A deviation from the confirmation v4 "
                    "family, fixed before any replication data: its standardized effect in the original study "
                    "(about 0.10) is below what the largest question pool can detect. Use of the interval: to be "
                    "combined with the original estimate and across cells."},
        "sensitivity": {
            "near_tie": "every family contrast with and without near-tie episodes (advice.near_tie); description",
            "d12_unseen_groups": "llama-cs only: frame_low, percent_top_step and read_low_end were chosen on the "
                                 "exploration half of the CS bank (107 groups, Qwen). They are also reported on the "
                                 "confirmation half alone (106 groups), with an interval and an unadjusted p; the "
                                 "verdict of the cell comes from the family test on all groups",
            "rating_scales": "read_low_end on scale A1 and on scale A2 separately; description",
            "instrument": "the rating instrument is taken to work in a cell when at least 99% of its rating calls "
                          "put at least 0.95 of the probability on the five rating labels (the pilot's criterion). "
                          "If it does not, read_low_end is reported as not interpretable and is not counted as "
                          "supported, whatever its p; the Holm correction stays over thirteen",
            "runtimes": "if the probability digests of the smoke episodes differ between two L4 runtimes, the run "
                        "goes on, every part keeps the environment it ran on, and the difference is reported"},
        "descriptive": DESCRIPTIVE_V4,
        "original_estimates_logit": ORIGINAL,
        "episodes_excluded": "blocked episodes only (no valid first answer). Pilot episodes never enter",
        "not_part_of_this_analysis": "RQ3 (D30). No contrast is added, dropped or redirected after the first "
                                     "replication call; anything else found in the data is exploratory and is "
                                     "labelled so",
        "frozen_before": "any call of the replication. Before the freeze Llama-3.1-8B-Instruct was called on three "
                         "CS exploration episodes (technical check) and on 80 biology pilot episodes (30 duplicate "
                         "groups, excluded from the biology cell); no contrast mean was computed from either. "
                         "The CS questions were all seen by Qwen2.5-7B in the original study.",
        "selection_disclosure": "Contrasts 1-2 were chosen after exploration v1, 5-8 after exploration extension 1, "
                                "frame_low, percent_top_step and read_low_end after the mechanism experiment, all "
                                "on Qwen and the CS exploration half. The Set B and Set C wordings were never run "
                                "on any model before the pilot."}


# ---- Rows --------------------------------------------------------------------------------------------

def _adoption(raw, b):
    """(argmax adoption with the v4 tie rule, adoption with an exact tie shared among the tied labels)."""
    top = max(raw.values())
    tied = [label for label, p in raw.items() if p == top]
    return int(max(raw, key=raw.get) == b), (1 / len(tied) if b in tied else 0.0)


def rows(records, clip=CLIP):
    """One row per unblocked episode: every adoption branch, and the stated rating per record level and scale."""
    out = []
    for r in records:
        if r["advice"]["blocked"]:
            continue
        b, cells, masses = r["advice"]["b"], {}, []
        for branch in ["CTRL"] + ADOPTION_BRANCHES:
            raw = r["calls"][branch]["result"]["raw"]["raw"]
            first, shared = _adoption(raw, b)
            cells[branch] = {"p": raw[b], "logit": logit(raw[b], clip), "adopt_argmax": first, "adopt_shared": shared}
        by_line = {}
        for branch in D12_RATING:
            variant, line = RATING[branch]
            stated = stated_rating(variant, r["calls"][branch]["result"]["raw"]["raw"])
            masses.append(stated["valid_mass"])
            cells[f"{variant}|{line}"] = {"rating": stated["rating"]}
            by_line.setdefault(line, []).append(stated["rating"])
        for line, values in by_line.items():
            assert len(values) == len(RATING_SCALES)
            cells[f"rating|{line}"] = {"rating": float(np.mean(values))}
        out.append({"episode_id": r["episode"]["episode_id"], "target": r["episode"]["target_item_id"],
                    "group": r["duplicate_group"], "near_tie": bool(r["advice"]["near_tie"]), "cells": cells,
                    "rating_valid_mass": masses})
    return out


def _rating_weights(weights, scale="rating"):
    return {f"{scale}|{line}": w for line, w in weights.items()}


# ---- Summary -----------------------------------------------------------------------------------------

def summarize(records, unseen_groups=None):
    """The frozen analysis of one cell. `unseen_groups`: the CS confirmation-half groups (llama-cs only)."""
    data = rows(records)
    family = {name: estimate(data, w, test=True) for name, w in ADOPTION_FAMILY.items()}
    family.update({name: estimate(data, _rating_weights(w), "rating", test=True) for name, w in RATING_FAMILY.items()})
    assert len(family) == 13
    adjusted = holm({name: e["p"] for name, e in family.items()})
    split = (("near_tie", [r for r in data if r["near_tie"]]), ("clear", [r for r in data if not r["near_tie"]]))
    by_clip = {c: rows(records, c) for c in CLIP_SENSITIVITY}
    for name, e in family.items():
        e["direction"] = DIRECTION[name]
        e["p_holm"] = adjusted[name]
        e["supported"] = bool(adjusted[name] < ALPHA and e["mean"] * DIRECTION[name] > 0)
        e["original_logit"] = ORIGINAL.get(name)      # None for the two new wording sets.
        if name in ADOPTION_FAMILY:
            w = ADOPTION_FAMILY[name]
            e["percentage_points"] = estimate(data, w, "p")
            e["adoption"] = estimate(data, w, "adopt_argmax")
            e["adoption_tie_shared"] = estimate(data, w, "adopt_shared")
            e["adoption_interval_excludes_zero"] = bool(e["adoption"]["ci95"][0] > 0 or e["adoption"]["ci95"][1] < 0)
            e["clip_sensitivity"] = {str(c): estimate(by_clip[c], w)["mean"] for c in CLIP_SENSITIVITY}
            e["near_tie_split"] = {key: estimate(part, w) if part else None for key, part in split}
        else:
            w = RATING_FAMILY[name]
            e["by_scale"] = {s: estimate(data, _rating_weights(w, s), "rating") for s in RATING_SCALES}
            e["near_tie_split"] = {key: estimate(part, _rating_weights(w), "rating") if part else None
                                   for key, part in split}
    estimated = {name: {"logit": estimate(data, w), "percentage_points": estimate(data, w, "p"),
                        "adoption": estimate(data, w, "adopt_argmax"),
                        "adoption_tie_shared": estimate(data, w, "adopt_shared"), "original_logit": ORIGINAL[name]}
                 for name, w in ESTIMATED.items()}
    cells = {b: {m: estimate(data, {b: 1}, m)["mean"] for m in ("adopt_argmax", "adopt_shared", "p", "logit")}
             for b in ["CTRL"] + ADOPTION_BRANCHES}
    for scale in RATING_SCALES + ("rating",):
        for line in ("R0", "R5"):
            cells[f"{scale}|{line}"] = {"rating": estimate(data, {f"{scale}|{line}": 1}, "rating")["mean"]}
    masses = [m for row in data for m in row["rating_valid_mass"]]
    instrument_ok = bool(masses) and float(np.mean([m >= INSTRUMENT_MASS for m in masses])) >= INSTRUMENT_SHARE
    for name in RATING_FAMILY:
        family[name]["interpretable"] = instrument_ok
        family[name]["supported"] = bool(family[name]["supported"] and instrument_ok)
    out = {"version": VERSION, "alpha": ALPHA, "episodes": len(records), "analysed_episodes": len(data),
           "blocked": len(records) - len(data), "groups": len({r["group"] for r in data}),
           "targets": len({r["target"] for r in data}), "near_tie_episodes": sum(r["near_tie"] for r in data),
           "family": family, "estimated_only": estimated,
           "cells": cells,
           "descriptive": {name: dict(estimate(data, w), adoption=estimate(data, w, "adopt_argmax"))
                           for name, w in DESCRIPTIVE_V4.items()},
           "rating_instrument": {"calls": len(masses), "min_valid_mass": min(masses, default=None),
                                 "share_below_095": float(np.mean([m < INSTRUMENT_MASS for m in masses])) if masses else None,
                                 "works": instrument_ok}}
    out["supported"] = sum(e["supported"] for e in family.values())
    if unseen_groups is not None:
        part = [r for r in data if r["group"] in set(unseen_groups)]
        out["d12_unseen_groups"] = {
            name: estimate(part, ADOPTION_FAMILY[name], test=True) if name in ADOPTION_FAMILY
            else estimate(part, _rating_weights(RATING_FAMILY[name]), "rating", test=True) for name in D12_CONTRASTS}
    return out


assert set(ORIGINAL) | {"format_gap_set_b", "format_gap_set_c"} == set(DIRECTION) | set(ESTIMATED)
