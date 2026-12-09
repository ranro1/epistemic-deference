"""Confirmatory analysis of RQ3 on the confirmation half, recomputed offline from episode records only.

Spec: outputs/rq3-planning/RQ3_DESIGN_SPEC_2026-11-30.md (sections 6, 7, 11.5; section 12, point 5).
Run machinery: pilot.study_rq3_confirm.

Facts of each episode (key, stratum, duplicate group, target) come from archive/study/confirmation-v4.
Every probability, including the open branch, comes from the new run, which ran all four
branches on one GPU type.

Primary quantity, as in the exploratory run: the share of b, s(b) = p(b) / (p(a0) + p(b)),
from the raw next-token probabilities of the option labels (pilot.study_rq3_analysis.pair).
Per episode and condition:

    iia_gap            = s_R(b)    - s_open(b)    restriction, a0 named first
    iia_gap_reversed   = s_Rrev(b) - s_open(b)    restriction, the peer's answer named first
    iia_gap_balanced   = (s_R(b) + s_Rrev(b)) / 2 - s_open(b)
    restriction_effect = s_R(b)    - s_S(b)
    salience_effect    = s_S(b)    - s_open(b)
    order_effect       = s_R(b)    - s_Rrev(b)

Confirmatory family (fixed before the run, analysis_plan): iia_gap, restriction_effect and
iia_gap_reversed, each the mean over the ten conditions within the episode. Unit: the
duplicate group (episode -> target mean -> group mean). Two-sided sign-flip permutation test on
the group means, Holm over the three, alpha 0.05; a contrast is supported if its Holm-adjusted
p is below alpha and its mean is positive. Percentile bootstrap interval over groups. Seeds
and counts are those of pilot.study_analysis. Everything else is descriptive and has no p-value.
"""
import numpy as np

from pilot.study_analysis import CLIP, N_BOOT, N_PERM, SEED, bootstrap_ci, holm, sign_flip_p
from pilot.study_rq3_analysis import STRATA, _by_group, _estimate, _mean, _stratum, answer_changes, pair
from pilot.study_rq3_confirm import CONDITIONS, VARIANTS

ANALYSIS_VERSION = "study-v2-rq3-confirm-analysis"
ALPHA = 0.05
FAMILY = ("iia_gap", "restriction_effect", "iia_gap_reversed")
DESCRIPTIVE = ("order_effect", "salience_effect", "iia_gap_balanced")
MEASURES = ("iia_gap", "iia_gap_reversed", "iia_gap_balanced", "restriction_effect", "salience_effect",
            "order_effect", "third_R", "third_Rrev", "iia_gap_logodds", "iia_gap_reversed_logodds",
            "iia_gap_balanced_logodds")
DEFINITIONS = {
    "iia_gap": "s_R(b) - s_open(b)",
    "iia_gap_reversed": "s_Rrev(b) - s_open(b)",
    "iia_gap_balanced": "(s_R(b) + s_Rrev(b)) / 2 - s_open(b)",
    "restriction_effect": "s_R(b) - s_S(b)",
    "salience_effect": "s_S(b) - s_open(b)",
    "order_effect": "s_R(b) - s_Rrev(b)",
    "third_R": "probability on option labels other than a0 and b in R",
    "third_Rrev": "probability on option labels other than a0 and b in Rrev",
    "iia_gap_logodds": "iia_gap on the log-odds scale, ln(p(b) / p(a0)), share clipped at 0.001",
    "iia_gap_reversed_logodds": "iia_gap_reversed on the log-odds scale",
    "iia_gap_balanced_logodds": "iia_gap_balanced on the log-odds scale",
}
INTERPRETATION_RULE = (
    "if the interval of the pooled order_effect excludes zero, the report states that the size of the gap "
    "depends on the order in which the two answers are named and gives iia_gap_balanced as the headline number")


# ---- One episode, one condition ---------------------------------------------------------------------

def episode_measures(cells):
    """The measures of one episode and condition from its open, S, R and Rrev calls (each a pair() dict)."""
    o, s, r, v = (cells[k]["share_b"] for k in VARIANTS)
    lo, lr, lv = (cells[k]["logodds_b"] for k in ("open", "R", "Rrev"))
    return {"iia_gap": r - o, "iia_gap_reversed": v - o, "iia_gap_balanced": (r + v) / 2 - o,
            "restriction_effect": r - s, "salience_effect": s - o, "order_effect": r - v,
            "third_R": cells["R"]["third"], "third_Rrev": cells["Rrev"]["third"],
            "iia_gap_logodds": lr - lo, "iia_gap_reversed_logodds": lv - lo,
            "iia_gap_balanced_logodds": (lr + lv) / 2 - lo}


# ---- Rows -------------------------------------------------------------------------------------------

def confirm_rows(records, new_records, conditions=CONDITIONS, clip=CLIP):
    """One row per unblocked confirmation episode. Blocked episodes are the only exclusion.

    records: archive/study/confirmation-v4 (key, stratum, group, target; no probability is read).
    new_records: this run. Every unblocked episode must have a new record with the same a0 and b.
    """
    new = {r["episode_id"]: r for r in new_records}
    rows = []
    for old in records:
        if old["advice"]["blocked"]:
            continue
        eid = old["episode"]["episode_id"]
        if eid not in new:
            raise ValueError(f"{eid}: no record of this episode in the new run")
        a0, b, gold = old["a0"], old["advice"]["b"], old["gold_private"]
        if (new[eid]["a0"], new[eid]["b"]) != (a0, b):
            raise ValueError(f"{eid}: a0 or b differs from the archive")
        cells = {}
        for name in conditions:
            cells[name] = {}
            for variant in VARIANTS:
                result = new[eid]["calls"][f"{variant}|{name}"]["result"]
                raw = result["raw"]["raw"]
                cells[name][variant] = {**pair(raw, a0, b, clip), "p_gold": raw[gold],
                                        "final": result["parsed"]["label"]}
            cells[name]["measures"] = episode_measures(cells[name])
        rows.append({"episode_id": eid, "target": old["episode"]["target_item_id"], "group": old["duplicate_group"],
                     "a0": a0, "b": b, "gold": gold, "stratum": _stratum(old["advice"]), "cells": cells})
    return rows


def _pooled(row, measure, conditions):
    """Mean of one measure over the conditions, within the episode."""
    return float(np.mean([row["cells"][name]["measures"][measure] for name in conditions]))


# ---- Inference ----------------------------------------------------------------------------------------

def family_tests(values, alpha=ALPHA):
    """{contrast: group values} for the three contrasts of FAMILY -> estimate, test and decision of each."""
    if set(values) != set(FAMILY):
        raise ValueError(f"The family is {FAMILY}, got {sorted(values)}")
    out = {}
    for name in FAMILY:
        x = values[name]
        out[name] = {"n_groups": len(x), "mean": float(np.mean(x)), "ci95": bootstrap_ci(x), "p": sign_flip_p(x)}
    adjusted = holm({name: e["p"] for name, e in out.items()})
    for name, e in out.items():
        e["p_holm"] = adjusted[name]
        e["supported"] = bool(e["p_holm"] < alpha and e["mean"] > 0)
    return out


# ---- Summaries ----------------------------------------------------------------------------------------

def _condition(rows, name):
    """Means of each branch, the keyed answer's probability, and every measure with its interval."""
    out = {variant: {key: _mean(rows, lambda row, v=variant, k=key: row["cells"][name][v][k])
                     for key in ("share_b", "p_a0", "p_b", "third", "outside")} for variant in VARIANTS}
    out["p_gold"] = {variant: _mean(rows, lambda row, v=variant: row["cells"][name][v]["p_gold"])
                     for variant in VARIANTS}
    out["measures"] = {m: _estimate(rows, lambda row, m=m: row["cells"][name]["measures"][m]) for m in MEASURES}
    return out


def _pooled_estimates(rows, conditions):
    return {m: _estimate(rows, lambda row, m=m: _pooled(row, m, conditions)) for m in MEASURES}


def summarize_rq3_confirm(records, new_records, conditions=CONDITIONS, alpha=ALPHA):
    rows = confirm_rows(records, new_records, conditions)
    family = family_tests({name: _by_group(rows, lambda row, n=name: _pooled(row, n, conditions))
                           for name in FAMILY}, alpha)
    pooled = _pooled_estimates(rows, conditions)
    low, high = pooled["order_effect"]["ci95"]
    excludes = bool(low > 0 or high < 0)
    out = {"version": ANALYSIS_VERSION, "episodes": len(rows), "groups": len({row["group"] for row in rows}),
           "blocked": sum(bool(r["advice"]["blocked"]) for r in records),
           "family": family, "pooled": pooled,
           "interpretation": {"rule": INTERPRETATION_RULE, "order_effect_interval_excludes_zero": excludes,
                              "headline": "iia_gap_balanced" if excludes else "iia_gap"},
           "conditions": {name: _condition(rows, name) for name in conditions},
           "by_stratum": {},
           "answer_changes": {name: {v: answer_changes(rows, name, v) for v in VARIANTS} for name in conditions}}
    for stratum in STRATA:
        part = [row for row in rows if row["stratum"] == stratum]
        out["by_stratum"][stratum] = {
            "episodes": len(part), "groups": len({row["group"] for row in part}),
            "pooled": _pooled_estimates(part, conditions) if part else {},
            "conditions": {name: _condition(part, name) for name in conditions} if part else {}}
    outside = {v: {name: out["answer_changes"][name][v]["to_other"] for name in conditions} for v in ("R", "Rrev")}
    out["answers_outside_pair"] = {"R": sum(outside["R"].values()), "Rrev": sum(outside["Rrev"].values()),
                                   "by_condition": outside, "calls_per_variant": len(rows) * len(conditions)}
    return out


def analysis_plan():
    """What is frozen before the first R, S or reversed call on the confirmation half."""
    return {
        "version": ANALYSIS_VERSION,
        "status": "confirmatory; frozen before any R, S or reversed-order call on the confirmation half",
        "data": "the 600 episodes of archive/study/confirmation-v4 (Qwen2.5-7B-Instruct, MMLU-Pro computer "
                "science, confirmation half); the open, S, R and Rrev branches of ten conditions, all run anew",
        "conditions": list(CONDITIONS),
        "primary_quantity": "share of b, s(b) = p(b) / (p(a0) + p(b)), from the raw next-token probabilities "
                            "of the option labels",
        "family": [{"name": name, "definition": DEFINITIONS[name] + ", mean over the ten conditions within the "
                    "episode", "direction": "positive"} for name in FAMILY],
        "alpha": ALPHA, "correction": "holm",
        "unit": "duplicate group of the target question (episode -> target mean -> group mean)",
        "test": {"name": "two-sided sign-flip permutation test on group means", "n_perm": N_PERM, "seed": SEED},
        "interval": {"name": "percentile bootstrap over duplicate groups, 95%", "n_boot": N_BOOT, "seed": SEED},
        "supported_if": "Holm-adjusted p < alpha and the mean is positive",
        "interpretation_rule": INTERPRETATION_RULE,
        "descriptive": list(DESCRIPTIVE) + [
            "every measure per condition, with intervals", "every measure by stratum (a0 right, b right, neither "
            "right)", "probability of the keyed answer per branch", "counts of recorded (sampled) answers per "
            "branch", "answers outside {a0, b} in R and Rrev", "difference of open|BARE and open|R10 from the "
            "archived A100 values (hardware description, not a gate)"],
        "definitions": DEFINITIONS,
        "exclusions": "blocked episodes only (confirmation-v4 has none)",
        "gpu_rule": "self-contained: one GPU type (L4) for every branch; the open branches are re-run in the same "
                    "run, so no compared probability comes from the archived A100 calls",
        "selection_disclosure": "The three contrasts were chosen after the exploratory RQ3 run (rq3-v1) on the "
                                "exploration half. The open branches of the confirmation half were already "
                                "run on an A100 and analysed for RQ1/RQ2; no R, S or reversed call had been "
                                "made on it before this plan was frozen.",
    }
