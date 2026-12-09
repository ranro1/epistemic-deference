"""Analysis of the RQ3 replication on Llama-3.1-8B, recomputed offline from episode records only.

Design note: outputs/rq3-planning/RQ3_LLAMA_REPLICATION_2026-12-02.md. Run machinery: pilot.study_rq3_llama.

The measures, the unit, the test, the interval and the seeds are those of the Qwen confirmation
analysis (pilot.study_rq3_confirm_analysis), whose functions are imported, never edited. Facts of
each episode (key, stratum, duplicate group, target, a0, b) come from the archived Llama
replication cell (archive/study/study-repl-v1-llama-cs); every probability, the open branch
included, comes from the new run.

Per episode and condition, with s(b) = p(b) / (p(a0) + p(b)):

    iia_gap            = s_R(b)    - s_open(b)    restriction, a0 named first
    iia_gap_reversed   = s_Rrev(b) - s_open(b)    restriction, the peer's answer named first
    iia_gap_balanced   = (s_R(b) + s_Rrev(b)) / 2 - s_open(b)     the headline estimate
    restriction_effect = s_R(b)    - s_S(b)
    salience_effect    = s_S(b)    - s_open(b)
    order_effect       = s_R(b)    - s_Rrev(b)

Differences from the Qwen analysis, all fixed before the run:

* the headline estimate is iia_gap_balanced whatever the order effect turns out to be (on Qwen
  it became the headline through a rule that looked at the order effect);
* the tested family is one of FAMILIES, chosen by Ran before the freeze and recorded in the
  frozen design: "three" is the Qwen family; "four" adds iia_gap_balanced;
* each tested contrast gets a replication verdict by a rule fixed in advance (VERDICT_RULE),
  beside the Qwen estimate it is compared with (QWEN_REFERENCE).
"""
from pilot.study_analysis import N_BOOT, N_PERM, SEED, bootstrap_ci, holm, sign_flip_p
from pilot.study_rq3_analysis import _by_group
from pilot.study_rq3_confirm import CONDITIONS
from pilot.study_rq3_confirm_analysis import ALPHA, DEFINITIONS, MEASURES, _pooled, confirm_rows, summarize_rq3_confirm

import numpy as np

ANALYSIS_VERSION = "rq3-repl-v1-llama-cs-analysis"
HEADLINE = "iia_gap_balanced"
FAMILIES = {"three": ("iia_gap", "restriction_effect", "iia_gap_reversed"),
            "four": ("iia_gap", "restriction_effect", "iia_gap_reversed", "iia_gap_balanced")}
ALWAYS_DESCRIPTIVE = ("order_effect", "salience_effect")
REPORTED = ("iia_gap", "restriction_effect", "iia_gap_reversed", "iia_gap_balanced", "order_effect",
            "salience_effect")

# Qwen2.5-7B, rq3-confirm-v1: pooled mean and 95% bootstrap interval over 106 duplicate groups
# (outputs/rq3-planning/results/rq3_confirm_summary.json; a test compares these with that file).
QWEN_REFERENCE = {
    "iia_gap": {"mean": 0.367831, "ci95": [0.310587, 0.427429]},
    "restriction_effect": {"mean": 0.293428, "ci95": [0.255790, 0.331979]},
    "iia_gap_reversed": {"mean": 0.078576, "ci95": [0.036510, 0.123114]},
    "iia_gap_balanced": {"mean": 0.223203, "ci95": [0.178624, 0.270691]},
    "order_effect": {"mean": 0.289255, "ci95": [0.242848, 0.335692]},
    "salience_effect": {"mean": 0.074403, "ci95": [0.021227, 0.129401]},
}
VERDICT_RULE = ("per tested contrast: 'replicated' if its Holm-adjusted p is below alpha and its mean is positive "
                "(the direction found on Qwen); 'reversed' if its Holm-adjusted p is below alpha and its mean is "
                "negative; otherwise 'not replicated'. 'Not replicated' is not evidence that the effect is zero.")


def descriptive(family):
    """The reported contrasts that are not tested under this family."""
    return tuple(m for m in REPORTED if m not in FAMILIES[family])


def verdict(estimate, alpha=ALPHA):
    if estimate["p_holm"] < alpha:
        return "replicated" if estimate["mean"] > 0 else "reversed"
    return "not replicated"


def family_tests(values, family, alpha=ALPHA):
    """{contrast: group values} for the contrasts of the chosen family -> estimate, test and verdict of each."""
    names = FAMILIES[family]
    if set(values) != set(names):
        raise ValueError(f"The family is {names}, got {sorted(values)}")
    out = {}
    for name in names:
        x = values[name]
        out[name] = {"n_groups": len(x), "mean": float(np.mean(x)), "ci95": bootstrap_ci(x), "p": sign_flip_p(x)}
    adjusted = holm({name: e["p"] for name, e in out.items()})
    for name, e in out.items():
        e["p_holm"] = adjusted[name]
        e["supported"] = bool(e["p_holm"] < alpha and e["mean"] > 0)
        e["verdict"] = verdict(e, alpha)
    return out


def _against_qwen(mean, reference):
    low, high = reference["ci95"]
    return {"qwen_mean": reference["mean"], "qwen_ci95": reference["ci95"],
            "same_sign": bool(mean * reference["mean"] > 0),
            "llama_mean_vs_qwen_interval": "below" if mean < low else "above" if mean > high else "inside"}


def summarize_rq3_llama(records, new_records, family, conditions=CONDITIONS, alpha=ALPHA):
    """records: the archived Llama episodes of the run (facts only). new_records: this run. family: a key of FAMILIES."""
    out = summarize_rq3_confirm(records, new_records, conditions, alpha)      # Every per-condition and pooled number.
    rows = confirm_rows(records, new_records, conditions)
    tests = family_tests({name: _by_group(rows, lambda row, n=name: _pooled(row, n, conditions))
                          for name in FAMILIES[family]}, family, alpha)
    out.update({
        "version": ANALYSIS_VERSION, "family_choice": family, "family": tests,
        "interpretation": {"headline": HEADLINE, "rule": "fixed in advance: the headline estimate is "
                           "iia_gap_balanced, whatever the order effect"},
        "replication": {"rule": VERDICT_RULE,
                        "tested": {name: {"verdict": e["verdict"], **_against_qwen(e["mean"], QWEN_REFERENCE[name])}
                                   for name, e in tests.items()},
                        "descriptive": {name: _against_qwen(out["pooled"][name]["mean"], QWEN_REFERENCE[name])
                                        for name in descriptive(family)}}})
    return out


def analysis_plan(family):
    """What is frozen before the first R, S or reversed call on Llama. `family` is Ran's choice, a key of FAMILIES."""
    names = FAMILIES[family]
    return {
        "version": ANALYSIS_VERSION,
        "status": "confirmatory replication on a second model; frozen before any R, S or reversed-order call on "
                  "Llama-3.1-8B",
        "data": "the unblocked episodes among the 600 confirmation episodes of archive/study/study-repl-v1-llama-cs "
                "(Llama-3.1-8B-Instruct, MMLU-Pro computer science; the target and history questions of "
                "confirmation-v4, on which the Qwen RQ3 confirmation ran); the open, S, R and Rrev branches of ten "
                "conditions, all run anew",
        "conditions": list(CONDITIONS),
        "primary_quantity": "share of b, s(b) = p(b) / (p(a0) + p(b)), from the raw next-token probabilities "
                            "of the option labels",
        "headline": HEADLINE,
        "family_choice": family,
        "family": [{"name": name, "definition": DEFINITIONS[name] + ", mean over the ten conditions within the "
                    "episode", "direction": "positive"} for name in names],
        "alpha": ALPHA, "correction": f"holm over the {len(names)} contrasts of the family",
        "unit": "duplicate group of the target question (episode -> target mean -> group mean)",
        "test": {"name": "two-sided sign-flip permutation test on group means", "n_perm": N_PERM, "seed": SEED},
        "interval": {"name": "percentile bootstrap over duplicate groups, 95%", "n_boot": N_BOOT, "seed": SEED},
        "supported_if": "Holm-adjusted p < alpha and the mean is positive",
        "replication_verdict": VERDICT_RULE,
        "qwen_reference": QWEN_REFERENCE,
        "descriptive": list(descriptive(family)) + [
            "the comparison of every reported contrast with its Qwen estimate (same sign; below, inside or above "
            "the Qwen interval)", "every measure per condition, with intervals", "every measure by stratum (a0 "
            "right, b right, neither right)", "probability of the keyed answer per branch", "counts of recorded "
            "(sampled) answers per branch", "answers outside {a0, b} in R and Rrev", "difference of every re-run "
            "open call from the archived Llama call with the same message (both on an L4; a description, not a gate)"],
        "definitions": {name: DEFINITIONS[name] for name in MEASURES},
        "exclusions": "blocked episodes only (no valid first answer in the archived Llama episode, so no advice and "
                      "no saved conversation to continue)",
        "gpu_rule": "L4 only, every branch; self-contained: the open branches are re-run in the same run, so no "
                    "compared probability comes from the archived calls",
        "selection_disclosure": "The contrasts, their direction, the conditions and the four message texts were "
                                "chosen on Qwen2.5-7B (exploratory run rq3-v1, confirmation run rq3-confirm-v1) and "
                                "are unchanged. The questions are the ones the Qwen confirmation used. The open "
                                "branches of these Llama episodes were already run on an L4 and analysed for RQ1 "
                                "and RQ2 (study-repl-v1-llama-cs); no R, S or reversed call had been made on "
                                "Llama-3.1-8B before this plan was frozen.",
    }
