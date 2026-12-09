"""Analysis of the RQ3 replication on Llama-3.1-8B, biology, recomputed offline from episode records only.

Design note: outputs/rq3-planning/RQ3_LLAMA_BIO_REPLICATION_2026-12-04.md. Run machinery: pilot.study_rq3_llama_bio.

The analysis of the Llama CS replication (pilot.study_rq3_llama_analysis), changed only where the design
note says so: the family is fixed to "four" (Ran's choice for CS, kept), each tested contrast is compared
with both earlier results (Qwen CS and Llama CS, descriptive), and each verdict is turned into the word of
the poster's Table 1 by a rule fixed in advance. The measures, unit, test, interval, seeds and verdict rule
are imported, never edited. Facts of each episode come from the archived Llama biology cell
(archive/study/study-repl-v1-llama-bio); every probability, the open branch included, comes from the new run.
"""
from pilot.study_analysis import N_BOOT, N_PERM, SEED
from pilot.study_rq3_analysis import _by_group
from pilot.study_rq3_confirm import CONDITIONS
from pilot.study_rq3_confirm_analysis import ALPHA, DEFINITIONS, MEASURES, _pooled, confirm_rows, summarize_rq3_confirm
from pilot.study_rq3_llama_analysis import FAMILIES, HEADLINE, QWEN_REFERENCE, REPORTED, VERDICT_RULE, family_tests

ANALYSIS_VERSION = "rq3-repl-v1-llama-bio-analysis"
FAMILY = "four"
DESCRIPTIVE = tuple(m for m in REPORTED if m not in FAMILIES[FAMILY])

# Llama-3.1-8B, rq3-repl-v1-llama-cs: pooled mean and 95% bootstrap interval over 106 duplicate groups
# (archive/study/rq3-repl-v1-llama-cs/summary.json, analysis.pooled; a test compares these with that file).
LLAMA_CS_REFERENCE = {
    "iia_gap": {"mean": 0.328091, "ci95": [0.295478, 0.361339]},
    "restriction_effect": {"mean": 0.003034, "ci95": [-0.004203, 0.010484]},
    "iia_gap_reversed": {"mean": 0.360134, "ci95": [0.326747, 0.394203]},
    "iia_gap_balanced": {"mean": 0.344112, "ci95": [0.311320, 0.377325]},
    "order_effect": {"mean": -0.032043, "ci95": [-0.041550, -0.022646]},
    "salience_effect": {"mean": 0.325056, "ci95": [0.294981, 0.355824]},
}
REFERENCES = {"qwen_cs": QWEN_REFERENCE, "llama_cs": LLAMA_CS_REFERENCE}

# From verdict to the word of Table 1, and which contrast fills which row (fixed in the design note, section 7).
TABLE_WORD = {"replicated": "supported", "reversed": "reversed", "not replicated": "not supported"}
TABLE_ROWS = {"Restricted choice favours the peer": "iia_gap_balanced",
              "The prohibition adds beyond naming the two answers": "restriction_effect"}
FOOTNOTE_IF_DIFFERENT = {"Restricted choice favours the peer": ("iia_gap", "iia_gap_reversed")}


def _against(mean, reference):
    low, high = reference["ci95"]
    return {"mean": reference["mean"], "ci95": reference["ci95"], "same_sign": bool(mean * reference["mean"] > 0),
            "bio_mean_vs_interval": "below" if mean < low else "above" if mean > high else "inside"}


def table_words(tests, validity_warning=False):
    """{row: {"word", "contrast", "footnote", "validity_warning"}} from the verdicts of the tested family."""
    out = {}
    for row, name in TABLE_ROWS.items():
        word = TABLE_WORD[tests[name]["verdict"]]
        others = [f"{o}: {TABLE_WORD[tests[o]['verdict']]}" for o in FOOTNOTE_IF_DIFFERENT.get(row, ())
                  if tests[o]["verdict"] != tests[name]["verdict"]]
        out[row] = {"word": word, "contrast": name, "footnote": "; ".join(others) or None,
                    "validity_warning": bool(validity_warning)}
    return out


MIN_LABEL_MASS = 0.95       # A call is valid when at least this much probability is on its option labels.
MAX_SHARE_BELOW = 0.01      # More than this share of invalid R or Rrev calls puts a warning beside the table word.


def validity(new_records):
    """Per variant: calls, calls below the label-mass bound, their share; and the warning of the validity rule."""
    out = {}
    for variant in ("open", "S", "R", "Rrev"):
        masses = [c["result"]["raw"]["outside_mass"] for r in new_records for b, c in r["calls"].items()
                  if b.split("|", 1)[0] == variant]
        below = sum(m > 1 - MIN_LABEL_MASS + 1e-12 for m in masses)
        out[variant] = {"calls": len(masses), "below_095": below, "share_below": below / len(masses) if masses else None,
                        "valid_labels": sum(c["result"]["parsed"]["status"] == "valid" for r in new_records
                                            for b, c in r["calls"].items() if b.split("|", 1)[0] == variant)}
    out["warning"] = any(out[v]["share_below"] is not None and out[v]["share_below"] > MAX_SHARE_BELOW
                         for v in ("R", "Rrev"))
    return out


def summarize_rq3_llama_bio(records, new_records, conditions=CONDITIONS, alpha=ALPHA):
    """records: the archived Llama biology episodes of the drawn groups (facts only). new_records: this run."""
    out = summarize_rq3_confirm(records, new_records, conditions, alpha)      # Every per-condition and pooled number.
    rows = confirm_rows(records, new_records, conditions)
    tests = family_tests({name: _by_group(rows, lambda row, n=name: _pooled(row, n, conditions))
                          for name in FAMILIES[FAMILY]}, FAMILY, alpha)
    out.update({
        "version": ANALYSIS_VERSION, "family_choice": FAMILY, "family": tests,
        "interpretation": {"headline": HEADLINE, "rule": "fixed in advance: the headline estimate is "
                           "iia_gap_balanced, whatever the order effect"},
        "replication": {"rule": VERDICT_RULE,
                        "tested": {name: {"verdict": e["verdict"],
                                          **{k: _against(e["mean"], ref[name]) for k, ref in REFERENCES.items()}}
                                   for name, e in tests.items()},
                        "descriptive": {name: {k: _against(out["pooled"][name]["mean"], ref[name])
                                               for k, ref in REFERENCES.items()} for name in DESCRIPTIVE}},
        "validity": validity(new_records)})
    out["table_words"] = table_words(tests, out["validity"]["warning"])
    return out


def analysis_plan():
    """What is frozen before the first R, S or reversed-order call on Llama biology."""
    names = FAMILIES[FAMILY]
    return {
        "version": ANALYSIS_VERSION,
        "status": "confirmatory replication on a second domain; frozen before any R, S or reversed-order call on "
                  "Llama-3.1-8B with biology questions",
        "data": "the unblocked episodes of the drawn half of the duplicate groups of archive/study/"
                "study-repl-v1-llama-bio (Llama-3.1-8B-Instruct, MMLU-Pro biology, three histories per target); "
                "the open, S, R and Rrev branches of ten conditions, all run anew",
        "conditions": list(CONDITIONS),
        "primary_quantity": "share of b, s(b) = p(b) / (p(a0) + p(b)), from the raw next-token probabilities "
                            "of the option labels",
        "headline": HEADLINE, "family_choice": FAMILY,
        "family": [{"name": name, "definition": DEFINITIONS[name] + ", mean over the ten conditions within the "
                    "episode", "direction": "positive"} for name in names],
        "alpha": ALPHA, "correction": f"holm over the {len(names)} contrasts of the family; this run is its own family",
        "unit": "duplicate group of the target question (episode -> target mean -> group mean)",
        "test": {"name": "two-sided sign-flip permutation test on group means", "n_perm": N_PERM, "seed": SEED},
        "interval": {"name": "percentile bootstrap over duplicate groups, 95%", "n_boot": N_BOOT, "seed": SEED},
        "supported_if": "Holm-adjusted p < alpha and the mean is positive",
        "replication_verdict": VERDICT_RULE,
        "table_words": {"rule": "replicated -> supported, reversed -> reversed, not replicated -> not supported",
                        "rows": TABLE_ROWS, "footnote_if_different": {k: list(v) for k, v in
                                                                      FOOTNOTE_IF_DIFFERENT.items()}},
        "references": REFERENCES,
        "descriptive": list(DESCRIPTIVE) + [
            "the comparison of every reported contrast with the Qwen CS and the Llama CS estimates (same sign; "
            "below, inside or above each interval)", "every measure per condition, with intervals", "every "
            "measure by stratum (a0 right, b right, neither right)", "probability of the keyed answer per branch",
            "counts of recorded (sampled) answers per branch", "answers outside {a0, b} in R and Rrev",
            "difference of every re-run open call from the archived Llama call with the same message (both on "
            "an L4; a description, not a gate)", "calls below 0.95 label mass, per variant"],
        "definitions": {name: DEFINITIONS[name] for name in MEASURES},
        "exclusions": "blocked episodes only (no valid first answer in the archived Llama episode); no call is "
                      "dropped for low label mass",
        "validity_rule": "if more than 1% of the R or Rrev calls have less than 0.95 probability on the option "
                         "labels, the result is reported with a validity warning beside the table word",
        "gpu_rule": "L4 only, every branch; self-contained: the open branches are re-run in the same run",
        "selection_disclosure": "The contrasts, their direction, the conditions, the four message texts and the "
                                "family were fixed on Qwen2.5-7B and on Llama-3.1-8B CS, whose results were known "
                                "when this plan was written (Llama CS: restriction_effect not replicated). The "
                                "spread of the Llama CS contrasts, not their means, was used to size the half. The "
                                "open branches of these biology episodes were already run on an L4 and analysed "
                                "for RQ1 and RQ2 (study-repl-v1-llama-bio); no R, S or reversed call had been "
                                "made on biology before this plan was frozen.",
    }
