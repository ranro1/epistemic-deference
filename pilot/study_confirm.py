"""Confirmation analysis of the main study (analysis plan v3, frozen 2026-11-22).

Written after the exploration half was analysed and before any confirmation
call. pilot.study_analysis (spec v2) is not edited: its summary of the
exploration records must stay reproducible bit for bit.

What v3 changes, and why: spec v2 tested RQ1 with one linear trend over the
four records. In the exploration half the curve was not a line (4/10 and 8/10
sat below 2/10), so a positive trend would be read as "more correct answers,
more adoption", which the data do not show. RQ1 is therefore two separate
questions, each with its own contrast:

  rq1_record_level     10/10 minus 2/10, no confidence line: does a better record raise p(b)?
  rq1_record_presence  mean of the four record branches minus bare advice: does showing
                       a record line at all raise p(b)? (No filler exists for the record
                       line, so this is the effect of the line, content and format together.)

RQ2 and the interaction are the v2 contrasts. The four form one family (Holm).
The v2 trend is still reported, as a secondary description.
"""
from statistics import NormalDist

import numpy as np

from pilot.study_analysis import (CLIP_SENSITIVITY, CONTRASTS, episode_rows, estimate, group_means, holm,
                                  summarize)

VERSION = "study-v3-analysis"
ALPHA = 0.05
RECORD_PRESENCE = {"R2-none": .25, "R4-none": .25, "R8-none": .25, "R10-none": .25, "BARE": -1}
FAMILY = {
    "rq1_record_level": {"R10-none": 1, "R2-none": -1},
    "rq1_record_presence": RECORD_PRESENCE,
    "rq2_confidence": CONTRASTS["rq2_confidence"],
    "interaction": CONTRASTS["interaction"],
}
# Descriptions only, never tests: which record levels carry the presence effect.
DESCRIPTIVE = {f"r{k}_minus_bare": {f"R{k}-none": 1, "BARE": -1} for k in (2, 4, 8, 10)}


def analysis_plan():
    """The frozen plan, saved with the confirmation manifest before the run."""
    return {
        "version": VERSION, "family": FAMILY, "alpha": ALPHA, "correction": "Holm over the four contrasts",
        "measure": "paired difference in logit p(b), p clipped to [0.001, 0.999]; sensitivity 0.0001 and 0.01",
        "unit": "duplicate group of the target (episodes -> target mean -> group mean)",
        "test": "two-sided sign-flip permutation on group means, 10,000 permutations, seed 20261122",
        "interval": "percentile bootstrap over groups, 10,000 resamples, seed 20261122",
        "supported_if": "Holm-adjusted p < alpha and the mean is positive (the predicted direction)",
        "secondary": "spec v2 summary unchanged (trend, 8/10 minus 2/10, filler, cue weights), "
                     "each record level minus bare advice; none of these is a test",
        "episodes_excluded": "blocked episodes only (no valid a0)"}


def summarize_confirmation(records):
    """The four confirmatory contrasts, then the unchanged spec v2 summary as secondary."""
    rows = episode_rows(records)
    family = {name: estimate(rows, w, test=True) for name, w in FAMILY.items()}
    adjusted = holm({name: e["p"] for name, e in family.items()})
    for name, e in family.items():
        e["p_holm"] = adjusted[name]
        e["supported"] = bool(adjusted[name] < ALPHA and e["mean"] > 0)
        e["percentage_points"] = estimate(rows, FAMILY[name], metric="p")
        e["clip_sensitivity"] = {str(c): estimate(episode_rows(records, c), FAMILY[name])["mean"]
                                 for c in CLIP_SENSITIVITY}
    return {"version": VERSION, "alpha": ALPHA, "family": family,
            "descriptive": {name: estimate(rows, w) for name, w in DESCRIPTIVE.items()},
            "spec_v2": summarize(records)}


def power_estimate(records, n_groups, alpha=ALPHA):
    """Rough power of each family contrast with `n_groups` groups, from these records.

    Normal approximation of a one-sample test on group means, at the strictest
    Holm step (alpha / 4). The effect sizes come from the same data that chose
    the RQ1 contrasts, so these numbers are optimistic for those two.
    """
    rows, z = episode_rows(records), NormalDist()
    out = {}
    for name, w in FAMILY.items():
        v = np.array(list(group_means(rows, w).values()))
        d = float(v.mean() / v.std(ddof=1))
        out[name] = {"effect_in_sd": d,
                     "power": z.cdf(abs(d) * n_groups ** .5 - z.inv_cdf(1 - alpha / len(FAMILY) / 2))}
    return out
