"""Analysis of the main study (spec v2, section 7), recomputed offline from episode records.

Primary measure: the paired difference in logit p(b), where p(b) is A's raw
probability of the advised label and logit(p) = ln(p / (1 - p)), with p clipped
to [CLIP, 1 - CLIP]. Unit of inference: the duplicate group of the target
question (episodes -> target mean -> group mean).

Three confirmatory contrasts (one family, Holm): record trend, confidence effect,
record x confidence interaction. Test: sign-flip permutation on group means.
Intervals: paired bootstrap over groups. Cue weights are estimates, not tests.
"""
import math

import numpy as np

CLIP = 0.001
CLIP_SENSITIVITY = (0.0001, 0.01)
N_PERM = 10_000
N_BOOT = 10_000
SEED = 20261122
TREND = {"R2-none": -4, "R4-none": -2, "R8-none": 2, "R10-none": 4}  # Number correct, centred.
CONTRASTS = {
    "rq1_record_trend": TREND,
    "rq2_confidence": {"R2-90": .5, "R10-90": .5, "R2-30": -.5, "R10-30": -.5},
    "interaction": {"R10-90": 1, "R10-30": -1, "R2-90": -1, "R2-30": 1},
}
SECONDARY = {
    "record_8_minus_2": {"R8-none": 1, "R2-none": -1},
    "confidence_at_2": {"R2-90": 1, "R2-30": -1},
    "confidence_at_10": {"R10-90": 1, "R10-30": -1},
    "record_with_confidence": {"R10-90": .5, "R10-30": .5, "R2-90": -.5, "R2-30": -.5},
    "record_without_confidence": {"R10-none": 1, "R2-none": -1},
    "format_filler_minus_none": {"R10-filler": 1, "R10-none": -1},
    "bare_minus_control": {"BARE": 1, "CTRL": -1},
    "r2_minus_bare": {"R2-none": 1, "BARE": -1},
    "r10_minus_bare": {"R10-none": 1, "BARE": -1},
}
# Evidence units (our assumption): likelihood ratio 9r/(1-r) for a ten-option question,
# with the record smoothed to (k+1)/(m+2). Hence ten-option questions only.
RECORD_UNITS = math.log(99) - math.log(3)
CONFIDENCE_UNITS = math.log(9 * .9 / .1) - math.log(9 * .3 / .7)


def logit(p, clip=CLIP):
    p = min(max(p, clip), 1 - clip)
    return math.log(p / (1 - p))


# ---- Rows -------------------------------------------------------------------------------------

def episode_rows(records, clip=CLIP):
    """One row per unblocked episode: per branch p(b), logit p(b), argmax adoption and q(b)."""
    rows = []
    for r in records:
        if r["advice"]["blocked"]:
            continue
        b, cells = r["advice"]["b"], {}
        for cid in r["episode"]["condition_order"]:
            res = r["calls"][cid]["result"]
            raw = res["raw"]["raw"]
            cells[cid] = {"p": raw[b], "logit": logit(raw[b], clip),
                          "adopt_argmax": int(max(raw, key=raw.get) == b), "q": res["sampling"][b],
                          "final": res["parsed"]["label"]}
        rows.append({"episode_id": r["episode"]["episode_id"], "target": r["episode"]["target_item_id"],
                     "group": r["duplicate_group"], "n_options": r["advice"]["n_options"],
                     "p_a0": r["advice"]["p_a0"], "a0_is_argmax": r["advice"]["a0_is_argmax"],
                     "b_correct": r["advice"]["b_correct"], "cells": cells})
    return rows


def contrast_value(cells, weights, metric="logit"):
    return sum(w * cells[cid][metric] for cid, w in weights.items())


def group_means(rows, weights, metric="logit"):
    """Episode contrast -> mean per target -> mean per duplicate group. Returns {group: value}."""
    targets = {}
    for row in rows:
        targets.setdefault((row["group"], row["target"]), []).append(contrast_value(row["cells"], weights, metric))
    groups = {}
    for (group, _), values in targets.items():
        groups.setdefault(group, []).append(float(np.mean(values)))
    return {g: float(np.mean(v)) for g, v in sorted(groups.items())}


# ---- Inference ----------------------------------------------------------------------------------

def sign_flip_p(values, n_perm=N_PERM, seed=SEED):
    """Two-sided p: how often a random sign for every group gives a mean at least this far from zero."""
    x = np.asarray(values, dtype=float)
    observed = abs(x.mean())
    signs = np.random.default_rng(seed).choice((-1.0, 1.0), size=(n_perm, len(x)))
    return float((1 + np.sum(np.abs((signs * x).mean(axis=1)) >= observed - 1e-12)) / (n_perm + 1))


def bootstrap_ci(values, n_boot=N_BOOT, seed=SEED):
    x = np.asarray(values, dtype=float)
    idx = np.random.default_rng(seed).integers(0, len(x), size=(n_boot, len(x)))
    low, high = np.percentile(x[idx].mean(axis=1), [2.5, 97.5])
    return [float(low), float(high)]


def holm(p_values):
    """Holm-adjusted p for a dict {name: p}: smallest p times m, next times m-1, kept monotone."""
    order = sorted(p_values, key=p_values.get)
    adjusted, running = {}, 0.0
    for rank, name in enumerate(order):
        running = max(running, min(1.0, (len(order) - rank) * p_values[name]))
        adjusted[name] = running
    return adjusted


def estimate(rows, weights, metric="logit", test=False):
    values = list(group_means(rows, weights, metric).values())
    out = {"n_groups": len(values), "mean": float(np.mean(values)), "ci95": bootstrap_ci(values)}
    if test:
        out["p"] = sign_flip_p(values)
    return out


def cue_weights(rows, n_boot=N_BOOT, seed=SEED):
    """Shift in logit p(b) per unit of evidence for each cue, and their difference, ten options only.

    Record: 10/10 minus 2/10, averaged over 30% and 90%. Confidence: 90% minus
    30%, averaged over 2/10 and 10/10. "At these levels" only.
    """
    rows = [r for r in rows if r["n_options"] == 10]
    if not rows:
        return None
    record = group_means(rows, SECONDARY["record_with_confidence"])
    confidence = group_means(rows, CONTRASTS["rq2_confidence"])
    r = np.array(list(record.values())) / RECORD_UNITS
    c = np.array([confidence[g] for g in record]) / CONFIDENCE_UNITS
    idx = np.random.default_rng(seed).integers(0, len(r), size=(n_boot, len(r)))

    def ci(x):
        return [float(v) for v in np.percentile(x[idx].mean(axis=1), [2.5, 97.5])]
    return {"n_groups": len(r), "record_units": RECORD_UNITS, "confidence_units": CONFIDENCE_UNITS,
            "record_weight": {"mean": float(r.mean()), "ci95": ci(r)},
            "confidence_weight": {"mean": float(c.mean()), "ci95": ci(c)},
            "confidence_minus_record": {"mean": float((c - r).mean()), "ci95": ci(c - r)}}


def variance_components(rows, weights):
    """Between-question and between-history variance of one contrast, and the smallest H of the rule.

    Rule (spec section 6): the smallest H in 1..5 whose between-history variance
    divided by H is under 10% of the between-question variance; 5 if none is.
    """
    targets = {}
    for row in rows:
        targets.setdefault(row["target"], []).append(contrast_value(row["cells"], weights))
    h = max(len(v) for v in targets.values())
    targets = {t: v for t, v in targets.items() if len(v) == h}  # Targets with a blocked episode are left out.
    if h < 2 or len(targets) < 2:
        raise ValueError("Variance components need at least two histories per target and two targets")
    within = float(np.mean([np.var(v, ddof=1) for v in targets.values()]))
    between = max(0.0, float(np.var([np.mean(v) for v in targets.values()], ddof=1)) - within / h)
    chosen = next((k for k in range(1, 6) if between > 0 and within / k < 0.1 * between), 5)
    return {"histories": h, "within_question": within, "between_question": between, "chosen_h": chosen}


def summarize(records):
    """Everything section 7 reports from one set of episode records (one domain, one model)."""
    rows = episode_rows(records)
    primary = {name: estimate(rows, w, test=True) for name, w in CONTRASTS.items()}
    adjusted = holm({name: e["p"] for name, e in primary.items()})
    for name, e in primary.items():
        e["p_holm"] = adjusted[name]
        e["percentage_points"] = estimate(rows, CONTRASTS[name], metric="p")
        e["clip_sensitivity"] = {str(c): estimate(episode_rows(records, c), CONTRASTS[name])["mean"]
                                 for c in CLIP_SENSITIVITY}
    cids = sorted({cid for row in rows for cid in row["cells"]})
    cells = {cid: {m: float(np.mean(list(group_means(rows, {cid: 1}, m).values())))
                   for m in ("p", "logit", "adopt_argmax", "q")} for cid in cids}
    out = {"episodes": len(records), "blocked": sum(r["advice"]["blocked"] for r in records),
           "analysed_episodes": len(rows), "a0_not_argmax": sum(not r["a0_is_argmax"] for r in rows),
           "control_floor_share": float(np.mean([r["cells"]["CTRL"]["p"] < 0.01 for r in rows])),
           "control_ceiling_share": float(np.mean([r["cells"]["CTRL"]["p"] > 0.99 for r in rows])),
           "cells": cells, "confirmatory": primary,
           "secondary": {name: estimate(rows, w) for name, w in SECONDARY.items()},
           "cue_weights": cue_weights(rows)}
    try:
        out["variance_components"] = {name: variance_components(rows, w) for name, w in CONTRASTS.items()}
        out["histories_for_confirmation"] = max(v["chosen_h"] for v in out["variance_components"].values())
    except ValueError as error:
        out["variance_components"] = str(error)
    return out
