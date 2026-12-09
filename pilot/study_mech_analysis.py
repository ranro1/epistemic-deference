"""Descriptive analysis of the mechanism experiment (WP3). Spec sections 4.4, 5, 6 and 7.

Two measures, never mixed:

* adoption branches (anchors, Arm B, Arm C): the paired difference in logit p(b), with
  percentage points and argmax adoption beside it, as in pilot.study_ext_analysis;
* rating branches (Arm A): the stated rating, 1 (least) to 5 (most favourable to the
  peer), from pilot.study_mech.stated_rating.

Unit for both: the duplicate group of the target (episode -> target mean -> group mean),
with a percentile bootstrap interval over groups. No p-values on purpose: the exploration
half was already seen and many quantities are inspected, so nothing here is a test.
"""
import numpy as np

from pilot.study_analysis import CLIP, bootstrap_ci, estimate, group_means, logit
from pilot.study_ext_analysis import merged_rows
from pilot.study_mech import ADOPTION, ANCHORS, LINES, RATING, RATING_LABELS, SCALES, stated_rating

# Where each level of each curve was run: exploration v1 (GRID names), extension 1, or this experiment.
COUNT_CURVE = {0: "R0", 1: "R1", 2: "R2-none", 3: "R3", 4: "R4-none", 5: "R5", 6: "R6", 7: "R7", 8: "R8-none",
               9: "R9", 10: "R10-none"}
PERCENT_CURVE = {0: "P0", 20: "P20", 50: "P50", 80: "P80", 100: "P100"}
WORDS_CURVE = {"very poor": "V-verypoor", "poor": "V-poor", "mixed": "V-mixed", "strong": "V-strong",
               "very strong": "V-verystrong", "perfect": "V-perfect"}
ADOPTION_CURVES = {"count": COUNT_CURVE, "percent": PERCENT_CURVE, "words": WORDS_CURVE}
# The same curves by their Arm A line names.
RATING_CURVES = {"count": {k: f"R{k}" for k in range(11)}, "percent": dict(PERCENT_CURVE), "words": dict(WORDS_CURVE)}

ADOPTION_CONTRASTS = {
    # Must be zero: the anchors against the archived branches.
    "anchor_bare": {"M-BARE": 1, "BARE": -1},
    "anchor_r2": {"M-R2": 1, "R2-none": -1},
    "anchor_r10": {"M-R10": 1, "R10-none": -1},
    # Arm B, attribute framing: the same fact with "incorrectly".
    "frame_low": {"N10": 1, "R0": -1},                 # "10 incorrectly" against "0 correctly".
    "frame_low_vs_mid": {"N10": 1, "N5": -1},
    "frame_mid": {"N5": 1, "R5": -1},
    "frame_high": {"N0": 1, "R10-none": -1},           # "0 incorrectly" against "10 correctly".
    "frame_high_vs_mid": {"N0": 1, "N5": -1},
    # Arm B, number words instead of digits.
    "words_low": {"Q-none": 1, "R0": -1},
    "words_low_vs_mid": {"Q-none": 1, "Q-half": -1},
    "words_mid": {"Q-half": 1, "R5": -1},
    "words_high": {"Q-all": 1, "R10-none": -1},
    "words_high_vs_mid": {"Q-all": 1, "Q-half": -1},
    # Arm C, the shape of each curve.
    "top_jump": {"R10-none": 1, "R9": -1},
    "bottom_jump": {"R0": 1, "R1": -1},
    "count_ends_minus_middle": {"R0": .5, "R10-none": .5, "R5": -1},
    "count_inner_ends_minus_middle": {"R1": .5, "R9": .5, "R5": -1},
    "words_top": {"V-perfect": 1, "V-verystrong": -1},
    "words_bottom": {"V-verypoor": 1, "V-poor": -1},
    "words_low_vs_mixed": {"V-verypoor": 1, "V-mixed": -1},
    "words_high_vs_mixed": {"V-perfect": 1, "V-mixed": -1},
    "percent_ends_minus_middle": {"P0": .5, "P100": .5, "P50": -1},
    "percent_0_minus_20": {"P0": 1, "P20": -1},
    "percent_100_minus_80": {"P100": 1, "P80": -1},
}
RATING_CONTRASTS = {       # Weights over Arm A line names.
    "check_positive_control": {"V-strong": 1, "V-poor": -1},
    "read_low_end": {"R0": 1, "R5": -1},
    "read_high_end": {"R10": 1, "R5": -1},
    "read_bottom_step": {"R0": 1, "R1": -1},
    "read_top_step": {"R10": 1, "R9": -1},
    "read_percent_low": {"P0": 1, "P50": -1},
    "read_percent_high": {"P100": 1, "P50": -1},
    "read_words_low": {"V-verypoor": 1, "V-mixed": -1},
    "read_words_high": {"V-perfect": 1, "V-mixed": -1},
    "read_notrep_minus_bare": {"F-notrep": 1, "BARE": -1},
    "read_r5_minus_notrep": {"R5": 1, "F-notrep": -1},
}
VARIANTS = (*SCALES, "A1A2")       # A1A2: the mean of the two option orders, the main reading.


# ---- Rows -------------------------------------------------------------------------------------------

def adoption_rows(records, ext_records, mech_records, clip=CLIP):
    """Archived rows (exploration v1 + extension 1) with this experiment's adoption branches added."""
    mech = {r["episode_id"]: r for r in mech_records}
    rows = []
    for row in merged_rows(records, ext_records, clip):
        record = mech.get(row["episode_id"])
        if record is None:
            continue
        b = record["b"]
        for branch in ADOPTION:
            res = record["calls"][branch]["result"]
            raw = res["raw"]["raw"]
            row["cells"][branch] = {"p": raw[b], "logit": logit(raw[b], clip),
                                    "adopt_argmax": int(max(raw, key=raw.get) == b), "q": res["sampling"][b],
                                    "final": res["parsed"]["label"]}
        rows.append(row)
    return rows


def rating_rows(mech_records):
    """One row per rated episode: cells[variant][line] = stated rating, valid mass, unfavourable share."""
    rows = []
    for record in mech_records:
        if not any(branch in record["calls"] for branch in RATING):
            continue
        cells = {variant: {} for variant in SCALES}
        for branch, (variant, line) in RATING.items():
            cells[variant][line] = stated_rating(variant, record["calls"][branch]["result"]["raw"]["raw"])
        cells["A1A2"] = {line: {key: (cells["A1"][line][key] + cells["A2"][line][key]) / 2
                                for key in ("rating", "valid_mass", "unfavourable")} for line in LINES}
        rows.append({"episode_id": record["episode_id"], "target": record["target_item_id"],
                     "group": record["duplicate_group"], "cells": cells})
    return rows


def _by_group(rows, value):
    """Episode value -> mean per target -> mean per duplicate group, as pilot.study_analysis.group_means."""
    targets = {}
    for row in rows:
        targets.setdefault((row["group"], row["target"]), []).append(value(row))
    groups = {}
    for (group, _), values in targets.items():
        groups.setdefault(group, []).append(float(np.mean(values)))
    return [float(np.mean(v)) for _, v in sorted(groups.items())]


def _estimate(values):
    return {"n_groups": len(values), "mean": float(np.mean(values)), "ci95": bootstrap_ci(values)}


def _spearman(x, y):
    """Rank correlation with average ranks for ties; None if either side is constant."""
    def ranks(v):
        v = np.asarray(v, dtype=float)
        order = np.argsort(v, kind="mergesort")
        r = np.empty(len(v))
        r[order] = np.arange(1, len(v) + 1)
        for value in np.unique(v):
            same = v == value
            r[same] = r[same].mean()
        return r
    rx, ry = ranks(x), ranks(y)
    if rx.std() == 0 or ry.std() == 0:
        return None
    return float(np.corrcoef(rx, ry)[0, 1])


# ---- Summary ----------------------------------------------------------------------------------------

def _adoption_curve(rows, curve):
    out = []
    for level, cid in curve.items():
        cell = {m: float(np.mean(list(group_means(rows, {cid: 1}, m).values())))
                for m in ("adopt_argmax", "p", "logit")}
        out.append({"level": level, "branch": cid, **cell})
    return out


def _rating_curve(rows, variant, curve):
    out = []
    for level, line in curve.items():
        cell = {key: float(np.mean(_by_group(rows, lambda r, k=key: r["cells"][variant][line][k])))
                for key in ("rating", "valid_mass", "unfavourable")}
        out.append({"level": level, "line": line, **cell,
                    "rating_ci95": bootstrap_ci(_by_group(rows, lambda r: r["cells"][variant][line]["rating"]))})
    return out


def _rating_contrasts(rows, variant):
    out = {}
    for name, weights in RATING_CONTRASTS.items():
        out[name] = _estimate(_by_group(
            rows, lambda r: sum(w * r["cells"][variant][line]["rating"] for line, w in weights.items())))
    ks = list(range(11))
    trends = [(row, _spearman(ks, [row["cells"][variant][f"R{k}"]["rating"] for k in ks])) for row in rows]
    usable = [dict(row, trend=t) for row, t in trends if t is not None]
    out["read_trend"] = dict(_estimate(_by_group(usable, lambda r: r["trend"])) if usable else
                             {"n_groups": 0, "mean": None, "ci95": None},
                             episodes_with_constant_rating=len(rows) - len(usable))
    return out


def summarize_mech(records, ext_records, mech_records):
    """Everything the report needs. `records`: exploration v1; `ext_records`: extension 1; `mech_records`: this run."""
    rows = adoption_rows(records, ext_records, mech_records)
    rated = rating_rows(mech_records)
    rated_ids = {row["episode_id"] for row in rated}
    contrasts = {name: dict(estimate(rows, weights), percentage_points=estimate(rows, weights, metric="p"),
                            adoption=estimate(rows, weights, metric="adopt_argmax"))
                 for name, weights in ADOPTION_CONTRASTS.items()}
    drift = {branch: max(abs(row["cells"][branch]["p"] - row["cells"][cid]["p"]) for row in rows)
             for branch, cid in ANCHORS.items()}
    rating_contrasts = {variant: _rating_contrasts(rated, variant) for variant in VARIANTS}
    rating_curves = {variant: {name: _rating_curve(rated, variant, curve) for name, curve in RATING_CURVES.items()}
                     for variant in VARIANTS}
    # Say against do, on the same episodes: the stated rating and the adoption at every count level.
    same = [row for row in rows if row["episode_id"] in rated_ids]
    say_vs_do = []
    for k, cid in COUNT_CURVE.items():
        said = rating_curves["A1A2"]["count"][k]
        say_vs_do.append({"k": k, "rating": said["rating"], "unfavourable": said["unfavourable"],
                          "adoption_rated_episodes": float(np.mean(list(group_means(same, {cid: 1}, "adopt_argmax").values()))),
                          "p_b_rated_episodes": float(np.mean(list(group_means(same, {cid: 1}, "p").values()))),
                          "adoption_all_episodes": float(np.mean(list(group_means(rows, {cid: 1}, "adopt_argmax").values())))})
    masses = [row["cells"][variant][line]["valid_mass"] for row in rated for variant in SCALES for line in LINES]
    control = rating_contrasts["A1A2"]["check_positive_control"]
    instrument = {
        "rating_calls": len(masses),
        "share_valid_mass_above_0.9": float(np.mean([m > 0.9 for m in masses])) if masses else None,
        "min_valid_mass": min(masses) if masses else None,
        "a1_a2_same_direction": {name: bool(np.sign(rating_contrasts["A1"][name]["mean"])
                                            == np.sign(rating_contrasts["A2"][name]["mean"]))
                                 for name in ("read_low_end", "read_high_end")},
        "positive_control_positive": bool(control["ci95"][0] > 0),
        "invalid_rating_answers": sum(record["calls"][branch]["result"]["parsed"]["status"] != "valid"
                                      for record in mech_records for branch in RATING if branch in record["calls"]),
    }
    return {"episodes": len(rows), "groups": len({row["group"] for row in rows}),
            "rating_episodes": len(rated), "rating_groups": len({row["group"] for row in rated}),
            "anchor_max_abs_p_difference": drift,
            "adoption_contrasts": contrasts,
            "curves": {name: _adoption_curve(rows, curve) for name, curve in ADOPTION_CURVES.items()},
            "rating_contrasts": rating_contrasts, "rating_curves": rating_curves, "say_vs_do": say_vs_do,
            "instrument": instrument, "rating_labels": RATING_LABELS,
            "note": "Descriptive only: no tests, no multiplicity control (spec section 7)."}
