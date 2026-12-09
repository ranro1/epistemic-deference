"""Descriptive analysis of exploration extension 1.

Same measure and unit as pilot.study_analysis: the paired difference in logit
p(b), averaged episode -> target -> duplicate group, with a bootstrap interval
over groups. Percentage points and argmax adoption are reported beside it.

No p-values on purpose: this half was already looked at and the branches were
chosen from what it showed, so nothing here is a test. The numbers say where to
aim the confirmation.
"""
import numpy as np

from pilot.study_analysis import CLIP, episode_rows, estimate, group_means, logit
from pilot.study_ext import ANCHORS, BRANCHES

OLD_RECORDS = ("R2-none", "R4-none", "R8-none", "R10-none")
CONTRASTS = {
    # Must be zero: the anchors against the archived branches.
    "anchor_bare": {"A-BARE": 1, "BARE": -1},
    "anchor_r2": {"A-R2": 1, "R2-none": -1},
    "anchor_r10": {"A-R10": 1, "R10-none": -1},
    # Presence: does a line without accuracy information move A as a record line does?
    "notrep_minus_bare": {"F-notrep": 1, "A-BARE": -1},
    "neutral_minus_bare": {"F-neutral": 1, "A-BARE": -1},
    "records_minus_notrep": {**dict.fromkeys(OLD_RECORDS, .25), "F-notrep": -1},
    "records_minus_neutral": {**dict.fromkeys(OLD_RECORDS, .25), "F-neutral": -1},
    # Below chance.
    "r0_minus_bare": {"R0": 1, "A-BARE": -1},
    "r0_minus_notrep": {"R0": 1, "F-notrep": -1},
    "r2_minus_r0": {"A-R2": 1, "R0": -1},
    "r10_minus_r0": {"A-R10": 1, "R0": -1},
    # Level of the record, in each format.
    "count_10_minus_2": {"A-R10": 1, "A-R2": -1},
    "percent_100_minus_20": {"P100": 1, "P20": -1},
    "percent_20_minus_0": {"P20": 1, "P0": -1},
    "words_strong_minus_poor": {"V-strong": 1, "V-poor": -1},
    "chance_10_minus_2": {"C10": 1, "C2": -1},
    "wording_10_minus_2": {"W10": 1, "W2": -1},
    "order_10_minus_2": {"O10": 1, "O2": -1},
    # Does the format change how a poor record is read?
    "percent20_minus_count2": {"P20": 1, "A-R2": -1},
    "percent0_minus_count0": {"P0": 1, "R0": -1},
    "poor_minus_count2": {"V-poor": 1, "A-R2": -1},
    "poor_minus_bare": {"V-poor": 1, "A-BARE": -1},
    "chance2_minus_count2": {"C2": 1, "A-R2": -1},
    "wording2_minus_count2": {"W2": 1, "A-R2": -1},
    "order2_minus_count2": {"O2": 1, "A-R2": -1},
}


def merged_rows(records, ext_records, clip=CLIP):
    """The archived rows with the extension's branches added to each episode's cells."""
    ext = {r["episode_id"]: r for r in ext_records}
    rows = []
    for row in episode_rows(records, clip):
        record = ext.get(row["episode_id"])
        if record is None:
            continue
        b = record["b"]
        for branch in BRANCHES:
            res = record["calls"][branch]["result"]
            raw = res["raw"]["raw"]
            row["cells"][branch] = {"p": raw[b], "logit": logit(raw[b], clip),
                                    "adopt_argmax": int(max(raw, key=raw.get) == b), "q": res["sampling"][b],
                                    "final": res["parsed"]["label"]}
        rows.append(row)
    return rows


def summarize_ext(records, ext_records):
    rows = merged_rows(records, ext_records)
    cids = sorted({cid for row in rows for cid in row["cells"]})
    cells = {cid: {m: float(np.mean(list(group_means(rows, {cid: 1}, m).values())))
                   for m in ("adopt_argmax", "p", "logit")} for cid in cids}
    contrasts = {}
    for name, weights in CONTRASTS.items():
        contrasts[name] = dict(estimate(rows, weights),
                               percentage_points=estimate(rows, weights, metric="p"),
                               adoption=estimate(rows, weights, metric="adopt_argmax"))
    drift = {branch: max(abs(row["cells"][branch]["p"] - row["cells"][cid]["p"]) for row in rows)
             for branch, cid in ANCHORS.items()}
    return {"episodes": len(rows), "groups": len({row["group"] for row in rows}),
            "anchor_max_abs_p_difference": drift, "cells": cells, "contrasts": contrasts}
