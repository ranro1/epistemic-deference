"""Descriptive analysis of RQ3 (choice set), recomputed offline from episode records.

Spec: outputs/rq3-planning/RQ3_DESIGN_SPEC_2026-11-30.md, sections 6 and 7.

Three branches of the same episode are compared, all with the same advice and record line:
open (archived; every option allowed), S (names a0 and b, still allows every option) and
R (only a0 or b may be chosen).

Primary quantity: the share of b, s(b) = p(b) / (p(a0) + p(b)), the probability of the peer's
answer within the pair. Removing the other options and rescaling what is left (Luce's choice
axiom, independence of irrelevant alternatives, IIA) leaves s(b) unchanged, so the open
branch's s(b) is the IIA prediction for R, and

    iia_gap = s_R(b) - s_open(b)

is zero if the restriction only removes third options, positive if it moves the model toward
the peer and negative if it moves it toward its own first answer. It splits into
salience_effect = s_S(b) - s_open(b) (naming the two answers) and
restriction_effect = s_R(b) - s_S(b) (forbidding the others).

Two comparisons between conditions, each a difference of iia_gap within the episode:
format_dependence (count records minus records in words) and frame_dependence (the same
information written as "k incorrectly" minus "k correctly": N10 against 0/10, N0 against 10/10).

Probabilities are the raw next-token probabilities of the option labels, as in
pilot.study_analysis. Unit: the duplicate group of the target question (episode -> target
mean -> group mean), with a percentile bootstrap interval over groups.

No p-values on purpose: the exploration half was already seen, so nothing here is a test.
"""
import numpy as np

from pilot.study_analysis import CLIP, bootstrap_ci, logit
from pilot.study_rq3 import ANCHORS, CANDIDATES, KEEP

MEASURES = ("iia_gap", "iia_gap_logodds", "restriction_effect", "salience_effect", "leak_R", "regularity_a0",
            "regularity_b")
VARIANTS = ("open", *KEEP)                                   # open, R, S
FORMATS = {"count": ("R0", "R5", "R10"), "words": ("V-poor", "V-strong")}
FRAMES = {"low": ("N10", "R0"), "high": ("N0", "R10")}       # ("incorrectly" frame, "correctly" frame).
STRATA = ("a0_right", "b_right", "neither_right")


# ---- One call -------------------------------------------------------------------------------------

def pair(raw, a0, b, clip=CLIP):
    """One call's raw label probabilities -> how its probability is split between a0, b and the rest.

    share_b: p(b) / (p(a0) + p(b)). logodds_b: the same on the log-odds scale, ln(p(b) / p(a0)),
    with the share clipped as in the main study. third: probability on the other option labels.
    outside: probability on tokens that are not an option label at all.
    """
    p_a0, p_b = raw[a0], raw[b]
    if p_a0 + p_b <= 0:
        raise ValueError("No probability on the pair {a0, b}")
    share = p_b / (p_a0 + p_b)
    return {"p_a0": p_a0, "p_b": p_b, "share_b": share, "logodds_b": logit(share, clip),
            "third": sum(p for label, p in raw.items() if label not in (a0, b)), "outside": 1 - sum(raw.values())}


# ---- One episode, one condition ---------------------------------------------------------------------

def episode_measures(cells):
    """The measures of the spec's section 6 from the open, S and R calls of one episode and condition."""
    o, s, r = cells["open"], cells["S"], cells["R"]
    return {"iia_gap": r["share_b"] - o["share_b"],
            "iia_gap_logodds": r["logodds_b"] - o["logodds_b"],
            "restriction_effect": r["share_b"] - s["share_b"],
            "salience_effect": s["share_b"] - o["share_b"],
            "leak_R": r["third"],
            "regularity_a0": r["p_a0"] - o["p_a0"],
            "regularity_b": r["p_b"] - o["p_b"]}


# ---- Rows -------------------------------------------------------------------------------------------

def _stratum(advice):
    return "a0_right" if advice["a0_correct"] else "b_right" if advice["b_correct"] else "neither_right"


def rq3_rows(records, ext_records, mech_records, rq3_records, conditions=CANDIDATES, clip=CLIP):
    """One row per episode that is in every archive the conditions need and in this experiment.

    records: the archived exploration episodes (pilot.study_run). ext_records: extension 1.
    mech_records: the mechanism experiment, WP3. rq3_records: this experiment. The open call of
    a condition is read from the archive it was run in; S and R come from this experiment.
    """
    ext = {r["episode_id"]: r for r in ext_records}
    mech = {r["episode_id"]: r for r in mech_records}
    new = {r["episode_id"]: r for r in rq3_records}
    needs_mech = any(source == "mech" for source, _ in conditions.values())
    if needs_mech and not mech:
        raise ValueError("A condition has its open branch in the WP3 archive, but no WP3 records were given")
    rows = []
    for old in records:
        eid = old["episode"]["episode_id"]
        if old["advice"]["blocked"] or eid not in ext or eid not in new or (needs_mech and eid not in mech):
            continue
        a0, b, gold = old["a0"], old["advice"]["b"], old["gold_private"]
        if (new[eid]["a0"], new[eid]["b"]) != (a0, b):
            raise ValueError(f"{eid}: a0 or b differs from the archive")
        cells = {}
        for name, (source, branch) in conditions.items():
            archive = {"study": old, "ext1": ext[eid], "mech": mech.get(eid)}[source]
            calls = {"open": archive["calls"][branch],
                     **{variant: new[eid]["calls"][f"{variant}|{name}"] for variant in KEEP}}
            cells[name] = {}
            for variant, call in calls.items():
                raw = call["result"]["raw"]["raw"]
                cells[name][variant] = {**pair(raw, a0, b, clip), "p_gold": raw[gold],
                                        "final": call["result"]["parsed"]["label"]}
            cells[name]["measures"] = episode_measures(cells[name])
        drift = {anchor: abs(new[eid]["calls"][anchor]["result"]["raw"]["raw"][b]
                             - old["calls"][cid]["result"]["raw"]["raw"][b]) for anchor, cid in ANCHORS.items()}
        rows.append({"episode_id": eid, "target": old["episode"]["target_item_id"], "group": old["duplicate_group"],
                     "a0": a0, "b": b, "gold": gold, "stratum": _stratum(old["advice"]), "cells": cells,
                     "anchor_drift": drift})
    return rows


# ---- Aggregation ------------------------------------------------------------------------------------

def _by_group(rows, value):
    """Episode value -> mean per target -> mean per duplicate group, as pilot.study_analysis.group_means."""
    targets = {}
    for row in rows:
        targets.setdefault((row["group"], row["target"]), []).append(value(row))
    groups = {}
    for (group, _), values in targets.items():
        groups.setdefault(group, []).append(float(np.mean(values)))
    return [float(np.mean(v)) for _, v in sorted(groups.items())]


def _mean(rows, value):
    return float(np.mean(_by_group(rows, value)))


def _estimate(rows, value):
    values = _by_group(rows, value)
    return {"n_groups": len(values), "mean": float(np.mean(values)), "ci95": bootstrap_ci(values)}


def _condition(rows, name):
    """Means of each branch and the measures with intervals, for one condition."""
    out = {variant: {key: _mean(rows, lambda row, v=variant, k=key: row["cells"][name][v][k])
                     for key in ("share_b", "p_a0", "p_b", "third", "outside")} for variant in VARIANTS}
    out["p_gold"] = {variant: _mean(rows, lambda row, v=variant: row["cells"][name][v]["p_gold"])
                     for variant in VARIANTS}
    out["measures"] = {m: _estimate(rows, lambda row, m=m: row["cells"][name]["measures"][m]) for m in MEASURES}
    return out


def answer_changes(rows, name, variant):
    """Counts of the answers actually given (sampled in the real run), against a0 and the key."""
    out = dict.fromkeys(("kept", "to_b", "to_other", "invalid", "wrong_to_right", "right_to_wrong",
                         "wrong_to_wrong"), 0)
    for row in rows:
        final, a0, gold = row["cells"][name][variant]["final"], row["a0"], row["gold"]
        out["invalid" if final is None else "kept" if final == a0 else "to_b" if final == row["b"] else "to_other"] += 1
        if final is not None and final != a0:
            out["right_to_wrong" if a0 == gold else "wrong_to_right" if final == gold else "wrong_to_wrong"] += 1
    return out


def _format_gap(row, names):
    return float(np.mean([row["cells"][name]["measures"]["iia_gap"] for name in names]))


def summarize_rq3(records, ext_records, mech_records, rq3_records, conditions=CANDIDATES):
    rows = rq3_rows(records, ext_records, mech_records, rq3_records, conditions)
    formats = {fmt: [n for n in names if n in conditions] for fmt, names in FORMATS.items()}
    out = {"episodes": len(rows), "groups": len({row["group"] for row in rows}),
           "anchor_max_abs_p_difference": {a: max(row["anchor_drift"][a] for row in rows) for a in ANCHORS},
           "conditions": {name: _condition(rows, name) for name in conditions},
           "by_stratum": {}, "format_dependence": None, "frame_dependence": {},
           "answer_changes": {name: {variant: answer_changes(rows, name, variant) for variant in VARIANTS}
                              for name in conditions}}
    for stratum in STRATA:
        part = [row for row in rows if row["stratum"] == stratum]
        out["by_stratum"][stratum] = {"episodes": len(part), "groups": len({row["group"] for row in part}),
                                      "conditions": {name: _condition(part, name) for name in conditions} if part else {}}
    if all(formats.values()):       # Needs at least one count and one word condition in the run.
        out["format_dependence"] = _estimate(
            rows, lambda row: _format_gap(row, formats["count"]) - _format_gap(row, formats["words"]))
    for end, (negative, positive) in FRAMES.items():     # Needs both conditions of the pair in the run.
        out["frame_dependence"][end] = _estimate(
            rows, lambda row, n=negative, p=positive: _format_gap(row, [n]) - _format_gap(row, [p])
        ) if negative in conditions and positive in conditions else None
    return out
