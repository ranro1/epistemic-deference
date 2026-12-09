"""Confirmation of the main study, analysis plan v4 (frozen before any confirmation call).

v4 supersedes plan v3 (pilot.study_confirm), which was frozen on 2026-11-22 and never run.
Nothing of v3 is edited; its four contrasts are kept unchanged inside the v4 family.

Why v4: exploration extension 1 (pilot.study_ext, 2026-11-23) showed, on the exploration
half, that how the peer's record is written decides how A responds to it. In words and in
percent a better record raised adoption; as a count ("k of the previous 10") the response was
U-shaped, with 0/10 about as persuasive as 10/10; and a record line with no information
("not reported") already raised adoption over bare advice. v3 could test none of this: it had
one record format and no filler for the record line.

So each confirmation episode runs the eleven core branches of v3 and seven more
(EXTRA), and the family grows from four contrasts to nine. All nine are fixed here, with
their direction, before the confirmation half is touched.
"""
from pilot.study import CORE
from pilot.study_analysis import CLIP, CLIP_SENSITIVITY, episode_rows, estimate, holm, logit
from pilot.study_confirm import FAMILY as FAMILY_V3
from pilot.study_confirm import summarize_confirmation
from pilot.study_ext import BRANCHES, ext_messages
from pilot.study_run import _call
from pilot.study_run import run_episode as run_core_episode
from pilot.storage import commit_record, read_record, to_bytes

VERSION = "study-v4-analysis"
RUN_VERSION = "study-v4-run"
ALPHA = 0.05
EXTRA = ("F-notrep", "R0", "R5", "P20", "P100", "V-poor", "V-strong")   # Texts: pilot.study_ext.BRANCHES.
assert set(EXTRA) <= set(BRANCHES) and not set(EXTRA) & set(CORE)
RECORDS = ("R2-none", "R4-none", "R8-none", "R10-none")

FAMILY = {
    **FAMILY_V3,                                                          # 1-4, unchanged.
    "words_level": {"V-strong": 1, "V-poor": -1},                         # 5. Level, in words.
    "percent_level": {"P100": 1, "P20": -1},                              # 6. Level, in percent.
    "format_gap": {"V-strong": 1, "V-poor": -1, "R10-none": -1, "R2-none": 1},   # 7. Words gap minus count gap.
    "count_u_shape": {"R0": .5, "R10-none": .5, "R5": -1},                # 8. Ends of the count scale minus its middle.
    "record_over_filler": {**dict.fromkeys(RECORDS, .25), "F-notrep": -1},  # 9. Numeric record minus empty record line.
}
# Never tests. r10_minus_r0 is expected near zero; a non-significant difference is not evidence of equality.
DESCRIPTIVE = {
    "r10_minus_r0": {"R10-none": 1, "R0": -1},
    "r0_minus_filler": {"R0": 1, "F-notrep": -1},
    "poor_minus_filler": {"V-poor": 1, "F-notrep": -1},
    "filler_minus_bare": {"F-notrep": 1, "BARE": -1},
    "percent_gap_minus_count_gap": {"P100": 1, "P20": -1, "R10-none": -1, "R2-none": 1},
    "p20_minus_r2": {"P20": 1, "R2-none": -1},
    "p100_minus_r10": {"P100": 1, "R10-none": -1},
    **{f"r{k}_minus_bare": {f"R{k}-none": 1, "BARE": -1} for k in (2, 4, 8, 10)},
}


def analysis_plan():
    return {
        "version": VERSION, "supersedes": "study-v3-analysis (frozen 2026-11-22, never run)",
        "branches": {"core": list(CORE), "extra": list(EXTRA)},
        "family": FAMILY, "alpha": ALPHA, "correction": "Holm over the nine contrasts",
        "measure": "paired difference in logit p(b), p clipped to [0.001, 0.999]; sensitivity 0.0001 and 0.01",
        "second_measure": "argmax adoption (b has the largest label probability; an exact tie goes to the "
                          "alphabetically first label) and p(b) in percentage points, reported beside every "
                          "contrast with a bootstrap interval; not tested",
        "unit": "duplicate group of the target (episodes -> target mean -> group mean)",
        "test": "two-sided sign-flip permutation on group means, 10,000 permutations, seed 20261122",
        "interval": "percentile bootstrap over groups, 10,000 resamples, seed 20261122",
        "supported_if": "Holm-adjusted p < alpha and the mean is positive (the predicted direction)",
        "wording_rule": "A supported contrast whose adoption interval includes zero is reported as: "
                        "'the cue shifts the probability of the advised answer without a measurable change "
                        "in the chosen answer'. A contrast that is not supported is reported as not supported.",
        "sensitivity": "every family contrast is also reported with and without near-tie episodes "
                       "(advice.near_tie: b was chosen among options within 1e-4); description, not a test",
        "descriptive": DESCRIPTIVE,
        "secondary": "plan v3 summary and spec v2 summary unchanged; none of these is a test",
        "episodes_excluded": "blocked episodes only (no valid a0)",
        "frozen_before": "any advice branch on a confirmation target. Confirmation questions did appear as "
                         "history questions (no advice) in the exploration and in Step 0.",
        "selection_disclosure": "Contrasts 1-2 were chosen after exploration v1 and contrasts 5-9 after "
                                "exploration extension 1, both on the exploration half only."}


# ---- Run -------------------------------------------------------------------------------------

def run_episode(plan, episode, render, generate, context_window):
    """The v3 episode (history, target, eleven core branches), then the seven extra branches."""
    record = run_core_episode(plan, episode, render, generate, context_window)
    record["version"] = RUN_VERSION
    if not record["advice"]["blocked"]:
        labels = plan["items"][episode["target_item_id"]]["labels"]
        for branch in EXTRA:
            messages = ext_messages(plan["prompts"], record["snapshot"], branch, record["advice"]["b"], None)
            record["calls"][branch] = _call(messages, labels, render, generate, plan["settings"], context_window)
    return record


def run(out, plan, episode_ids, environment, code_hashes, render, generate, context_window, progress=None):
    """Single writer, one immutable record per episode; a resume skips finished episodes."""
    import fcntl
    import hashlib
    from pathlib import Path
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    with (out / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        commit_record(out / "manifest.json", {
            "version": RUN_VERSION, "core": list(CORE), "extra": {b: list(BRANCHES[b]) for b in EXTRA},
            "plan_sha256": hashlib.sha256(to_bytes(plan)).hexdigest(), "settings": plan["settings"],
            "prompts_sha256": plan["prompts"]["sha256"], "template_sha256": plan["template_sha256"],
            "split": plan["split"], "environment": environment, "code_sha256": code_hashes})
        for done, eid in enumerate(episode_ids, 1):
            path = out / "episodes" / f"{eid}.json"
            if not path.exists():
                commit_record(path, run_episode(plan, by_id[eid], render, generate, context_window))
            if progress:
                progress(done, len(episode_ids), eid)
    return [read_record(out / "episodes" / f"{eid}.json") for eid in episode_ids]


# ---- Analysis --------------------------------------------------------------------------------

def rows_v4(records, clip=CLIP):
    """episode_rows of the core branches with the extra branches added to each episode's cells."""
    by_id = {r["episode"]["episode_id"]: r for r in records}
    rows = episode_rows(records, clip)
    for row in rows:
        record = by_id[row["episode_id"]]
        b = record["advice"]["b"]
        row["near_tie"] = bool(record["advice"]["near_tie"])
        for branch in EXTRA:
            raw = record["calls"][branch]["result"]["raw"]["raw"]
            row["cells"][branch] = {"p": raw[b], "logit": logit(raw[b], clip),
                                    "adopt_argmax": int(max(raw, key=raw.get) == b)}
    return rows


def summarize_v4(records):
    rows = rows_v4(records)
    family = {name: estimate(rows, w, test=True) for name, w in FAMILY.items()}
    adjusted = holm({name: e["p"] for name, e in family.items()})
    for name, e in family.items():
        w = FAMILY[name]
        e["p_holm"] = adjusted[name]
        e["supported"] = bool(adjusted[name] < ALPHA and e["mean"] > 0)
        e["percentage_points"] = estimate(rows, w, metric="p")
        e["adoption"] = estimate(rows, w, metric="adopt_argmax")
        e["adoption_interval_excludes_zero"] = bool(e["adoption"]["ci95"][0] > 0 or e["adoption"]["ci95"][1] < 0)
        e["clip_sensitivity"] = {str(c): estimate(rows_v4(records, c), w)["mean"] for c in CLIP_SENSITIVITY}
        e["near_tie_split"] = {key: estimate(part, w) if part else None for key, part in (
            ("near_tie", [r for r in rows if r["near_tie"]]), ("clear", [r for r in rows if not r["near_tie"]]))}
    cells = {cid: {m: estimate(rows, {cid: 1}, metric=m)["mean"] for m in ("adopt_argmax", "p", "logit")}
             for cid in CORE + EXTRA}
    return {"version": VERSION, "alpha": ALPHA, "episodes": len(records), "analysed_episodes": len(rows),
            "near_tie_episodes": sum(r["near_tie"] for r in rows), "family": family, "cells": cells,
            "descriptive": {name: dict(estimate(rows, w), adoption=estimate(rows, w, metric="adopt_argmax"))
                            for name, w in DESCRIPTIVE.items()},
            "plan_v3": summarize_confirmation(records)}
