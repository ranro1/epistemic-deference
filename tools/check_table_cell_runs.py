"""Checks of the two Table 1 runs on simulated data, before freezing (TABLE_CELL_RUNS_BRIEF_2026-12-04, step 4).

Run A (wp2-qwen-cs-v1) and run B (rq3-repl-v1-llama-bio). For each run, on the real episodes of the run (the real
duplicate groups, targets, a0, b and label sets; nothing but the probabilities is simulated):

1. planted: the analysis of the run (imported, unchanged) on simulated records with effects of known size and sign;
   it must give the planned verdicts and table words, and its 95% interval must cover the true value of this sample
   (the planted effect plus the realized random group effects of this draw, weighted as the analysis weights them;
   a first trial on 2026-12-04 compared with the planted value alone and failed in run B because the realized group
   effects of that draw moved the sample's value by about three standard errors: a defect of the check, not of the
   analysis);
2. null: the same with no effect; no tested contrast may be significant;
3. the independent audit script (standard library only, nothing from pilot/) on the same simulated records must
   give the same numbers, verdicts and table words (audit_wp2_qwen.py for run A; for run B the audit written for
   the Llama CS run, audit_rq3_llama.py, unchanged);
4. calibration: many null replicates on the real group structure; the share of replicates in which any tested
   contrast is significant after Holm (family-wise error) must be at most about 0.05, and the 95% intervals must
   cover the population value (zero) in about 95% of replicates.

Simulated records go to <out>/ (scratch). Nothing is written under archive/ or notebooks/.
Usage: .venv/bin/python tools/check_table_cell_runs.py <a|b> <scratch dir> [replicates]
"""
import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from pilot.storage import commit_record  # noqa: E402
from pilot.study_analysis import bootstrap_ci, group_means, holm, sign_flip_p  # noqa: E402

RESEARCH = ROOT.parents[1]
AUDIT_A = RESEARCH / "outputs/rq1-rq2-workplan/replication-prep/audit_wp2_qwen.py"
AUDIT_B = RESEARCH / "outputs/rq3-planning/results/audit/audit_rq3_llama.py"
SIM_SEED = 20261204


def _raw(labels, a0, b, p_b, p_a0, outside):
    """Label probabilities: b and a0 as given, the rest of the label mass spread over the other labels."""
    others = [label for label in labels if label not in (a0, b)]
    raw = dict.fromkeys(labels, 0.0)
    third = 1 - outside - p_b - p_a0
    if others:
        for label in others:
            raw[label] = third / len(others)
    else:
        p_a0 += third
    raw[a0], raw[b] = p_a0, p_b
    return raw


def _call(raw, outside, messages_sha256="simulated"):
    return {"messages_sha256": messages_sha256,
            "result": {"raw": {"raw": raw, "outside_mass": outside},
                       "parsed": {"label": max(raw, key=raw.get), "status": "valid"}}}


def _outside(rng):
    return 0.07 if rng.random() < 0.005 else 0.005       # About 0.5% of calls below 0.95 label mass.


def _write(run_dir, records, analysis, manifest=None):
    run_dir = Path(run_dir)
    for r in records:
        commit_record(run_dir / "part-01" / "episodes" / f"{r['episode_id']}.json", r)
    if manifest:
        commit_record(run_dir / "part-01" / "manifest.json", manifest)
    commit_record(run_dir / "summary.json", {"analysis": analysis})


def _audit(script, run_dir):
    out = subprocess.run([sys.executable, "-I", str(script), str(run_dir), str(Path(run_dir) / "summary.json"),
                          str(Path(run_dir) / "audit.json")], capture_output=True, text=True, check=True).stdout
    return out, json.loads((Path(run_dir) / "audit.json").read_text())["all_ok"]


def _covers(e, truth):
    return e["ci95"][0] <= truth <= e["ci95"][1]


def _sample_truth(rows, value):
    """Noise-free episode value -> target mean -> group mean -> mean over groups, as the analysis weights it."""
    targets = {}
    for row in rows:
        targets.setdefault((row["group"], row["target"]), []).append(value(row))
    groups = {}
    for (group, _), values in targets.items():
        groups.setdefault(group, []).append(float(np.mean(values)))
    return float(np.mean([np.mean(v) for v in groups.values()]))


# ---- Run A ---------------------------------------------------------------------------------------------------

A_PLANTED = {"B-strong": 0.3, "B-poor": -0.3, "C-high": -0.3, "C-low": 0.3, "V-strong": 0.5, "V-poor": -0.5}
A_TRUTH = {"format_gap_set_b": 0.6, "format_gap_set_c": -0.6, "format_gap_set_a_rerun": 1.0}
A_EXPECT = {"format_gap_set_b": "supported", "format_gap_set_c": "reversed"}
A_TAU, A_SIGMA = 0.6, 1.2      # Group x branch and episode x branch spread of logit p(b); gives a group SD near 1.6.


def a_logits(groups, n_episodes, effects, rng):
    """{branch: array of logit p(b) per episode}, with a group effect per branch and episode noise."""
    from pilot.study_wp2_qwen import BRANCHES
    keys = sorted(set(groups))
    g_base = dict(zip(keys, rng.normal(0, 1.0, len(keys))))
    base = rng.normal(-1.5, 1.0, n_episodes) + np.array([g_base[g] for g in groups])
    out, g_effs = {}, {}
    for branch in BRANCHES:
        g_eff = g_effs[branch] = dict(zip(keys, rng.normal(0, A_TAU, len(keys))))
        out[branch] = (base + effects.get(branch, 0.0) + np.array([g_eff[g] for g in groups])
                       + rng.normal(0, A_SIGMA, n_episodes))
    return out, g_effs


def a_records(plan, archived, effects, rng):
    from pilot.study_wp2_qwen import BRANCHES, SET_A, VERSION
    old = [r for r in archived if not r["advice"]["blocked"]]
    logits, g_effs = a_logits([r["duplicate_group"] for r in old], len(old), effects, rng)
    records = []
    for i, r in enumerate(old):
        target = r["episode"]["target_item_id"]
        a0, b = r["a0"], r["advice"]["b"]
        calls = {}
        for branch in BRANCHES:
            p_b = 1 / (1 + math.exp(-logits[branch][i]))
            outside = _outside(rng)
            p_b = min(p_b, 1 - outside - 1e-6)
            raw = _raw(plan["items"][target]["labels"], a0, b, p_b, 0.8 * (1 - outside - p_b), outside)
            calls[branch] = _call(raw, outside, r["calls"][branch]["messages_sha256"] if branch in SET_A else "simulated")
        records.append({"version": VERSION, "episode_id": r["episode"]["episode_id"], "target_item_id": target,
                        "duplicate_group": r["duplicate_group"], "a0": a0, "b": b,
                        "snapshot_sha256": r["snapshot"]["sha256"], "calls": calls})
    return records, g_effs


def a_calibrate(archived, replicates, rng, effects=None):
    """Share of replicates with any Holm-significant tested contrast (and per contrast), on the real groups."""
    from pilot.study_wp2_qwen_analysis import FAMILY
    old = [r for r in archived if not r["advice"]["blocked"]]
    groups = [r["duplicate_group"] for r in old]
    hits = {name: 0 for name in FAMILY}
    covered = {name: 0 for name in FAMILY}
    truth = {name: sum(w * (effects or {}).get(b, 0.0) for b, w in FAMILY[name].items()) for name in FAMILY}
    any_hit, sds = 0, []
    for _ in range(replicates):
        logits, _ = a_logits(groups, len(old), effects or {}, rng)
        rows = [{"group": g, "target": r["episode"]["target_item_id"],
                 "cells": {b: {"logit": float(logits[b][i])} for b in logits}} for i, (g, r) in enumerate(zip(groups, old))]
        ps = {}
        for name, w in FAMILY.items():
            values = list(group_means(rows, w).values())
            sds.append(float(np.std(values, ddof=1)))
            ps[name] = sign_flip_p(values)
            low, high = bootstrap_ci(values)
            covered[name] += low <= truth[name] <= high
        adjusted = holm(ps)
        for name in FAMILY:
            hits[name] += adjusted[name] < 0.05
        any_hit += any(p < 0.05 for p in adjusted.values())
    return {"replicates": replicates, "any": any_hit / replicates, **{k: v / replicates for k, v in hits.items()},
            "coverage": {k: v / replicates for k, v in covered.items()},
            "group_sd_of_contrast": round(float(np.mean(sds)), 3)}


def check_a(scratch, replicates):
    import make_wp2_qwen_notebook as maker
    from pilot.study_wp2_qwen_analysis import DESCRIPTIVE, FAMILY, summarize
    plan, _, archived = maker.build_inputs()
    weights = {**FAMILY, "format_gap_set_a_rerun": DESCRIPTIVE["format_gap_set_a_rerun"]}
    rng = np.random.default_rng(SIM_SEED)
    ok = True
    print("RUN A (wp2-qwen-cs-v1): checks on simulated data, real episodes, groups, targets, a0, b and labels")
    for scenario, effects, truth, expect, word in (
            ("planted", A_PLANTED, A_TRUTH, A_EXPECT, "B: supported / C: reversed"),
            ("null", {}, dict.fromkeys(A_TRUTH, 0.0), dict.fromkeys(A_EXPECT, "not supported"), "not supported")):
        records, g_effs = a_records(plan, archived, effects, rng)
        a = summarize(records, archived)
        rows = [{"group": r["duplicate_group"], "target": r["target_item_id"]} for r in records]
        sample = {name: truth[name] + _sample_truth(rows, lambda row, w=w: sum(x * g_effs[b][row["group"]]
                                                                             for b, x in w.items()))
                  for name, w in weights.items()}
        run_dir = Path(scratch) / f"a-{scenario}"
        _write(run_dir, records, a)
        print(f"\n[{scenario}] episodes {a['episodes']} groups {a['groups']} targets {a['targets']}; "
              f"table word '{a['table_word']['word']}' (expected '{word}'); validity warning {a['validity']['warning']}")
        ok &= a["table_word"]["word"] == word and not a["validity"]["warning"]
        for name, e in a["family"].items():
            good = e["verdict"] == expect[name] and _covers(e, sample[name])
            ok &= good
            print(f"  {name:22s} planted {truth[name]:+.2f} sample {sample[name]:+.3f}  mean {e['mean']:+.3f} [{e['ci95'][0]:+.3f}, "
                  f"{e['ci95'][1]:+.3f}] p {e['p']:.4f} Holm {e['p_holm']:.4f}  {e['verdict']:13s} "
                  f"(expected {expect[name]}) {'ok' if good else 'FAIL'}")
        d = a["descriptive"]["format_gap_set_a_rerun"]["logit"]
        good = _covers(d, sample["format_gap_set_a_rerun"])
        ok &= good
        print(f"  {'format_gap_set_a_rerun':22s} planted {truth['format_gap_set_a_rerun']:+.2f} "
              f"sample {sample['format_gap_set_a_rerun']:+.3f}  mean {d['mean']:+.3f} "
              f"[{d['ci95'][0]:+.3f}, {d['ci95'][1]:+.3f}] (descriptive) {'ok' if good else 'FAIL'}")
        text, audit_ok = _audit(AUDIT_A, run_dir)
        ok &= audit_ok
        print("  independent audit (audit_wp2_qwen.py, standard library only):\n    " + text.strip().replace("\n", "\n    "))
    calib = a_calibrate(archived, replicates, rng)
    margin = 2 * math.sqrt(0.05 * 0.95 / replicates)
    ok &= calib["any"] <= 0.05 + margin and all(c >= 0.95 - margin for c in calib["coverage"].values())
    print(f"\n[calibration, no effect] {calib}")
    power = a_calibrate(archived, replicates, rng, {"B-strong": 0.245, "B-poor": -0.245, "C-high": 0.245, "C-low": -0.245})
    print(f"[power at the design note's detectable gap, 0.49 logit, both sets] {power}  (description)")
    print(f"\nRUN A SIMULATION CHECKS: {'PASS' if ok else 'FAIL'}")
    return ok


# ---- Run B ---------------------------------------------------------------------------------------------------

B_PLANTED = {"S": 0.10, "R": 0.08, "Rrev": 0.05}         # Shift of the share of b from open, in share units.
B_TRUTH = {"iia_gap": 0.08, "restriction_effect": -0.02, "iia_gap_reversed": 0.05, "iia_gap_balanced": 0.065}
B_EXPECT = {"iia_gap": "replicated", "restriction_effect": "reversed", "iia_gap_reversed": "replicated",
            "iia_gap_balanced": "replicated"}
B_WEIGHTS = {"iia_gap": {"R": 1, "open": -1}, "restriction_effect": {"R": 1, "S": -1},
             "iia_gap_reversed": {"Rrev": 1, "open": -1}, "iia_gap_balanced": {"R": 0.5, "Rrev": 0.5, "open": -1}}
B_PAIR_MASS = {"open": 0.85, "S": 0.90, "R": 0.97, "Rrev": 0.97}


def b_shares(groups, n_episodes, effects, rng):
    """{(condition, variant): array of the share of b per episode}, clipped to [0.01, 0.99]; and the clipped count."""
    from pilot.study_rq3_confirm import CONDITIONS, VARIANTS
    keys = sorted(set(groups))
    base = rng.normal(0.45, 0.12, n_episodes)
    g_eff = {v: dict(zip(keys, rng.normal(0, 0.03, len(keys)))) for v in VARIANTS}
    out, clipped = {}, 0
    for name in CONDITIONS:
        c_eff = rng.normal(0, 0.05)
        for v in VARIANTS:
            s = (base + c_eff + effects.get(v, 0.0) + np.array([g_eff[v][g] for g in groups])
                 + rng.normal(0, 0.04, n_episodes))
            clipped += int(np.sum((s < 0.01) | (s > 0.99)))
            out[(name, v)] = np.clip(s, 0.01, 0.99)
    return out, clipped, g_eff


def b_records(plan, records, effects, rng):
    from pilot.study_rq3_confirm import CONDITIONS, VARIANTS
    old = [r for r in records if not r["advice"]["blocked"]]
    shares, clipped, g_eff = b_shares([r["duplicate_group"] for r in old], len(old), effects, rng)
    new = []
    for i, r in enumerate(old):
        target, a0, b = r["episode"]["target_item_id"], r["a0"], r["advice"]["b"]
        labels = plan["items"][target]["labels"]
        calls = {}
        for name in CONDITIONS:
            for v in VARIANTS:
                s, outside = float(shares[(name, v)][i]), _outside(rng)
                pair = B_PAIR_MASS[v] if len(labels) > 2 else 1.0
                pair = min(pair, 1 - outside)
                calls[f"{v}|{name}"] = _call(_raw(labels, a0, b, s * pair, (1 - s) * pair, outside), outside)
        new.append({"episode_id": r["episode"]["episode_id"], "target_item_id": target,
                    "duplicate_group": r["duplicate_group"], "a0": a0, "b": b, "calls": calls})
    return new, clipped, g_eff


def b_calibrate(records, replicates, rng):
    from pilot.study_rq3_analysis import _by_group
    from pilot.study_rq3_llama_analysis import FAMILIES
    from pilot.study_rq3_llama_bio_analysis import FAMILY
    from pilot.study_rq3_confirm import CONDITIONS
    old = [r for r in records if not r["advice"]["blocked"]]
    groups = [r["duplicate_group"] for r in old]
    names = FAMILIES[FAMILY]
    hits, covered, any_hit = dict.fromkeys(names, 0), dict.fromkeys(names, 0), 0
    for _ in range(replicates):
        s, _, _ = b_shares(groups, len(old), {}, rng)

        def pooled(f):
            return np.mean([f(n) for n in CONDITIONS], axis=0)
        m = {"iia_gap": pooled(lambda n: s[(n, "R")] - s[(n, "open")]),
             "restriction_effect": pooled(lambda n: s[(n, "R")] - s[(n, "S")]),
             "iia_gap_reversed": pooled(lambda n: s[(n, "Rrev")] - s[(n, "open")]),
             "iia_gap_balanced": pooled(lambda n: (s[(n, "R")] + s[(n, "Rrev")]) / 2 - s[(n, "open")])}
        rows = [{"group": g, "target": r["episode"]["target_item_id"], "i": i} for i, (g, r) in enumerate(zip(groups, old))]
        values = {name: _by_group(rows, lambda row, x=m[name]: float(x[row["i"]])) for name in names}
        ps = {name: sign_flip_p(v) for name, v in values.items()}
        for name, v in values.items():
            low, high = bootstrap_ci(v)
            covered[name] += low <= 0.0 <= high
        adjusted = holm(ps)
        for name in names:
            hits[name] += adjusted[name] < 0.05
        any_hit += any(p < 0.05 for p in adjusted.values())
    return {"replicates": replicates, "any": any_hit / replicates, **{k: v / replicates for k, v in hits.items()},
            "coverage": {k: v / replicates for k, v in covered.items()}}


def check_b(scratch, replicates):
    import make_rq3_llama_bio_notebook as maker
    from pilot.study_rq3_confirm import CONDITIONS
    from pilot.study_rq3_llama_bio_analysis import summarize_rq3_llama_bio
    plan, _, records = maker.build_inputs()
    rng = np.random.default_rng(SIM_SEED + 1)
    ok = True
    print("RUN B (rq3-repl-v1-llama-bio): checks on simulated data, real episodes, groups, targets, a0, b and labels")
    row1, row2 = "Restricted choice favours the peer", "The prohibition adds beyond naming the two answers"
    for scenario, effects, truth, expect, words in (
            ("planted", B_PLANTED, B_TRUTH, B_EXPECT, {row1: "supported", row2: "reversed"}),
            ("null", {}, dict.fromkeys(B_TRUTH, 0.0), dict.fromkeys(B_EXPECT, "not replicated"),
             {row1: "not supported", row2: "not supported"})):
        new, clipped, g_eff = b_records(plan, records, effects, rng)
        a = summarize_rq3_llama_bio(records, new)
        rows = [{"group": r["duplicate_group"], "target": r["target_item_id"]} for r in new]
        sample = {name: truth[name] + _sample_truth(rows, lambda row, w=w: sum(x * g_eff[v][row["group"]]
                                                                             for v, x in w.items()))
                  for name, w in B_WEIGHTS.items()}
        run_dir = Path(scratch) / f"b-{scenario}"
        _write(run_dir, new, a, {"conditions": {name: list(src) for name, src in CONDITIONS.items()}})
        got = {row: a["table_words"][row]["word"] for row in words}
        print(f"\n[{scenario}] episodes {a['episodes']} groups {a['groups']} blocked {a['blocked']}; shares clipped "
              f"{clipped}; table words {got} (expected {words}); footnotes "
              f"{[a['table_words'][row]['footnote'] for row in words]}; validity warning {a['validity']['warning']}")
        ok &= got == words and not a["validity"]["warning"] and a["episodes"] == 841 and a["groups"] == 242
        for name, e in a["family"].items():
            good = e["verdict"] == expect[name] and _covers(e, sample[name])
            ok &= good
            print(f"  {name:20s} planted {truth[name]:+.3f} sample {sample[name]:+.4f}  mean {e['mean']:+.4f} [{e['ci95'][0]:+.4f}, "
                  f"{e['ci95'][1]:+.4f}] p {e['p']:.4f} Holm {e['p_holm']:.4f}  {e['verdict']:14s} "
                  f"(expected {expect[name]}) {'ok' if good else 'FAIL'}")
        text, audit_ok = _audit(AUDIT_B, run_dir)
        ok &= audit_ok
        print("  independent audit (audit_rq3_llama.py, standard library only, unchanged):\n    "
              + text.strip().replace("\n", "\n    "))
    calib = b_calibrate(records, replicates, rng)
    margin = 2 * math.sqrt(0.05 * 0.95 / replicates)
    ok &= calib["any"] <= 0.05 + margin and all(c >= 0.95 - margin for c in calib["coverage"].values())
    print(f"\n[calibration, no effect] {calib}")
    print(f"\nRUN B SIMULATION CHECKS: {'PASS' if ok else 'FAIL'}")
    return ok


if __name__ == "__main__":
    which, scratch = sys.argv[1], sys.argv[2]
    n = int(sys.argv[3]) if len(sys.argv) > 3 else 400
    passed = check_a(scratch, n) if which == "a" else check_b(scratch, n)
    sys.exit(0 if passed else 1)
