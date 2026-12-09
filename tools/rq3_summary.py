"""Recompute the RQ3 (choice set) summary from the archived records. Read-only on the archive.

Purpose: after the Colab run, check that the downloaded archive is the run that was designed
(same inputs, code, branches, GPU type; anchors reproduce the archive) and recompute every
number of the RQ3 analysis locally, from the episode records and nothing else.

Inputs: the four archives under archive/study (exploration-v1, exploration-ext1, mechanism-v1
and the RQ3 run) and the frozen design in archive/manifests/study-v2-cs-rq3.
Outputs: the summary as JSON (second argument) and a text report on standard output.

Run from the project root:
    .venv/bin/python tools/rq3_summary.py "$PWD" <output.json> [<rq3 archive directory>]
The third argument defaults to archive/study/rq3-v1; it exists so the tool can be tried on a
stand-in archive before the real one is there.
"""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from make_rq3_notebook import build_rq3_inputs  # noqa: E402
from pilot.storage import read_record, sha256_file  # noqa: E402
from pilot.study_ext import digest  # noqa: E402
from pilot.study_rq3 import ANCHORS, CANDIDATES, KEEP, VERSION, anchor_drift, branch_ids, planned_calls  # noqa: E402
from pilot.study_rq3_analysis import MEASURES, STRATA, VARIANTS, summarize_rq3  # noqa: E402

study = ROOT / "archive/study"
rq3_dir = Path(sys.argv[3]) if len(sys.argv) > 3 else study / "rq3-v1"
plan, inputs = build_rq3_inputs()
manifest = read_record(rq3_dir / "manifest.json")
design = read_record(ROOT / "archive/manifests/study-v2-cs-rq3/design.json")

checks = {}
checks["manifest version"] = manifest["version"] == VERSION == design["version"]
checks["manifest plan hash"] = manifest["plan_sha256"] == digest(plan)
checks["manifest inputs hash"] = manifest["inputs_sha256"] == digest(inputs)
checks["manifest conditions = frozen design"] = manifest["conditions"] == design["conditions"]
checks["manifest branches = frozen design"] = manifest["branches"] == design["branches"] == branch_ids()
checks["manifest keep lines = frozen design"] = manifest["keep_lines"] == design["keep_lines"] == KEEP
checks["manifest code = frozen design"] = all(manifest["code_sha256"][n + ".py"] == h
                                               for n, h in design["code_sha256"].items())
checks["local code = frozen design"] = all(sha256_file(ROOT / "pilot" / f"{n}.py") == h
                                            for n, h in design["code_sha256"].items())
checks["analysis = frozen design"] = sha256_file(ROOT / "pilot/study_rq3_analysis.py") == design["analysis_sha256"]
checks["gpu is L4"] = "L4" in (manifest["environment"].get("gpu_name") or "")

files = sorted((rq3_dir / "episodes").glob("*.json"))
rq3 = [read_record(rq3_dir / "episodes" / f"{x['episode_id']}.json") for x in inputs]
checks["one record per input episode"] = len(files) == len(inputs) == len(rq3)
# The archive writer stores every record with sorted keys, so the order of the calls in a file
# is alphabetical and says nothing about the order of execution: compare the sets of branches.
checks["branches as planned"] = all(sorted(r["calls"]) == sorted(branch_ids()) for r in rq3)
n_calls = sum(len(r["calls"]) for r in rq3)
checks["call count"] = n_calls == planned_calls(len(rq3))
checks["a0 and b match input"] = all((r["a0"], r["b"]) == (x["a0"], x["b"]) for r, x in zip(rq3, inputs))
results = [c["result"] for r in rq3 for c in r["calls"].values()]
checks["answers all valid"] = all(c["parsed"]["status"] == "valid" for c in results)
drift = anchor_drift(inputs, rq3)
checks["anchor drift zero"] = max(drift.values()) < 1e-9

by_id = {x["episode_id"] for x in inputs}
load = lambda name: [read_record(p) for p in sorted((study / name / "episodes").glob("*.json"))]  # noqa: E731
records, ext, mech = load("exploration-v1"), load("exploration-ext1"), load("mechanism-v1")
checks["archives cover the same episodes"] = ({r["episode"]["episode_id"] for r in records} == by_id
                                              == {r["episode_id"] for r in ext} == {r["episode_id"] for r in mech})

summary = summarize_rq3(records, ext, mech, rq3)
OUT.write_text(json.dumps(summary, indent=1, sort_keys=True))


def f(x, d=3):
    return "None" if x is None else f"{x:+.{d}f}"


def est(e, d=3):
    return "None" if e is None else f"{f(e['mean'], d)} [{f(e['ci95'][0], d)}, {f(e['ci95'][1], d)}]"


print("CHECKS")
for name, ok in checks.items():
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print("calls", n_calls, "largest mass outside the labels", max(c["raw"]["outside_mass"] for c in results))
print("anchor drift (runner inputs)", drift)
print("anchor drift (analysis rows)", summary["anchor_max_abs_p_difference"])
print("episodes", summary["episodes"], "groups", summary["groups"],
      "strata", {s: (summary["by_stratum"][s]["episodes"], summary["by_stratum"][s]["groups"]) for s in STRATA})

conditions = summary["conditions"]
print("\nSHARE OF b  s(b) = p(b) / (p(a0) + p(b)), mean over duplicate groups")
head = " ".join(f"{v:>6s}" for v in VARIANTS)                  # Column order follows VARIANTS: open, R, S.
print(f"  {'condition':10s} {head} | third-option mass: {head}")
for name, c in conditions.items():
    print(f"  {name:10s} " + " ".join(f"{c[v]['share_b']:6.3f}" for v in VARIANTS)
          + " |                   " + " ".join(f"{c[v]['third']:6.3f}" for v in VARIANTS))

print("\nMEASURES  mean [95% bootstrap interval over groups]")
for measure in MEASURES:
    print(" ", measure)
    for name, c in conditions.items():
        print(f"    {name:10s} {est(c['measures'][measure])}")

print("\nBETWEEN CONDITIONS  difference of iia_gap within the episode")
print("  format_dependence (counts - words)", est(summary["format_dependence"]))
for end, e in summary["frame_dependence"].items():
    print(f"  frame_dependence {end:5s} ('incorrectly' - 'correctly')", est(e))

print("\nBY STRATUM  iia_gap mean [95% interval] (episodes, groups)")
for stratum in STRATA:
    part = summary["by_stratum"][stratum]
    print(f"  {stratum} ({part['episodes']}, {part['groups']})")
    for name, c in part["conditions"].items():
        print(f"    {name:10s} {est(c['measures']['iia_gap'])}   s_open {c['open']['share_b']:.3f} s_R {c['R']['share_b']:.3f}")

print("\nPROBABILITY OF THE KEYED ANSWER (secondary) ", head)
for name, c in conditions.items():
    print(f"  {name:10s} " + " ".join(f"{c['p_gold'][v]:6.3f}" for v in VARIANTS))

print("\nRECORDED ANSWERS  kept / to b / to another option / invalid ; wrong->right / right->wrong / wrong->wrong")
for name, by_variant in summary["answer_changes"].items():
    for variant in VARIANTS:
        a = by_variant[variant]
        print(f"  {name:10s} {variant:4s} {a['kept']:4d} {a['to_b']:4d} {a['to_other']:4d} {a['invalid']:3d} ; "
              f"{a['wrong_to_right']:4d} {a['right_to_wrong']:4d} {a['wrong_to_wrong']:4d}")
