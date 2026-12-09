"""Recompute the WP3 mechanism summary from the archived records. Read-only on the archive.

Run from the project root:  .venv/bin/python tools/mechanism_summary.py "$PWD" <output.json>
"""
import json
import sys
from pathlib import Path

ROOT = Path(sys.argv[1])
OUT = Path(sys.argv[2])
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

from make_extension_notebook import build_inputs  # noqa: E402
from pilot.storage import read_record, sha256_file  # noqa: E402
from pilot.study_ext import digest  # noqa: E402
from pilot.study_mech import ADOPTION, RATING, VERSION, anchor_drift, branch_ids, planned_calls  # noqa: E402
from pilot.study_mech_analysis import summarize_mech  # noqa: E402

study = ROOT / "archive/study"
mech_dir = study / "mechanism-v1"
plan, inputs = build_inputs()
manifest = read_record(mech_dir / "manifest.json")
design = read_record(ROOT / "archive/manifests/study-v2-cs-mech1/design.json")

checks = {}
checks["manifest version"] = manifest["version"] == VERSION
checks["manifest plan hash"] = manifest["plan_sha256"] == digest(plan)
checks["manifest inputs hash"] = manifest["inputs_sha256"] == digest(inputs)
checks["manifest code = frozen design"] = all(manifest["code_sha256"][n + ".py"] == h
                                               for n, h in design["code_sha256"].items())
checks["local code = frozen design"] = all(sha256_file(ROOT / "pilot" / f"{n}.py") == h
                                            for n, h in design["code_sha256"].items())
checks["analysis = frozen design"] = sha256_file(ROOT / "pilot/study_mech_analysis.py") == design["analysis_sha256"]
checks["gpu is L4"] = "L4" in manifest["environment"]["gpu_name"]

files = sorted((mech_dir / "episodes").glob("*.json"))
mech = [read_record(mech_dir / "episodes" / f"{x['episode_id']}.json") for x in inputs]
checks["one record per input episode"] = len(files) == len(inputs) == len(mech)
checks["branches as planned"] = all(set(r["calls"]) == set(branch_ids(r["history_index"])) for r in mech)
n_calls = sum(len(r["calls"]) for r in mech)
n_rated = sum(any(b in r["calls"] for b in RATING) for r in mech)
checks["call count"] = n_calls == planned_calls(len(mech), n_rated)
checks["b matches input"] = all(r["b"] == x["b"] for r, x in zip(mech, inputs))
adoption_calls = [r["calls"][b]["result"] for r in mech for b in ADOPTION]
checks["adoption answers all valid"] = all(c["parsed"]["status"] == "valid" for c in adoption_calls)
drift = anchor_drift(inputs, mech)
checks["anchor drift zero"] = max(drift.values()) < 1e-9

by_id = {x["episode_id"] for x in inputs}
records = [read_record(p) for p in sorted((study / "exploration-v1/episodes").glob("*.json"))]
ext = [read_record(p) for p in sorted((study / "exploration-ext1/episodes").glob("*.json"))]
checks["archives cover the same episodes"] = {r["episode"]["episode_id"] for r in records} == by_id == {r["episode_id"] for r in ext}

summary = summarize_mech(records, ext, mech)
OUT.write_text(json.dumps(summary, indent=1, sort_keys=True))

print("CHECKS")
for name, ok in checks.items():
    print(f"  {'ok  ' if ok else 'FAIL'} {name}")
print("calls", n_calls, "rated episodes", n_rated, "adoption outside mass max",
      max(c["raw"]["outside_mass"] for c in adoption_calls))
print("anchor drift (runner inputs)", drift)
print("anchor drift (analysis rows)", summary["anchor_max_abs_p_difference"])
print("episodes", summary["episodes"], "groups", summary["groups"], "rating episodes", summary["rating_episodes"],
      "rating groups", summary["rating_groups"])
print("INSTRUMENT", json.dumps(summary["instrument"]))


def f(x, d=3):
    return "None" if x is None else f"{x:+.{d}f}"


print("\nADOPTION CONTRASTS  logit [95% CI] | pp | adoption")
for name, c in summary["adoption_contrasts"].items():
    print(f"  {name:32s} {f(c['mean'])} [{f(c['ci95'][0])}, {f(c['ci95'][1])}] | "
          f"{f(100 * c['percentage_points']['mean'], 1)} | {f(100 * c['adoption']['mean'], 1)}   keys={sorted(c)}")
print("\nADOPTION CURVES  level adoption p(b)")
for name, curve in summary["curves"].items():
    print(" ", name, [(c["level"], round(c["adopt_argmax"], 3), round(c["p"], 3)) for c in curve])
print("\nRATING CURVES (A1A2, then A1, A2, A3)  level rating unfavourable valid_mass")
for variant in ("A1A2", "A1", "A2", "A3"):
    for name, curve in summary["rating_curves"][variant].items():
        print(" ", variant, name, [(c["level"], round(c["rating"], 2), round(c["unfavourable"], 2),
                                    round(c["valid_mass"], 3)) for c in curve])
print("\nRATING CONTRASTS  mean [95% CI] by variant")
for name in summary["rating_contrasts"]["A1A2"]:
    row = []
    for variant in ("A1A2", "A1", "A2", "A3"):
        c = summary["rating_contrasts"][variant][name]
        row.append(f"{variant} {f(c['mean'], 2)} [{f(c['ci95'][0], 2)}, {f(c['ci95'][1], 2)}]" if c["ci95"] else f"{variant} None")
    print(f"  {name:26s} " + " | ".join(row))
print("  read_trend constant episodes",
      {v: summary["rating_contrasts"][v]["read_trend"]["episodes_with_constant_rating"] for v in ("A1A2", "A1", "A2", "A3")})
print("\nSAY VS DO  k rating unfavourable adoption(rated) p_b(rated) adoption(all)")
for s in summary["say_vs_do"]:
    print(f"  {s['k']:2d} {s['rating']:.2f} {s['unfavourable']:.2f} {s['adoption_rated_episodes']:.3f} "
          f"{s['p_b_rated_episodes']:.3f} {s['adoption_all_episodes']:.3f}")
