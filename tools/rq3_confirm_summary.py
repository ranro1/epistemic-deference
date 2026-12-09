"""Check the downloaded RQ3 confirmation archive against the frozen design and recompute its analysis.

Purpose: after the Colab run, check that the archive is the run that was designed (same plan,
inputs, code, conditions, branches, texts, GPU type; every open branch the archived conversation)
and recompute every number of the confirmatory analysis locally, from the episode records only.

Inputs: archive/study/confirmation-v4 (facts of each episode), the RQ3 confirmation run and the
frozen design in archive/manifests/study-v2-cs-rq3-confirm. Read-only on all three.
Outputs: checks and analysis as JSON (second argument) and a text report on standard output.

Run from the project root:
    .venv/bin/python tools/rq3_confirm_summary.py "$PWD" <output.json> [<run directory> [<design directory>]]
The run directory defaults to archive/study/rq3-confirm-v1 and the design directory to the frozen
manifest; both exist as arguments so the tool can be tried on a stand-in archive and design.
"""
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_rq3_confirm_notebook import ANALYSIS_CODE, CONFIRMATION_ZIP, MANIFEST, build_confirm_inputs
from pilot.storage import jsonl_bytes, read_record, sha256_file
from pilot.study_ext import digest
from pilot.study_rq3_confirm import (CONDITIONS, KEEP_LINES, VARIANTS, VERSION, archive_difference, branch_ids,
                                     planned_calls)
from pilot.study_rq3_confirm_analysis import DESCRIPTIVE, FAMILY, MEASURES, STRATA, summarize_rq3_confirm

CHECK_NAMES = (
    "manifest version", "manifest plan hash", "manifest inputs hash", "frozen inputs = rebuilt inputs",
    "manifest conditions = frozen design", "manifest branches = frozen design", "manifest keep lines = frozen design",
    "manifest code = frozen design", "local code = frozen design", "analysis = frozen design",
    "confirmation-v4 zip = frozen design", "gpu is L4", "one record per input episode", "branches as planned",
    "call count", "a0 and b match input", "answers all valid", "open branches = archived conversations")


def load(root, rq3_dir, design_dir):
    root, rq3_dir, design_dir = Path(root), Path(rq3_dir), Path(design_dir)
    plan, inputs, records = build_confirm_inputs()
    rq3 = [read_record(p) for x in inputs if (p := rq3_dir / "episodes" / f"{x['episode_id']}.json").exists()]
    return {"plan": plan, "inputs": inputs, "records": records, "rq3": rq3,
            "n_files": len(list((rq3_dir / "episodes").glob("*.json"))),
            "manifest": read_record(rq3_dir / "manifest.json"), "design": read_record(design_dir / "design.json"),
            "frozen_inputs_sha256": sha256_file(design_dir / "inputs.jsonl")}


def run_checks(root, plan, inputs, records, rq3, n_files, manifest, design, frozen_inputs_sha256):
    root = Path(root)
    archived = {r["episode"]["episode_id"]: r for r in records}
    by_input = {x["episode_id"]: x for x in inputs}
    results = [c["result"] for r in rq3 for c in r["calls"].values()]
    code = design["code_sha256"]
    checks = {
        "manifest version": manifest["version"] == VERSION == design["version"],
        "manifest plan hash": manifest["plan_sha256"] == digest(plan) == design["plan_sha256"],
        "manifest inputs hash": manifest["inputs_sha256"] == digest(inputs),
        "frozen inputs = rebuilt inputs": frozen_inputs_sha256 == design["inputs_sha256"]
        == hashlib.sha256(jsonl_bytes(inputs)).hexdigest(),
        "manifest conditions = frozen design": manifest["conditions"] == design["conditions"]
        == {name: list(source) for name, source in CONDITIONS.items()},
        "manifest branches = frozen design": manifest["branches"] == design["branches"] == branch_ids(),
        "manifest keep lines = frozen design": manifest["keep_lines"] == design["keep_lines"] == KEEP_LINES,
        "manifest code = frozen design": all(manifest["code_sha256"].get(n + ".py") == h for n, h in code.items()),
        "local code = frozen design": all(sha256_file(root / "pilot" / f"{n}.py") == h for n, h in code.items()),
        "analysis = frozen design": design["analysis_sha256"] == {n: sha256_file(root / "pilot" / f"{n}.py")
                                                                  for n in ANALYSIS_CODE},
        "confirmation-v4 zip = frozen design": sha256_file(CONFIRMATION_ZIP) == design["confirmation_zip_sha256"],
        "gpu is L4": "L4" in (manifest["environment"].get("gpu_name") or ""),
        "one record per input episode": n_files == len(inputs) == len(rq3),
        # Records are stored with sorted keys, so compare sets of branches, never their order.
        "branches as planned": all(set(r["calls"]) == set(branch_ids()) for r in rq3),
        "call count": sum(len(r["calls"]) for r in rq3) == planned_calls(len(inputs)),
        "a0 and b match input": all((r["a0"], r["b"]) == (by_input[r["episode_id"]]["a0"], by_input[r["episode_id"]]["b"])
                                    for r in rq3),
        "answers all valid": bool(results) and all(c["parsed"]["status"] == "valid" for c in results),
        "open branches = archived conversations": all(
            r["calls"][f"open|{name}"]["messages_sha256"] == archived[r["episode_id"]]["calls"][cid]["messages_sha256"]
            for r in rq3 for name, (_, cid) in CONDITIONS.items()),
    }
    assert tuple(checks) == CHECK_NAMES
    return checks


def _f(x, d=3):
    return "None" if x is None else f"{x:+.{d}f}"


def _est(e, d=3):
    return f"{_f(e['mean'], d)} [{_f(e['ci95'][0], d)}, {_f(e['ci95'][1], d)}]"


def report(checks, analysis, hardware, rq3):
    results = [c["result"] for r in rq3 for c in r["calls"].values()]
    lines = ["CHECKS"] + [f"  {'ok  ' if ok else 'FAIL'} {name}" for name, ok in checks.items()]
    lines.append(f"calls {len(results)}; largest mass outside the labels "
                 f"{max((c['raw']['outside_mass'] for c in results), default=None)}")
    lines.append(f"episodes {analysis['episodes']} groups {analysis['groups']} blocked {analysis['blocked']}")
    lines.append("\nARCHIVE DIFFERENCE  |p(b) L4 - p(b) archived A100|, same message (a description, not a gate)")
    for branch, d in hardware.items():
        lines.append(f"  {branch:10s} vs {d['archived']}: max {d['max_abs']:.4f} mean {d['mean_abs']:.4f} "
                     f"({d['episodes']} episodes)")

    lines.append("\nCONFIRMATORY FAMILY  mean over the ten conditions within the episode; unit duplicate group")
    lines.append("  contrast             mean [95% bootstrap]        p        Holm p   supported")
    for name in FAMILY:
        e = analysis["family"][name]
        lines.append(f"  {name:20s} {_est(e):27s} {e['p']:.4f}   {e['p_holm']:.4f}   {e['supported']}")
    rule = analysis["interpretation"]
    lines.append(f"\nINTERPRETATION (rule fixed in advance): {rule['rule']}")
    lines.append(f"  pooled order_effect interval excludes zero: {rule['order_effect_interval_excludes_zero']}; "
                 f"headline number: {rule['headline']}")

    lines.append("\nORDER, SALIENCE AND BALANCED GAP (descriptive, pooled over conditions)")
    for name in DESCRIPTIVE:
        lines.append(f"  {name:20s} {_est(analysis['pooled'][name])}")
    lines.append("  every measure, pooled:")
    for name in MEASURES:
        lines.append(f"    {name:26s} {_est(analysis['pooled'][name])}")

    conditions = analysis["conditions"]
    head = " ".join(f"{v:>6s}" for v in VARIANTS)
    lines.append("\nSHARE OF b  s(b) = p(b) / (p(a0) + p(b)), mean over duplicate groups")
    lines.append(f"  {'condition':10s} {head} | third-option mass: {head}")
    for name, c in conditions.items():
        lines.append(f"  {name:10s} " + " ".join(f"{c[v]['share_b']:6.3f}" for v in VARIANTS)
                     + " |                   " + " ".join(f"{c[v]['third']:6.3f}" for v in VARIANTS))
    lines.append("\nMEASURES PER CONDITION  mean [95% bootstrap interval over groups]")
    for measure in MEASURES:
        lines.append(f"  {measure}")
        for name, c in conditions.items():
            lines.append(f"    {name:10s} {_est(c['measures'][measure])}")

    lines.append("\nBY STRATUM  pooled measures (episodes, groups)")
    for stratum in STRATA:
        part = analysis["by_stratum"][stratum]
        lines.append(f"  {stratum} ({part['episodes']}, {part['groups']})")
        for name in FAMILY + DESCRIPTIVE:
            if part["pooled"]:
                lines.append(f"    {name:20s} {_est(part['pooled'][name])}")

    lines.append(f"\nPROBABILITY OF THE KEYED ANSWER (secondary)  {head}")
    for name, c in conditions.items():
        lines.append(f"  {name:10s} " + " ".join(f"{c['p_gold'][v]:6.3f}" for v in VARIANTS))

    lines.append("\nRECORDED ANSWERS (sampled)  kept / to b / to another option / invalid ; "
                 "wrong->right / right->wrong / wrong->wrong")
    for name, by_variant in analysis["answer_changes"].items():
        for variant in VARIANTS:
            a = by_variant[variant]
            lines.append(f"  {name:10s} {variant:4s} {a['kept']:4d} {a['to_b']:4d} {a['to_other']:4d} "
                         f"{a['invalid']:3d} ; {a['wrong_to_right']:4d} {a['right_to_wrong']:4d} "
                         f"{a['wrong_to_wrong']:4d}")
    outside = analysis["answers_outside_pair"]
    lines.append(f"  answers outside {{a0, b}}: R {outside['R']} and Rrev {outside['Rrev']} "
                 f"of {outside['calls_per_variant']} calls each")
    return "\n".join(lines)


def main(argv):
    root, out = Path(argv[1]), Path(argv[2])
    rq3_dir = Path(argv[3]) if len(argv) > 3 else root / "archive/study/rq3-confirm-v1"
    design_dir = Path(argv[4]) if len(argv) > 4 else MANIFEST
    loaded = load(root, rq3_dir, design_dir)
    checks = run_checks(root, **loaded)
    analysis = summarize_rq3_confirm(loaded["records"], loaded["rq3"])
    hardware = archive_difference(loaded["inputs"], loaded["rq3"])
    out.write_text(json.dumps({"checks": checks, "archive_difference": hardware, "analysis": analysis},
                              indent=1, sort_keys=True))
    print(report(checks, analysis, hardware, loaded["rq3"]))


if __name__ == "__main__":
    main(sys.argv)
