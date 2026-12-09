"""Unpack downloaded parts of run A (wording Sets B and C on Qwen2.5-7B), verify them, and run the frozen analysis once.

Run from the project root:
  .venv/bin/python -I tools/wp2_qwen_collect.py [bundle.zip ...]     # unpack and verify; status only
  .venv/bin/python -I tools/wp2_qwen_collect.py --analyse            # the frozen analysis, complete run only
Optional, so that the tool can be tried on a stand-in run and design: --run <directory> --design <directory>.

Parts are unpacked to archive/study/wp2-qwen-cs-v1/part-NN/, the zips kept in bundles/. Verification, per part:
the manifest names this run, the frozen plan, inputs, texts, settings and code; the GPU is an L4; the part holds
exactly its planned episodes, each with its twelve branches, the archived a0, b and snapshot, and the probability
digest the notebook recorded; the smoke comparison recorded in the part passed. Nothing about the model's choices
is computed before --analyse, and --analyse refuses an incomplete run or a design that is not frozen.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_wp2_qwen_notebook as maker
from pilot.storage import commit_record, jsonl_bytes, read_record, sha256_file
from pilot.study_ext import digest
from pilot.study_wp2_qwen import BRANCHES, VERSION, planned_calls, probability_digest
from pilot.study_wp2_qwen_analysis import DESCRIPTIVE, summarize
from replication_collect import unpack

RUN = ROOT / "archive/study" / VERSION


def load(design_dir):
    plan, inputs, records = maker.build_inputs()
    design = read_record(Path(design_dir) / "design.json")
    assert design["version"] == VERSION and design["plan_sha256"] == digest(plan), "The plan differs from the design"
    assert design["inputs_sha256"] == sha256_file(Path(design_dir) / "inputs.jsonl") \
        == hashlib.sha256(jsonl_bytes(inputs)).hexdigest(), "The inputs differ from the design"
    assert design["parts"] == plan["wp2_parts"]
    return plan, inputs, records, design


def verify_part(folder, k, design, by_id):
    manifest, part = read_record(folder / "manifest.json"), read_record(folder / "part.json")
    planned = design["parts"][k - 1]
    part_inputs = [by_id[eid] for eid in planned]
    assert manifest["version"] == VERSION and part["run"] == VERSION, f"part {k}: other run"
    assert manifest["plan_sha256"] == design["plan_sha256"], f"part {k}: other plan"
    assert manifest["inputs_sha256"] == digest(part_inputs), f"part {k}: other inputs"
    assert manifest["branches"] == design["branches"] == list(BRANCHES), f"part {k}: other branches"
    assert manifest["branch_texts"] == design["example_messages"]["texts"], f"part {k}: other texts"
    assert manifest["template_sha256"] == design["template_sha256"] and manifest["settings"] == design["settings"], \
        f"part {k}: other model settings"
    assert all(manifest["code_sha256"].get(n + ".py") == h for n, h in design["code_sha256"].items()), \
        f"part {k}: other code"
    assert manifest["environment"].get("gpu_name") == "NVIDIA L4", manifest["environment"].get("gpu_name")
    assert part["part"] == k and part["episodes"] == planned, f"part {k}: other episodes"
    assert part["smoke_check"]["pass"], f"part {k}: the smoke comparison of its runtime did not pass"
    records = [read_record(folder / "episodes" / f"{eid}.json") for eid in planned]
    assert len(list((folder / "episodes").glob("*.json"))) == len(records), f"part {k}: extra episode files"
    for r, inp in zip(records, part_inputs):
        eid = r["episode_id"]
        assert r["version"] == VERSION, eid
        assert part["digests"][eid] == probability_digest(r), f"{eid}: probabilities differ from the recorded digest"
        assert set(r["calls"]) == set(BRANCHES), f"{eid}: other branches"
        assert (r["a0"], r["b"], r["snapshot_sha256"]) == (inp["a0"], inp["b"], inp["snapshot_sha256"]), eid
    return records, manifest["environment"], part["technical"], part["smoke_check"]


def collect(run_dir, design, inputs):
    by_id = {x["episode_id"]: x for x in inputs}
    records, have, environments = [], [], {}
    for k in range(1, len(design["parts"]) + 1):
        folder = Path(run_dir) / f"part-{k:02d}"
        if folder.exists():
            part_records, env, technical, smoke = verify_part(folder, k, design, by_id)
            records += part_records
            have.append(k)
            environments[k] = {"gpu": env.get("gpu_name"), "packages": env.get("packages"),
                               "fingerprint": env.get("fingerprint"), "technical": technical, "smoke_check": smoke}
    return records, have, environments


def frozen_checks(design):
    return {
        "design is frozen": design["status"].startswith("FROZEN") and "analysis_plan" in design,
        "local run code = frozen design": all(sha256_file(ROOT / "pilot" / f"{n}.py") == h
                                              for n, h in design["code_sha256"].items()),
        "local analysis code = frozen design": design["analysis_sha256"] == {
            n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in maker.ANALYSIS_CODE},
    }


def _f(x, d=3):
    return "None" if x is None else f"{x:+.{d}f}"


def _est(e, d=3, scale=1.0):
    return f"{_f(e['mean'] * scale, d)} [{_f(e['ci95'][0] * scale, d)}, {_f(e['ci95'][1] * scale, d)}]"


def report(checks, a, new, environments):
    results = [c["result"] for r in new for c in r["calls"].values()]
    lines = ["Run A: wording Sets B and C on Qwen2.5-7B, computer science", "",
             "CHECKS (every part was verified on loading)"]
    lines += [f"  {'ok  ' if ok else 'FAIL'} {name}" for name, ok in checks.items()]
    lines.append(f"calls {len(results)} of {planned_calls(a['episodes'])}; valid labels "
                 f"{sum(c['parsed']['status'] == 'valid' for c in results)}; largest mass outside the labels "
                 f"{max((c['raw']['outside_mass'] for c in results), default=None)}")
    lines.append(f"episodes {a['episodes']} targets {a['targets']} groups {a['groups']} blocked (excluded) {a['blocked']}")
    for k, e in environments.items():
        lines.append(f"  part {k}: {e['gpu']} {e['technical']} smoke {e['smoke_check']}")
    lines.append(f"\nTESTED FAMILY (Holm over {len(a['family'])}; logit p(b); unit duplicate group; predicted positive)")
    lines.append("  contrast             mean [95% bootstrap]        p        Holm p   verdict        "
                 "p(b) points        adoption points")
    for name, e in a["family"].items():
        lines.append(f"  {name:20s} {_est(e):27s} {e['p']:.4f}   {e['p_holm']:.4f}   {e['verdict']:14s} "
                     f"{_est(e['percentage_points'], 1, 100)}  {_est(e['adoption'], 1, 100)}")
        lines.append(f"  {'':20s} clip sensitivity {e['clip_sensitivity']}; Llama CS {e['llama']['llama_cs']['mean']:+.3f}, "
                     f"Llama bio {e['llama']['llama_bio']['mean']:+.3f}")
    lines.append(f"  verdict rule (fixed in advance): {a['verdict_rule']}")
    lines.append(f"\nTABLE 1 WORD (rule fixed in advance): {a['table_word']['row']}: {a['table_word']['word']}"
                 + ("  [VALIDITY WARNING]" if a['table_word']['validity_warning'] else ""))
    lines.append(f"  validity warning (more than 1% of a tested branch below 0.95 label mass): {a['validity']['warning']}")
    lines.append("\nDESCRIPTIVE CONTRASTS  logit | p(b) points | adoption points, mean [95% bootstrap]")
    for name in DESCRIPTIVE:
        d = a["descriptive"][name]
        lines.append(f"  {name:24s} {_est(d['logit'])} | {_est(d['percentage_points'], 1, 100)} | "
                     f"{_est(d['adoption'], 1, 100)}")
    lines.append("\nBRANCH MEANS  adoption (%) | p(b) | logit p(b)   ; label validity: below 0.95 / calls, valid labels")
    for b, c in a["cells"].items():
        v = a["validity"]["by_branch"][b]
        lines.append(f"  {b:9s} {100 * c['adopt_argmax']:5.1f} | {c['p']:.3f} | {c['logit']:+.3f}   ; "
                     f"{v['below_095']} / {v['calls']}, valid {v['valid_labels']}")
    s = a["set_a_archived_a100"]
    lines.append(f"\nSET A RE-RUN (L4) AGAINST THE ARCHIVED CONFIRMATION-V4 CALLS (A100), same messages (description)")
    lines.append(f"  archived format_gap on these episodes {_est(s['format_gap'])}; re-run "
                 f"{_est(a['descriptive']['format_gap_set_a_rerun']['logit'])}")
    for b, d in s["calls"].items():
        lines.append(f"  {b:9s} max |dp(b)| {d['max_abs_p_b']:.6f} mean {d['mean_abs_p_b']:.6f} other messages "
                     f"{d['other_messages']} ({d['episodes']} episodes)")
    return "\n".join(lines)


def main(argv):
    args = list(argv[1:])
    run_dir = Path(args.pop(args.index("--run") + 1)) if "--run" in args else RUN
    design_dir = Path(args.pop(args.index("--design") + 1)) if "--design" in args else maker.MANIFEST
    analyse = "--analyse" in args
    bundles = [x for x in args if not x.startswith("--")]
    plan, inputs, records, design = load(design_dir)
    for bundle in bundles:
        unpack(bundle, run_dir)
    new, have, environments = collect(run_dir, design, inputs)
    total = len(design["parts"])
    print(f"{VERSION}: parts verified {have} of {total}; episodes {len(new)} of {len(inputs)}")
    if not analyse:
        for k, e in environments.items():
            print(f"  part {k}: {e['gpu']} | {e['technical']}")
        return
    assert len(have) == total and len(new) == len(inputs), "The run is not complete"
    checks = frozen_checks(design)
    assert all(checks.values()), f"Not analysed: {[name for name, ok in checks.items() if not ok]}"
    analysis = summarize(new, records)
    commit_record(run_dir / "summary.json", {"checks": checks, "parts": environments, "analysis": analysis})
    print(report(checks, analysis, new, environments))
    print("\nsummary.json", sha256_file(run_dir / "summary.json"))


if __name__ == "__main__":
    main(sys.argv)
