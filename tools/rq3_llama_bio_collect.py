"""Unpack downloaded parts of the RQ3 replication on Llama, biology, verify them, and run the frozen analysis once complete.

A copy of tools/rq3_llama_collect.py (the CS run) changed only where the run differs: the builder, the
version, the analysis (fixed family "four", both references, table words, validity counts).

Run from the project root:
  .venv/bin/python -I tools/rq3_llama_bio_collect.py [bundle.zip ...]     # unpack and verify; status only
  .venv/bin/python -I tools/rq3_llama_bio_collect.py --analyse            # the frozen analysis, complete run only
Optional, so that the tool can be tried on a stand-in run and design: --run <directory> --design <directory>.

A bundle is the zip the notebook's last cell downloads (one zip per finished part inside it); a single
part zip from the Colab Files panel is accepted too. Parts are unpacked to
archive/study/rq3-repl-v1-llama-bio/part-NN/ and the zips are kept beside them.

Verification, per part: the manifest names this run, the frozen plan, texts and code; the GPU is an L4;
the part holds exactly its planned episodes, each with its forty branches, the archived a0 and b, the
probability digest the notebook recorded, and open calls whose messages and input tokens are those of
the archived Llama calls. Nothing about the model's choices is computed before --analyse, and --analyse
refuses an incomplete run or a design that is not frozen. Read-only on the archived Llama cell and on
the design; summary.json is written once into the run directory and the text report goes to standard output.
"""
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_rq3_llama_bio_notebook as maker
from pilot.storage import commit_record, jsonl_bytes, read_record, sha256_file
from pilot.study_ext import digest
from pilot.study_rq3_confirm import CONDITIONS, KEEP_LINES, VARIANTS, branch_ids, planned_calls
from pilot.study_rq3_confirm_analysis import MEASURES, STRATA
from pilot.study_rq3_llama_bio import VERSION, archive_difference, probability_digest
from pilot.study_rq3_llama_analysis import REPORTED
from pilot.study_rq3_llama_bio_analysis import summarize_rq3_llama_bio
from replication_collect import unpack

RUN = ROOT / "archive/study" / VERSION


def load(design_dir):
    plan, inputs, records = maker.build_inputs()
    design = read_record(Path(design_dir) / "design.json")
    assert design["version"] == VERSION and design["plan_sha256"] == digest(plan), "The plan differs from the design"
    assert design["inputs_sha256"] == sha256_file(Path(design_dir) / "inputs.jsonl") \
        == hashlib.sha256(jsonl_bytes(inputs)).hexdigest(), "The inputs differ from the design"
    assert design["parts"] == plan["parts"]
    return plan, inputs, records, design


def verify_part(folder, k, design, by_id):
    """Assertions on one unpacked part; returns its records, its environment and its technical counts."""
    manifest, part = read_record(folder / "manifest.json"), read_record(folder / "part.json")
    planned = design["parts"][k - 1]
    part_inputs = [by_id[eid] for eid in planned]
    assert manifest["version"] == VERSION and part["run"] == VERSION, f"part {k}: other run"
    assert manifest["plan_sha256"] == design["plan_sha256"], f"part {k}: other plan"
    assert manifest["inputs_sha256"] == digest(part_inputs), f"part {k}: other inputs"
    assert manifest["conditions"] == design["conditions"] and manifest["branches"] == design["branches"] \
        and manifest["keep_lines"] == design["keep_lines"] == KEEP_LINES, f"part {k}: other texts"
    assert manifest["template_sha256"] == design["template_sha256"] \
        and manifest["date_string"] == design["date_string"] and manifest["settings"] == design["settings"], \
        f"part {k}: other model settings"
    assert all(manifest["code_sha256"].get(n + ".py") == h for n, h in design["code_sha256"].items()), \
        f"part {k}: other code"
    assert manifest["environment"].get("gpu_name") == "NVIDIA L4", manifest["environment"].get("gpu_name")
    assert part["smoke_check"]["pass"], f"part {k}: the smoke check of its runtime did not pass"
    assert part["part"] == k and part["episodes"] == planned, f"part {k}: other episodes"
    records = [read_record(folder / "episodes" / f"{eid}.json") for eid in planned]
    assert len(list((folder / "episodes").glob("*.json"))) == len(records), f"part {k}: extra episode files"
    for r, inp in zip(records, part_inputs):
        eid = r["episode_id"]
        assert part["digests"][eid] == probability_digest(r), f"{eid}: probabilities differ from the recorded digest"
        assert set(r["calls"]) == set(branch_ids()), f"{eid}: other branches"       # Stored with sorted keys.
        assert (r["a0"], r["b"], r["snapshot_sha256"]) == (inp["a0"], inp["b"], inp["snapshot_sha256"]), eid
        for name in CONDITIONS:
            call, archived = r["calls"][f"open|{name}"], inp["open_archived"][name]
            assert call["messages_sha256"] == archived["messages_sha256"], f"{eid} open|{name}: other message"
            assert call["input_ids_sha256"] == archived["input_ids_sha256"], f"{eid} open|{name}: other input tokens"
    return records, manifest["environment"], part["technical"]


def collect(run_dir, design, inputs):
    by_id = {x["episode_id"]: x for x in inputs}
    records, have, environments = [], [], {}
    for k in range(1, len(design["parts"]) + 1):
        folder = Path(run_dir) / f"part-{k:02d}"
        if folder.exists():
            part_records, env, technical = verify_part(folder, k, design, by_id)
            records += part_records
            have.append(k)
            environments[k] = {"gpu": env.get("gpu_name"), "packages": env.get("packages"),
                               "fingerprint": env.get("fingerprint"), "technical": technical}
    return records, have, environments


def frozen_checks(design, design_dir):
    """Is the local code the frozen code, and is the design a freeze with one chosen family?"""
    return {
        "design is frozen": design["status"].startswith("FROZEN") and "analysis_plan" in design,
        "local run code = frozen design": all(sha256_file(ROOT / "pilot" / f"{n}.py") == h
                                              for n, h in design["code_sha256"].items()),
        "local analysis code = frozen design": design["analysis_sha256"] == {
            n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in maker.ANALYSIS_CODE},
        "source cell = frozen design": design["source"]["design_sha256"] == sha256_file(
            maker.repl.MANIFEST / maker.SOURCE_CELL / "design.json"),
    }


def _f(x, d=3):
    return "None" if x is None else f"{x:+.{d}f}"


def _est(e, d=3):
    return f"{_f(e['mean'], d)} [{_f(e['ci95'][0], d)}, {_f(e['ci95'][1], d)}]"


def report(checks, analysis, hardware, new, environments):
    results = [c["result"] for r in new for c in r["calls"].values()]
    lines = ["RQ3 replication on Llama-3.1-8B, biology", "", "CHECKS (every part was verified on loading)"]
    lines += [f"  {'ok  ' if ok else 'FAIL'} {name}" for name, ok in checks.items()]
    lines.append(f"calls {len(results)} of {planned_calls(analysis['episodes'])}; valid labels "
                 f"{sum(c['parsed']['status'] == 'valid' for c in results)}; largest mass outside the labels "
                 f"{max((c['raw']['outside_mass'] for c in results), default=None)}")
    lines.append(f"episodes {analysis['episodes']} groups {analysis['groups']} blocked (excluded) {analysis['blocked']}")
    for k, e in environments.items():
        lines.append(f"  part {k}: {e['gpu']} {e['technical']}")
    lines.append("\nOPEN CALLS AGAINST THE ARCHIVED LLAMA CALLS  |p(b) new - p(b) archived|, same message, both L4 "
                 "(a description, not a gate)")
    for name, d in hardware.items():
        lines.append(f"  {name:10s} max {d['max_abs']:.6f} mean {d['mean_abs']:.6f} other input tokens "
                     f"{d['other_input_tokens']} ({d['episodes']} episodes)")

    family = analysis["family"]
    lines.append(f"\nTESTED FAMILY ({analysis['family_choice']}: Holm over {len(family)})  mean over the ten "
                 "conditions within the episode; unit duplicate group")
    lines.append("  contrast             mean [95% bootstrap]        p        Holm p   verdict")
    for name, e in family.items():
        lines.append(f"  {name:20s} {_est(e):27s} {e['p']:.4f}   {e['p_holm']:.4f}   {e['verdict']}")
    lines.append(f"  verdict rule (fixed in advance): {analysis['replication']['rule']}")
    lines.append(f"\nHEADLINE ESTIMATE (fixed in advance): {analysis['interpretation']['headline']} "
                 f"{_est(analysis['pooled'][analysis['interpretation']['headline']])}")
    lines.append("\nTABLE 1 WORDS (rule fixed in advance)")
    for row, t in analysis["table_words"].items():
        lines.append(f"  {row}: {t['word']}" + ("  [VALIDITY WARNING]" if t['validity_warning'] else "")
                     + f"  (from {t['contrast']}; footnote: {t['footnote']})")
    v = analysis["validity"]
    lines.append("\nLABEL VALIDITY  calls below 0.95 label mass / calls, per variant; valid labels")
    for variant in VARIANTS:
        lines.append(f"  {variant:5s} {v[variant]['below_095']} / {v[variant]['calls']}  valid {v[variant]['valid_labels']}")
    lines.append(f"  validity warning (more than 1% of R or Rrev below 0.95): {v['warning']}")
    lines.append("\nEVERY REPORTED CONTRAST AGAINST THE EARLIER RESULTS (pooled; descriptive unless tested above)")
    both = {**analysis["replication"]["tested"], **analysis["replication"]["descriptive"]}
    for name in REPORTED:
        lines.append(f"  {name:20s} Llama bio {_est(analysis['pooled'][name])}")
        for key, label in (("qwen_cs", "Qwen CS"), ("llama_cs", "Llama CS")):
            q = both[name][key]
            lines.append(f"  {'':20s}   {label:8s} {_f(q['mean'])} [{_f(q['ci95'][0])}, {_f(q['ci95'][1])}]  same sign "
                         f"{q['same_sign']}; biology mean {q['bio_mean_vs_interval']} this interval")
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
        for name in REPORTED:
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
    args = list(argv[1:])
    run_dir = Path(args.pop(args.index("--run") + 1)) if "--run" in args else RUN
    design_dir = Path(args.pop(args.index("--design") + 1)) if "--design" in args else maker.MANIFEST
    analyse = "--analyse" in args
    bundles = [a for a in args if not a.startswith("--")]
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
    checks = frozen_checks(design, design_dir)
    assert all(checks.values()), f"Not analysed: {[name for name, ok in checks.items() if not ok]}"
    analysis = summarize_rq3_llama_bio(records, new)
    hardware = archive_difference(inputs, new)
    commit_record(run_dir / "summary.json", {"checks": checks, "parts": environments, "archive_difference": hardware,
                                             "analysis": analysis})
    print(report(checks, analysis, hardware, new, environments))
    print("\nsummary.json", sha256_file(run_dir / "summary.json"))


if __name__ == "__main__":
    main(sys.argv)
