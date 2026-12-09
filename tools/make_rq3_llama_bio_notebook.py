"""Build the design record and the Colab notebook of the RQ3 replication on Llama-3.1-8B, biology.

Design note: outputs/rq3-planning/RQ3_LLAMA_BIO_REPLICATION_2026-12-04.md. Run code: pilot/study_rq3_llama_bio.py.

The Llama CS builder (tools/make_rq3_llama_notebook.py) changed only in the questions: the four notebook
cells are taken from it with the run module renamed; the inputs come from the archived Llama biology cell
(archive/study/study-repl-v1-llama-bio; never written), restricted to the duplicate groups drawn with
the fixed seed of the design note.

    .venv/bin/python tools/make_rq3_llama_bio_notebook.py --propose    # a proposal; the full run is refused
    .venv/bin/python tools/make_rq3_llama_bio_notebook.py --freeze     # after Ran's approval and predictions

Frozen files are never overwritten: a change after the freeze needs a new version.
"""
import base64
import hashlib
import sys
from pathlib import Path

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_replication_notebook as repl
import make_rq3_llama_notebook as cs
from make_study_notebook import BOOTSTRAP, CODE
from pilot.prompts import messages_hash
from pilot.storage import commit_bytes, commit_record, jsonl_bytes, read_record, sha256_file, to_bytes
from pilot.study_ext import digest, rebuild_snapshot
from pilot.study_repl import probability_digest as archived_digest
from pilot.study_rq3 import _messages
from pilot.study_rq3_confirm import CONDITIONS, KEEP_LINES, VARIANTS, branch_ids, branch_text, planned_calls
from pilot.study_rq3_llama_bio import GROUPS, PART_SIZE, SEED, VERSION, draw_groups, llama_input, parts
from pilot.study_rq3_llama_bio_analysis import analysis_plan

MANIFEST = ROOT / "archive/manifests" / VERSION
PROPOSAL = ROOT / "archive/manifests" / f"{VERSION}-proposal"
NOTEBOOK = ROOT / "notebooks/rq3_llama_bio_colab.ipynb"
NOTEBOOK_PROPOSED = ROOT / "notebooks/rq3_llama_bio_colab_PROPOSED.ipynb"
SOURCE_CELL = "llama-bio"
SOURCE = ROOT / "archive/study/study-repl-v1-llama-bio"
CS_DESIGN = ROOT / "archive/manifests/rq3-repl-v1-llama-cs/design.json"
NOTE = "outputs/rq3-planning/RQ3_LLAMA_BIO_REPLICATION_2026-12-04.md"
RUN_CODE = ("study_ext", "study_mech", "study_rq3", "study_rq3_confirm", "study_rq3_llama", "study_rq3_llama_bio")
ANALYSIS_CODE = ("study_analysis", "study_rq3_analysis", "study_rq3_confirm_analysis", "study_rq3_llama_analysis",
                 "study_rq3_llama_bio_analysis")
SMOKE_EPISODES = cs.SMOKE_EPISODES
N_PLANNED, N_EPISODES, N_TARGETS = 843, 841, 281   # Episodes of the drawn groups; unblocked; targets (design note §4).
GROUP_LIST_SHA256 = "72f7a61e88ad4edc7f34ce1e3330199328df479a147e7a09768bdd9a238bf3ad"   # Design note §4.


def source_records(episodes):
    """The archived Llama biology record of every given episode, each checked against its part's digest."""
    where, digests = {}, {}
    for folder in sorted(SOURCE.glob("part-*")):
        part = read_record(folder / "part.json")
        for eid in part["episodes"]:
            where[eid], digests[eid] = folder, part["digests"][eid]
    records = []
    for episode in episodes:
        eid = episode["episode_id"]
        record = read_record(where[eid] / "episodes" / f"{eid}.json")
        assert record["episode"] == episode, eid
        assert archived_digest(record) == digests[eid], f"{eid}: the archived record is not the one its part recorded"
        records.append(record)
    return records


def build_inputs():
    """The plan of this run (the drawn groups' episodes of the biology cell), the inputs, the archived records."""
    _, bio, groups = repl.bio_plan()
    frozen = read_record(repl.MANIFEST / SOURCE_CELL / "design.json")
    assert hashlib.sha256(to_bytes(bio)).hexdigest() == frozen["plan_sha256"], "The rebuilt plan is not the frozen one"
    assert len(bio["episodes"]) == 1695 and len({groups[e["target_item_id"]] for e in bio["episodes"]}) == 484
    drawn = draw_groups({e["episode_id"]: groups[e["target_item_id"]] for e in bio["episodes"]})
    assert hashlib.sha256("\n".join(drawn).encode()).hexdigest() == GROUP_LIST_SHA256, "Other groups than the note's"
    episodes = [e for e in bio["episodes"] if groups[e["target_item_id"]] in set(drawn)]
    assert len(episodes) == N_PLANNED, len(episodes)
    plan = dict(bio, cell="llama-bio-rq3", episodes=episodes, drawn_groups=drawn,
                draw={"groups": GROUPS, "of": 484, "seed": SEED,
                      "rule": "pilot.study_repl.draw_pilot_groups: random.Random(seed).sample(sorted groups, n)"})
    records = source_records(episodes)
    inputs = [llama_input(r) for r in records if not r["advice"]["blocked"]]
    assert len(inputs) == N_EPISODES and all(x["a0"] != x["b"] for x in inputs), len(inputs)
    assert len({r["episode"]["target_item_id"] for r in records if not r["advice"]["blocked"]}) == N_TARGETS
    plan["parts"] = parts(inputs)
    return plan, inputs, records


def check_open_messages(plan, inputs):
    """Every open branch must be, message for message, the archived Llama call of the same condition."""
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    checked = 0
    for inp in inputs:
        snapshot = rebuild_snapshot(plan, by_id[inp["episode_id"]], inp)
        for name in CONDITIONS:
            text = branch_text(plan["prompts"], f"open|{name}", inp["a0"], inp["b"], inp["chance"])
            assert messages_hash(_messages(snapshot, text)) == inp["open_archived"][name]["messages_sha256"], \
                (inp["episode_id"], name)
            checked += 1
    return checked


def check_texts_equal_cs(texts):
    """The forty example messages must equal those of the frozen Llama CS design, character for character."""
    frozen = read_record(CS_DESIGN)["example_messages"]["texts"]
    assert texts == frozen, sorted(k for k in frozen if texts.get(k) != frozen[k])
    return len(texts)


def design(plan, inputs, records, inputs_sha256, frozen_run):
    groups = {r["episode"]["episode_id"]: r["duplicate_group"] for r in records}
    targets = {r["episode"]["episode_id"]: r["episode"]["target_item_id"] for r in records}
    used = [x["episode_id"] for x in inputs]
    texts = {branch: branch_text(plan["prompts"], branch, "A", "B", 1) for branch in branch_ids()}
    check_texts_equal_cs(texts)
    return {
        "version": VERSION, "note": NOTE,
        "status": "FROZEN before any R, S or reversed-order call on Llama-3.1-8B with biology questions; "
                  "confirmatory replication" if frozen_run else
                  "PROPOSED; not frozen; no model call may be made from it",
        "replicates": {"run": "rq3-repl-v1-llama-cs", "model": "meta-llama/Llama-3.1-8B-Instruct",
                       "design_sha256": sha256_file(CS_DESIGN),
                       "first_run": {"run": "rq3-confirm-v1", "model": "Qwen/Qwen2.5-7B-Instruct",
                                     "design_sha256": sha256_file(ROOT / "archive/manifests/study-v2-cs-rq3-confirm/"
                                                                         "design.json")}},
        "model": plan["settings"]["model"], "template_sha256": plan["template_sha256"],
        "date_string": plan["date_string"], "settings": plan["settings"],
        "conditions": {name: list(source) for name, source in CONDITIONS.items()},
        "variants": list(VARIANTS), "keep_lines": KEEP_LINES, "branches": branch_ids(),
        "example_messages": {"a0": "A", "b": "B", "texts": texts},
        "gpu": "L4", "smoke_episodes": SMOKE_EPISODES, "part_size": PART_SIZE, "parts": plan["parts"],
        "draw": dict(plan["draw"], drawn_groups=plan["drawn_groups"], drawn_groups_sha256=GROUP_LIST_SHA256),
        "size": {"planned_episodes": len(records), "blocked_excluded": len(records) - len(inputs),
                 "episodes": len(inputs), "targets": len({targets[e] for e in used}),
                 "duplicate_groups": len({groups[e] for e in used}), "calls_per_episode": len(branch_ids()),
                 "calls": planned_calls(len(inputs))},
        "source": {"cell": "study-repl-v1-llama-bio", "freeze_sha256": sha256_file(repl.MANIFEST / "freeze.json"),
                   "design_sha256": sha256_file(repl.MANIFEST / SOURCE_CELL / "design.json"),
                   "part_zip_sha256": {p.name: sha256_file(p) for p in sorted((SOURCE / "bundles").glob("*part-*.zip"))},
                   "rule": "the episodes of the drawn duplicate groups of the biology cell. a0 is Llama's archived "
                           "first answer and b the archived advice (pilot.study.choose_advice on Llama's "
                           "probabilities)."},
        "inputs": "inputs.jsonl beside this file (llama_input of every unblocked archived episode of the drawn groups)",
        "inputs_sha256": inputs_sha256, "plan_sha256": digest(plan),
        "run_rules": "L4 only. Every part is run once and kept whatever it shows; a part lost with its runtime is "
                     "run again from its start, unchanged. Nothing about the model's choices is computed or printed "
                     "during the run. The analysis is run locally, once, on the complete run.",
        "code_sha256": {n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in CODE + RUN_CODE},
        "analysis_sha256": {n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in ANALYSIS_CODE},
        "analysis_plan": analysis_plan()}


GPU_CHECK = ("assert 'L4' in (env['gpu_name'] or ''), env['gpu_name']",
             "assert env['gpu_name'] == 'NVIDIA L4', env['gpu_name']")
# The smoke test of the design note (section 10.4) is a gate here, where the CS run only printed a warning:
# archived input tokens (preflight), max |dp(b)| < 1e-4 on the re-run open calls, all labels valid, 40 branches
# per episode; and section 9: the part-1 digests of the smoke episodes equal the smoke digests.
SMOKE_GATE = ("""print('OPEN_VS_ARCHIVE', json.dumps(check), 'ok' if check['max_abs_p_b'] < 1e-4 and not check['other_input_tokens']
      else 'WARNING: the re-run open calls differ from the archived L4 calls; report this before the full run')
""", """tech = technical(smoke)
smoke_check = {**check, 'calls': tech['calls'], 'all_labels_valid': tech['valid_labels'] == tech['calls'],
               'branch_sets_as_planned': all(sorted(r['calls']) == sorted(branch_ids()) for r in smoke)}
smoke_check['pass'] = bool(check['max_abs_p_b'] < 1e-4 and not check['other_input_tokens']
                           and smoke_check['all_labels_valid'] and smoke_check['branch_sets_as_planned']
                           and tech['calls'] == len(inputs[:SMOKE_EPISODES]) * len(branch_ids()))
print('SMOKE_CHECK', json.dumps(smoke_check), 'ok' if smoke_check['pass'] else
      'FAIL: the smoke criterion of the design note is not met; the full run waits; report to Ran')
""")
FULL_GATE = (
    ("    assert 'smoke' in globals(), 'Run the smoke test cell first: its episodes are compared with part 1'\n",
     "    assert 'smoke' in globals(), 'Run the smoke test cell first: its episodes are compared with part 1'\n"
     "    assert smoke_check['pass'], 'The smoke check failed: the full run waits (design note, section 10.4)'\n"),
    ("            print('SAME_AS_SMOKE', [digests[r['episode_id']] == probability_digest(r) for r in smoke])\n",
     "            same = [digests[r['episode_id']] == probability_digest(r) for r in smoke]\n"
     "            print('SAME_AS_SMOKE', same)\n"
     "            assert all(same), 'Part 1 differs from the smoke test: stop and report (design note, section 9)'\n"),
    ("'technical': technical(records), 'open_vs_archive': check})",
     "'technical': technical(records), 'open_vs_archive': check,\n"
     "                                          'smoke_check': smoke_check})"),
)


def cells():
    """The four code cells of the CS notebook, with the run module of this run, the exact L4 check and the
    smoke gate of the design note."""
    out = [c.replace("from pilot.study_rq3_llama import", "from pilot.study_rq3_llama_bio import") for c in cs.cells()]
    assert "pilot.study_rq3_llama_bio import" in out[0] and "study_rq3_llama import" not in out[0]
    setup, smoke, full = 0, 1, 2                 # cs.cells(): SETUP + HELPERS, SMOKE, FULL, DOWNLOAD.
    assert out[setup].count(GPU_CHECK[0]) == 1 and out[smoke].count(SMOKE_GATE[0]) == 1
    out[setup] = out[setup].replace(*GPU_CHECK)
    out[smoke] = out[smoke].replace(SMOKE_GATE[0], SMOKE_GATE[1].replace("SMOKE_EPISODES", str(SMOKE_EPISODES)))
    assert "SMOKE_N" not in out[smoke] and "SMOKE_EPISODES" not in out[smoke]
    for old, new in FULL_GATE:
        assert out[full].count(old) == 1, old
        out[full] = out[full].replace(old, new)
    return out


def payload(plan, blob_inputs, frozen):
    import io
    import zipfile
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE + RUN_CODE:
            path = Path("pilot", name + ".py")
            z.writestr(zipfile.ZipInfo(str(path)), (ROOT / path).read_bytes(), zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("plan.json"), to_bytes(plan), zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("inputs.jsonl"), blob_inputs, zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("design.json"), to_bytes(frozen), zipfile.ZIP_DEFLATED)
    return mem.getvalue()


def build(manifest_dir, notebook_path, frozen_run):
    plan, inputs, records = build_inputs()
    check_open_messages(plan, inputs)
    manifest_dir, notebook_path = Path(manifest_dir), Path(notebook_path)
    blob_inputs = jsonl_bytes(inputs)
    frozen = design(plan, inputs, records, commit_bytes(manifest_dir / "inputs.jsonl", blob_inputs), frozen_run)
    commit_record(manifest_dir / "design.json", frozen)
    blob = payload(plan, blob_inputs, frozen)
    bootstrap = BOOTSTRAP.replace("os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'\n", "") \
                         .replace("Path('/content/study-v2')", f"Path('/content/{VERSION}-code')") \
                         .replace("PAYLOAD", repr(base64.b64encode(blob).decode())) \
                         .replace("EXPECTED", repr(hashlib.sha256(blob).hexdigest()))
    assert "IMPLICIT_TOKEN" not in bootstrap and f"{VERSION}-code" in bootstrap
    size = frozen["size"]
    book = nb.v4.new_notebook()
    book.cells = [
        nb.v4.new_markdown_cell(
            "# RQ3 replication: the choice set on Llama-3.1-8B, biology\n\n"
            + ("" if frozen_run else "**PROPOSED design, not frozen: the full run is refused.**\n\n")
            + "Confirmatory replication of `rq3-repl-v1-llama-cs` changed only in the questions. "
            f"{len(CONDITIONS)} conditions, each with four branches that differ only in the keep-or-change line "
            "(open, S, R, Rrev). "
            f"{size['episodes']} archived Llama biology episodes ({size['targets']} target questions in "
            f"{size['duplicate_groups']} duplicate groups, a seeded half of the biology groups), {size['calls']} "
            f"calls, in {len(plan['parts'])} parts. Run the first four code cells top to bottom on an L4 (the setup "
            "cell refuses any other GPU), read the smoke test (technical checks only), and only then tick RUN_FULL. "
            "Download each finished part. Nothing about the model's choices is printed here."),
        nb.v4.new_code_cell("%pip install -q transformers==5.20.2 accelerate jinja2"),
        nb.v4.new_code_cell(bootstrap), *[nb.v4.new_code_cell(c) for c in cells()]]
    book.metadata.update(accelerator="GPU", colab={"gpuType": "L4"},
                         kernelspec={"name": "python3", "display_name": "Python 3", "language": "python"})
    nb.validate(book)
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    nb.write(book, notebook_path)
    return notebook_path, size["episodes"], size["calls"], len(blob)


if __name__ == "__main__":
    args = sys.argv[1:]
    if args == ["--propose"]:
        folder, dest = PROPOSAL, NOTEBOOK_PROPOSED
    elif args == ["--freeze"]:
        folder, dest = MANIFEST, NOTEBOOK
    else:
        sys.exit(__doc__)
    path, n, calls, size = build(folder, dest, args == ["--freeze"])
    print(path, f"{n} episodes, {calls} calls, payload {size / 1e6:.2f} MB")
    print("design.json sha256", sha256_file(folder / "design.json"))
    print("inputs.jsonl sha256", sha256_file(folder / "inputs.jsonl"))
    print("notebook sha256", sha256_file(path))
