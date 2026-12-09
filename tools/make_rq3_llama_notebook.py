"""Build the design record and the Colab notebook of the RQ3 replication on Llama-3.1-8B (pilot/study_rq3_llama.py).

Design note: outputs/rq3-planning/RQ3_LLAMA_REPLICATION_2026-12-02.md.

Two uses, from the project root:

    .venv/bin/python tools/make_rq3_llama_notebook.py --propose
        Writes the PROPOSED design (both candidate families, nothing chosen) to
        archive/manifests/rq3-repl-v1-llama-cs-proposal/ and a notebook marked PROPOSED. Not a freeze.

    .venv/bin/python tools/make_rq3_llama_notebook.py --freeze --family three|four
        Only after Ran approved the design, chose the tested family and wrote his predictions.
        Writes the frozen design to archive/manifests/rq3-repl-v1-llama-cs/ and the notebook to run.

Reads the archived Llama replication cell (archive/study/study-repl-v1-llama-cs; never writes there),
checks that the plan is the frozen one, that every archived episode it uses has the probability
digest its part recorded, and that every open branch is, message for message, the archived Llama
call. Destinations are parameters of build(), so the tests build into a temporary directory. Frozen
files are never overwritten: a change after the freeze needs a new version.
"""
import base64
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import nbformat as nb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import make_replication_notebook as repl
from make_study_notebook import BOOTSTRAP, CODE
from pilot.prompts import messages_hash
from pilot.storage import commit_bytes, commit_record, jsonl_bytes, read_record, sha256_file, to_bytes
from pilot.study_ext import digest, rebuild_snapshot
from pilot.study_repl import probability_digest as archived_digest
from pilot.study_rq3 import _messages
from pilot.study_rq3_confirm import CONDITIONS, KEEP_LINES, VARIANTS, branch_ids, branch_text, planned_calls
from pilot.study_rq3_llama import PART_SIZE, VERSION, llama_input, parts
from pilot.study_rq3_llama_analysis import FAMILIES, analysis_plan

MANIFEST = ROOT / "archive/manifests" / VERSION
PROPOSAL = ROOT / "archive/manifests" / f"{VERSION}-proposal"
NOTEBOOK = ROOT / "notebooks/rq3_llama_cs_colab.ipynb"
NOTEBOOK_PROPOSED = ROOT / "notebooks/rq3_llama_cs_colab_PROPOSED.ipynb"
SOURCE_CELL = "llama-cs"
SOURCE = ROOT / "archive/study/study-repl-v1-llama-cs"
NOTE = "outputs/rq3-planning/RQ3_LLAMA_REPLICATION_2026-12-02.md"
RUN_CODE = ("study_ext", "study_mech", "study_rq3", "study_rq3_confirm", "study_rq3_llama")
ANALYSIS_CODE = ("study_analysis", "study_rq3_analysis", "study_rq3_confirm_analysis", "study_rq3_llama_analysis")
SMOKE_EPISODES = 3
N_PLANNED, N_EPISODES = 600, 596      # confirmation episodes in the Llama cell; those with a valid first answer.

SETUP = """import json, os, shutil, time
from pathlib import Path
from google.colab import userdata
os.environ['HF_TOKEN'] = userdata.get('HF_TOKEN')        # Ran's read token from Colab secrets. Never printed.
from pilot.label_probs import label_token_ids
from pilot.model import environment_info, load_qwen, load_tokenizer, model_facts, template_sha256
from pilot.record_confidence import sample
from pilot.storage import commit_record, read_jsonl, read_record, sha256_file
from pilot.study_rq3_llama import (VARIANTS, archive_difference, branch_ids, branch_text, planned_calls, preflight,
                                   probability_digest, run, technical)
plan = read_record(work / 'plan.json')
design = read_record(work / 'design.json')
inputs = read_jsonl(work / 'inputs.jsonl')
NAME = design['version']
settings = plan['settings']
env = environment_info()
print('RUN', NAME, '|', design['status'], '| GPU', env['gpu_name'], '|', env['packages'], flush=True)
assert env['packages']['transformers'] == '5.20.2', env['packages']
assert 'L4' in (env['gpu_name'] or ''), env['gpu_name']    # L4 only: the archived Llama calls were made on an L4.
facts = model_facts(settings['model'])
tok = load_tokenizer(settings['model'])
assert template_sha256(tok) == plan['template_sha256'], 'The chat template differs from the pinned one'
def render(messages):                                      # The pinned date keeps the input the same on every day.
    text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                   date_string=plan['date_string'])
    return tok(text, add_special_tokens=False)['input_ids']
demo = render([{'role': 'system', 'content': 'S'}, {'role': 'user', 'content': 'U'}])
assert demo.count(tok.bos_token_id) == 1 and demo[0] == tok.bos_token_id, 'Exactly one begin-of-text token'
print('Answer labels', label_token_ids(tok, list('ABCDEFGHIJ')))
code_hashes = {p.name: sha256_file(p) for p in sorted((work / 'pilot').glob('*.py'))}
assert all(code_hashes[n + '.py'] == h for n, h in design['code_sha256'].items()), 'Code differs from the design'
# Lengths, and every open branch equal to the archived Llama call in text and in input tokens. No model call.
print('PREFLIGHT', preflight(plan, inputs, render, facts['context_window']), flush=True)
loaded = load_qwen(settings, facts)                        # A generic BF16 loader, despite its name.
print('Model load (seconds)', loaded['load_seconds'], flush=True)
seed = settings['generation']['seed']
generate = lambda request: sample(loaded['model'], tok, request, seed)
"""

# Second half of the setup cell: needs no model, so the tests run it with a stand-in.
HELPERS = """parts = design['parts']
by_id = {x['episode_id']: x for x in inputs}
assert [eid for part in parts for eid in part] == [x['episode_id'] for x in inputs]
def open_check(part_inputs, records):                      # Re-run open calls against the archived ones. Technical.
    diff = archive_difference(part_inputs, records)
    return {'max_abs_p_b': max(d['max_abs'] for d in diff.values()),
            'other_input_tokens': sum(d['other_input_tokens'] for d in diff.values())}
print('Episodes', len(inputs), '| branches each', len(branch_ids()), '| calls', planned_calls(len(inputs)),
      '| parts', len(parts))
"""

SMOKE = """# Smoke test: the first SMOKE_N episodes on the temporary disk. Technical checks only: this cell prints no
# probability and no answer. Run on every runtime: the DIGEST lines must be the same on all of them.
smoke = run(Path(f'/content/{NAME}-smoke'), plan, inputs[:SMOKE_N], env, code_hashes, render, generate,
            facts['context_window'])
print('TECHNICAL', json.dumps(technical(smoke)))
print('Branch sets as planned:', all(sorted(r['calls']) == sorted(branch_ids()) for r in smoke))
print('Max allocated GiB:', round(max(c['result']['peak_gpu_bytes'] for r in smoke for c in r['calls'].values()) / 2**30, 2))
check = open_check(inputs[:SMOKE_N], smoke)
print('OPEN_VS_ARCHIVE', json.dumps(check), 'ok' if check['max_abs_p_b'] < 1e-4 and not check['other_input_tokens']
      else 'WARNING: the re-run open calls differ from the archived L4 calls; report this before the full run')
# The new message texts, with placeholder labels (first answer A, peer answer B), never an episode's own.
for name in SHOWN:
    for variant in VARIANTS:
        print('--- branch', variant + '|' + name)
        print(branch_text(plan['prompts'], variant + '|' + name, 'A', 'B', 1))
for r in smoke:
    print('DIGEST', r['episode_id'], probability_digest(r))
print('SMOKE_DONE')
"""

FULL = """# The run, in parts. Locked: tick RUN_FULL only after the smoke test was read.
# PARTS: for example "1-4" or "2,4". A finished part (its zip exists) is skipped; an unfinished one resumes.
# The disk is erased when the runtime ends: download each finished part.
RUN_FULL = False  #@param {type:"boolean"}
PARTS = "all"  #@param {type:"string"}
def wanted(text):
    if text.strip() == 'all':
        return list(range(1, len(parts) + 1))
    out = []
    for piece in text.split(','):
        a, _, b = piece.strip().partition('-')
        out += list(range(int(a), int(b or a) + 1))
    return out
if RUN_FULL:
    assert design['status'].startswith('FROZEN'), 'This notebook was built from a proposed design: not for the run'
    assert 'smoke' in globals(), 'Run the smoke test cell first: its episodes are compared with part 1'
    for k in wanted(PARTS):
        zip_path = f'/content/{NAME}-part-{k:02d}.zip'
        if os.path.exists(zip_path):
            print('PART_SKIPPED', k)
            continue
        OUT = Path(f'/content/{NAME}/part-{k:02d}')
        part_inputs = [by_id[eid] for eid in parts[k - 1]]
        def progress(done, total, eid, k=k):
            if done % 10 == 0 or done == total:
                print(f'part {k}: {done}/{total} {eid}', flush=True)
        records = run(OUT, plan, part_inputs, env, code_hashes, render, generate, facts['context_window'], progress)
        digests = {r['episode_id']: probability_digest(r) for r in records}
        if k == 1:
            print('SAME_AS_SMOKE', [digests[r['episode_id']] == probability_digest(r) for r in smoke])
        check = open_check(part_inputs, records)
        commit_record(OUT / 'part.json', {'run': NAME, 'part': k, 'episodes': parts[k - 1], 'digests': digests,
                                          'technical': technical(records), 'open_vs_archive': check})
        made = shutil.make_archive(zip_path[:-4], 'zip', OUT)
        print('PART_DONE', k, json.dumps(technical(records)), '| OPEN_VS_ARCHIVE', json.dumps(check), '| ZIP', made,
              os.path.getsize(made), sha256_file(made), flush=True)
    print('RUN_CELL_DONE', sorted(p.name for p in Path('/content').glob(f'{NAME}-part-*.zip')))
"""

DOWNLOAD = """# Download of finished parts as one bundle. Kept in its own cell; run only with Ran's permission.
DOWNLOAD = False  #@param {type:"boolean"}
BUNDLE_PARTS = "all"  #@param {type:"string"}
if DOWNLOAD:
    import zipfile
    from google.colab import files
    have = sorted(Path('/content').glob(f'{NAME}-part-*.zip'))
    if BUNDLE_PARTS.strip() != 'all':
        have = [p for p in have if int(p.stem[-2:]) in wanted(BUNDLE_PARTS)]
    bundle = f'/content/{NAME}-parts-{have[0].stem[-2:]}-{have[-1].stem[-2:]}.zip'
    with zipfile.ZipFile(bundle, 'w', zipfile.ZIP_STORED) as z:
        for p in have:
            z.write(p, p.name)
            print('IN_BUNDLE', p.name, os.path.getsize(p), sha256_file(p))
    print('BUNDLE', bundle, os.path.getsize(bundle), sha256_file(bundle))
    files.download(bundle)
"""


def source_records(plan):
    """The archived Llama record of every confirmation episode, each checked against its part's digest."""
    where, digests = {}, {}
    for folder in sorted(SOURCE.glob("part-*")):
        part = read_record(folder / "part.json")
        for eid in part["episodes"]:
            where[eid], digests[eid] = folder, part["digests"][eid]
    records = []
    for episode in plan["episodes"]:
        eid = episode["episode_id"]
        record = read_record(where[eid] / "episodes" / f"{eid}.json")
        assert record["episode"] == episode, eid
        assert archived_digest(record) == digests[eid], f"{eid}: the archived record is not the one its part recorded"
        records.append(record)
    return records


def build_inputs():
    """The plan of this run, one input per unblocked confirmation episode of the Llama cell, and the archived records."""
    _, cs, _ = repl.cs_plan()
    frozen = read_record(repl.MANIFEST / SOURCE_CELL / "design.json")
    assert hashlib.sha256(to_bytes(cs)).hexdigest() == frozen["plan_sha256"], "The rebuilt plan is not the frozen one"
    confirmation = [e for e in cs["episodes"] if e["phase"] == "confirmation"]
    assert len(confirmation) == N_PLANNED, len(confirmation)
    plan = dict(cs, cell="llama-cs-rq3", episodes=confirmation)
    records = source_records(plan)
    inputs = [llama_input(r) for r in records if not r["advice"]["blocked"]]
    assert len(inputs) == N_EPISODES and all(x["a0"] != x["b"] for x in inputs), len(inputs)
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


def design(plan, inputs, records, inputs_sha256, family):
    """What is fixed before the run. family None: a proposal that carries both candidate analysis plans."""
    groups = {r["episode"]["episode_id"]: r["duplicate_group"] for r in records}
    targets = {r["episode"]["episode_id"]: r["episode"]["target_item_id"] for r in records}
    used = [x["episode_id"] for x in inputs]
    out = {
        "version": VERSION, "note": NOTE,
        "status": "PROPOSED; not frozen; no model call may be made from it" if family is None else
                  "FROZEN before any R, S or reversed-order call on Llama-3.1-8B; confirmatory replication",
        "replicates": {"run": "rq3-confirm-v1", "model": "Qwen/Qwen2.5-7B-Instruct",
                       "design_sha256": sha256_file(ROOT / "archive/manifests/study-v2-cs-rq3-confirm/design.json")},
        "model": plan["settings"]["model"], "template_sha256": plan["template_sha256"],
        "date_string": plan["date_string"], "settings": plan["settings"],
        "conditions": {name: list(source) for name, source in CONDITIONS.items()},
        "variants": list(VARIANTS), "keep_lines": KEEP_LINES, "branches": branch_ids(),
        "example_messages": {"a0": "A", "b": "B", "texts": {branch: branch_text(plan["prompts"], branch, "A", "B", 1)
                                                            for branch in branch_ids()}},
        "gpu": "L4", "smoke_episodes": SMOKE_EPISODES, "part_size": PART_SIZE, "parts": plan["parts"],
        "size": {"planned_episodes": len(records), "blocked_excluded": len(records) - len(inputs),
                 "episodes": len(inputs), "targets": len({targets[e] for e in used}),
                 "duplicate_groups": len({groups[e] for e in used}), "calls_per_episode": len(branch_ids()),
                 "calls": planned_calls(len(inputs))},
        "source": {"cell": "study-repl-v1-llama-cs", "freeze_sha256": sha256_file(repl.MANIFEST / "freeze.json"),
                   "design_sha256": sha256_file(repl.MANIFEST / SOURCE_CELL / "design.json"),
                   "part_zip_sha256": {p.name: sha256_file(p) for p in sorted((SOURCE / "bundles").glob("*part-*.zip"))},
                   "rule": "the confirmation episodes of the cell: the target and history questions of "
                           "confirmation-v4, on which the Qwen RQ3 confirmation ran. a0 is Llama's archived first "
                           "answer and b the archived advice (pilot.study.choose_advice on Llama's probabilities)."},
        "inputs": "inputs.jsonl beside this file (llama_input of every unblocked archived episode)",
        "inputs_sha256": inputs_sha256, "plan_sha256": digest(plan),
        "run_rules": "L4 only. Every part is run once and kept whatever it shows; a part lost with its runtime is "
                     "run again from its start. Nothing about the model's choices is computed or printed during "
                     "the run. The analysis is run locally, once, on the complete run.",
        "code_sha256": {n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in CODE + RUN_CODE},
        "analysis_sha256": {n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in ANALYSIS_CODE}}
    if family is None:
        out["open_decision"] = ("Ran chooses the tested family before the freeze: 'three' (the Qwen family; the "
                                "balanced gap is the headline estimate with an interval, no test) or 'four' (the "
                                "balanced gap is tested too, Holm over four)")
        out["analysis_plan_options"] = {key: analysis_plan(key) for key in FAMILIES}
    else:
        out["analysis_plan"] = analysis_plan(family)
    return out


def payload(plan, blob_inputs, frozen):
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE + RUN_CODE:
            path = Path("pilot", name + ".py")
            z.writestr(zipfile.ZipInfo(str(path)), (ROOT / path).read_bytes(), zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("plan.json"), to_bytes(plan), zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("inputs.jsonl"), blob_inputs, zipfile.ZIP_DEFLATED)
        z.writestr(zipfile.ZipInfo("design.json"), to_bytes(frozen), zipfile.ZIP_DEFLATED)
    return mem.getvalue()


def cells():
    """The four code cells after the install and unpack cells, as source text."""
    shown = ("BARE", "R0", "V-strong")
    return [SETUP + HELPERS, SMOKE.replace("SMOKE_N", str(SMOKE_EPISODES)).replace("SHOWN", repr(shown)), FULL, DOWNLOAD]


def build(manifest_dir, notebook_path, family):
    """family: 'three' or 'four' (a freeze, Ran's choice) or None (a proposal)."""
    assert family is None or family in FAMILIES, family
    plan, inputs, records = build_inputs()
    check_open_messages(plan, inputs)
    manifest_dir, notebook_path = Path(manifest_dir), Path(notebook_path)
    blob_inputs = jsonl_bytes(inputs)
    frozen = design(plan, inputs, records, commit_bytes(manifest_dir / "inputs.jsonl", blob_inputs), family)
    commit_record(manifest_dir / "design.json", frozen)
    blob = payload(plan, blob_inputs, frozen)
    # The gated model needs the token, so the hub may use it here (the Qwen notebooks forbid that).
    bootstrap = BOOTSTRAP.replace("os.environ['HF_HUB_DISABLE_IMPLICIT_TOKEN'] = '1'\n", "") \
                         .replace("Path('/content/study-v2')", f"Path('/content/{VERSION}-code')") \
                         .replace("PAYLOAD", repr(base64.b64encode(blob).decode())) \
                         .replace("EXPECTED", repr(hashlib.sha256(blob).hexdigest()))
    assert "IMPLICIT_TOKEN" not in bootstrap and f"{VERSION}-code" in bootstrap
    size = frozen["size"]
    book = nb.v4.new_notebook()
    book.cells = [
        nb.v4.new_markdown_cell(
            "# RQ3 replication: the choice set on Llama-3.1-8B, computer science\n\n"
            + ("**PROPOSED design, not frozen: the full run is refused.**\n\n" if family is None else "")
            + f"Confirmatory replication of the Qwen run `rq3-confirm-v1`. {len(CONDITIONS)} conditions, each with "
            "four branches that differ only in the keep-or-change line: open (every option allowed), S (the two "
            "answers named, every option allowed), R (only the first answer or the peer's answer; first answer named "
            f"first) and Rrev (the same restriction, the peer's answer named first). {size['episodes']} archived "
            f"Llama episodes ({size['targets']} target questions in {size['duplicate_groups']} duplicate groups), "
            f"{size['calls']} calls, in {len(plan['parts'])} parts. Every branch continues the archived Llama "
            "conversation; the open branches are run again here. Run the first four code cells top to bottom on an "
            "L4 (the setup cell refuses any other GPU), read the smoke test (technical checks only), and only then "
            "tick RUN_FULL. Nothing about the model's choices is printed here; the analysis is run locally on the "
            "complete run."),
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
        dest, n, calls, size = build(PROPOSAL, NOTEBOOK_PROPOSED, None)
    elif len(args) == 3 and args[0] == "--freeze" and args[1] == "--family" and args[2] in FAMILIES:
        dest, n, calls, size = build(MANIFEST, NOTEBOOK, args[2])
    else:
        sys.exit(__doc__)
    folder = PROPOSAL if args == ["--propose"] else MANIFEST
    print(dest, f"{n} episodes, {calls} calls, payload {size / 1e6:.2f} MB")
    print("design.json sha256", sha256_file(folder / "design.json"))
    print("inputs.jsonl sha256", sha256_file(folder / "inputs.jsonl"))
    print("notebook sha256", sha256_file(dest))
