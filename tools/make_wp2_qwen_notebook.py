"""Build the design record and the Colab notebook of run A: wording Sets B and C on Qwen2.5-7B (pilot/study_wp2_qwen.py).

Design note: outputs/rq1-rq2-workplan/replication-prep/WP2_QWEN_SETS_BC_DESIGN_2026-12-04.md.

    .venv/bin/python tools/make_wp2_qwen_notebook.py --propose    # a proposal; the full run is refused
    .venv/bin/python tools/make_wp2_qwen_notebook.py --freeze     # after Ran's approval and predictions

Nearest frozen runs: the RQ3 confirmation on Qwen (tools/make_rq3_confirm_notebook.py: same model, same
600 archived conversations, same setup cell) and the RQ3 replication on Llama (tools/make_rq3_llama_notebook.py:
parts, one zip and checksum each, download cell). Reads confirmation-v4, rq3-confirm-v1 and the frozen
RQ3 confirmation inputs, never writes there. Frozen files are never overwritten.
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
import make_rq3_confirm_notebook as rq3c
import make_rq3_llama_notebook as llama_cs
from make_study_notebook import BOOTSTRAP, CODE
from pilot.storage import commit_bytes, commit_record, jsonl_bytes, read_jsonl, read_record, sha256_file, to_bytes
from pilot.study_ext import digest, rebuild_snapshot
from pilot.study_repl import WP2
from pilot.study_wp2_qwen import (BRANCHES, PART_SIZE, VERSION, branch_messages, branch_text_example, parts,
                                  planned_calls, wp2_input)
from pilot.prompts import messages_hash
from pilot.study_wp2_qwen_analysis import analysis_plan

MANIFEST = ROOT / "archive/manifests" / VERSION
PROPOSAL = ROOT / "archive/manifests" / f"{VERSION}-proposal"
NOTEBOOK = ROOT / "notebooks/wp2_qwen_cs_colab.ipynb"
NOTEBOOK_PROPOSED = ROOT / "notebooks/wp2_qwen_cs_colab_PROPOSED.ipynb"
NOTE = "outputs/rq1-rq2-workplan/replication-prep/WP2_QWEN_SETS_BC_DESIGN_2026-12-04.md"
RQ3C_INPUTS = ROOT / "archive/manifests/study-v2-cs-rq3-confirm/inputs.jsonl"
RQ3C_RUN = ROOT / "archive/study/rq3-confirm-v1"
LLAMA_MANIFESTS = (ROOT / "archive/study/study-repl-v1-llama-cs/part-01/manifest.json",
                   ROOT / "archive/study/study-repl-v1-llama-bio/part-01/manifest.json")
RUN_CODE = ("study_confirm", "study_confirm4", "study_ext", "study_mech", "study_repl", "study_rq3",
            "study_rq3_confirm", "study_wp2_qwen")
ANALYSIS_CODE = ("study_analysis", "study_repl", "study_repl_analysis", "study_wp2_qwen", "study_wp2_qwen_analysis")
SMOKE_EPISODES = 3
N_EPISODES = 600

SETUP = """import json, os, shutil, time
from pathlib import Path
from pilot.model import environment_info, load_qwen, load_tokenizer, model_facts, render_input, template_sha256
from pilot.record_confidence import sample
from pilot.storage import commit_record, read_jsonl, read_record, sha256_file
from pilot.study_wp2_qwen import (BRANCHES, branch_text_example, planned_calls, preflight, probability_digest,
                                  rerun_archived, run, technical)
plan = read_record(work / 'plan.json')
design = read_record(work / 'design.json')
inputs = read_jsonl(work / 'inputs.jsonl')
NAME = design['version']
settings = plan['settings']
env = environment_info()
print('RUN', NAME, '|', design['status'], '| GPU', env['gpu_name'], '|', env['packages'], flush=True)
assert env['packages']['transformers'] == '5.20.2', env['packages']
assert env['gpu_name'] == 'NVIDIA L4', env['gpu_name']    # L4 only: the archived Qwen RQ3 calls were made on an L4.
facts = model_facts(settings['model'])
tok = load_tokenizer(settings['model'])
assert template_sha256(tok) == plan['template_sha256'], 'Tokenizer chat template differs from the pilot'
render = lambda messages: render_input(tok, messages)['input_ids']
code_hashes = {p.name: sha256_file(p) for p in sorted((work / 'pilot').glob('*.py'))}
assert all(code_hashes[n + '.py'] == h for n, h in design['code_sha256'].items()), 'Code differs from the design'
print('PREFLIGHT', preflight(plan, inputs, render, facts['context_window']), flush=True)
loaded = load_qwen(settings, facts)
print('Model load (seconds)', loaded['load_seconds'], flush=True)
seed = settings['generation']['seed']
generate = lambda request: sample(loaded['model'], tok, request, seed)
"""

HELPERS = """parts = design['parts']
by_id = {x['episode_id']: x for x in inputs}
assert [eid for part in parts for eid in part] == [x['episode_id'] for x in inputs]
print('Episodes', len(inputs), '| branches each', len(BRANCHES), '| calls', planned_calls(len(inputs)),
      '| parts', len(parts))
"""

SMOKE = """# Smoke test: the first SMOKE_N episodes on the temporary disk. Technical checks only: this cell prints no
# probability and no answer. Run on every runtime: the DIGEST lines must be the same on all of them.
smoke = run(Path(f'/content/{NAME}-smoke'), plan, inputs[:SMOKE_N], env, code_hashes, render, generate,
            facts['context_window'])
print('TECHNICAL', json.dumps(technical(smoke)))
print('Branch sets as planned:', all(sorted(r['calls']) == sorted(BRANCHES) for r in smoke))
print('Max allocated GiB:', round(max(c['result']['peak_gpu_bytes'] for r in smoke for c in r['calls'].values()) / 2**30, 2))
# Pass criterion fixed in the design note: the archived Qwen RQ3 open calls (L4) of these episodes, run again,
# have the same messages and input tokens and |p(b) new - p(b) archived| < 1e-4.
smoke_check = rerun_archived(plan, inputs[:SMOKE_N], render, generate, facts['context_window'])
# The rest of the criterion: every new call has a valid label set; the twelve planned branches exist in each episode.
tech = technical(smoke)
smoke_check.update(new_calls=tech['calls'], all_labels_valid=tech['valid_labels'] == tech['calls'],
                   branch_sets_as_planned=all(sorted(r['calls']) == sorted(BRANCHES) for r in smoke))
smoke_check['pass'] = bool(smoke_check['pass'] and smoke_check['all_labels_valid']
                           and smoke_check['branch_sets_as_planned'] and tech['calls'] == SMOKE_N * len(BRANCHES))
print('ARCHIVED_RQ3_OPEN', json.dumps(smoke_check), 'ok' if smoke_check['pass'] else
      'FAIL: the smoke criterion of the design note is not met; the full run waits; report to Ran')
# The new message texts, with a placeholder advice label B, never an episode's own.
for branch in SHOWN:
    print('--- branch', branch)
    print(branch_text_example(plan, branch))
for r in smoke:
    print('DIGEST', r['episode_id'], probability_digest(r))
print('SMOKE_DONE')
"""

FULL = """# The run, in parts. Locked: tick RUN_FULL only after the smoke test was read and passed.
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
    assert smoke_check['pass'], 'The smoke comparison failed: report it before the full run'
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
        commit_record(OUT / 'part.json', {'run': NAME, 'part': k, 'episodes': parts[k - 1], 'digests': digests,
                                          'technical': technical(records), 'smoke_check': smoke_check})
        made = shutil.make_archive(zip_path[:-4], 'zip', OUT)
        print('PART_DONE', k, json.dumps(technical(records)), '| ZIP', made, os.path.getsize(made),
              sha256_file(made), flush=True)
    print('RUN_CELL_DONE', sorted(p.name for p in Path('/content').glob(f'{NAME}-part-*.zip')))
"""


def build_inputs():
    """The confirmation-v4 plan, one input per episode (the frozen RQ3 confirmation input plus its archived
    open calls), and the archived confirmation-v4 records."""
    plan, inputs, records = rq3c.build_confirm_inputs()
    assert read_jsonl(RQ3C_INPUTS) == inputs, "The rebuilt inputs are not the frozen RQ3 confirmation inputs"
    rq3 = {inp["episode_id"]: read_record(RQ3C_RUN / "episodes" / f"{inp['episode_id']}.json") for inp in inputs}
    out = [wp2_input(inp, rq3[inp["episode_id"]]) for inp in inputs]
    assert len(out) == N_EPISODES
    plan = dict(plan, wp2_parts=parts(out))
    return plan, out, records


def check_texts(plan, inputs, records):
    """Set A messages equal the archived confirmation-v4 calls; Sets B and C equal the Llama manifests."""
    by_episode = {e["episode_id"]: e for e in plan["episodes"]}
    archived = {r["episode"]["episode_id"]: r for r in records}
    checked = 0
    for inp in inputs:
        snapshot = rebuild_snapshot(plan, by_episode[inp["episode_id"]], inp)
        for branch in ("R2-none", "R10-none", "V-poor", "V-strong"):
            assert messages_hash(branch_messages(plan, snapshot, branch, inp["b"])) == \
                archived[inp["episode_id"]]["calls"][branch]["messages_sha256"], (inp["episode_id"], branch)
            checked += 1
    for path in LLAMA_MANIFESTS:
        llama = read_record(path)
        assert llama["prompts_sha256"] == plan["prompts"]["sha256"], path
        for branch in BRANCHES:
            assert branch_text_example(plan, branch) == llama["branch_texts"][branch], (path, branch)
    # Every advice label (design note section 4): the label slots are where the texts for "B" and "C" differ; each
    # label's text must be that template with the label in the slots, so equality with the Llama text for "B"
    # carries to every label.
    for branch in BRANCHES:
        text_b, text_c = branch_text_example(plan, branch, "B"), branch_text_example(plan, branch, "C")
        assert len(text_b) == len(text_c), branch
        template = "".join("\x00" if x != y else x for x, y in zip(text_b, text_c))
        assert template.count("\x00") >= 1 and template.replace("\x00", "B") == text_b, branch
        for label in sorted({inp["b"] for inp in inputs}):
            assert branch_text_example(plan, branch, label) == template.replace("\x00", label), (branch, label)
            checked += 1
    assert set(WP2) <= set(BRANCHES)
    return checked


def design(plan, inputs, inputs_sha256, frozen_run):
    return {
        "version": VERSION, "note": NOTE,
        "status": "FROZEN before any Set B or Set C call on Qwen2.5-7B; confirmatory for Qwen" if frozen_run else
                  "PROPOSED; not frozen; no model call may be made from it",
        "model": plan["settings"]["model"], "template_sha256": plan["template_sha256"], "settings": plan["settings"],
        "branches": list(BRANCHES),
        "example_messages": {"b": "B", "texts": {b: branch_text_example(plan, b) for b in BRANCHES}},
        "gpu": "L4", "smoke_episodes": SMOKE_EPISODES, "part_size": PART_SIZE, "parts": plan["wp2_parts"],
        "size": {"episodes": len(inputs), "blocked_excluded": 0, "targets": len({e["target_item_id"] for e in
                                                                                plan["episodes"]}),
                 "duplicate_groups": len({plan["items"][e["target_item_id"]]["duplicate_group"] for e in
                                          plan["episodes"]}),
                 "calls_per_episode": len(BRANCHES), "calls": planned_calls(len(inputs))},
        "source": {"conversations": "archive/study/confirmation-v4", "confirmation_zip_sha256":
                   sha256_file(rq3c.CONFIRMATION_ZIP), "rq3_inputs_sha256": sha256_file(RQ3C_INPUTS),
                   "smoke_reference": "archive/study/rq3-confirm-v1 (Qwen, L4)",
                   "smoke_reference_zip_sha256": sha256_file(ROOT / "archive/study/rq3-confirm-v1.zip"),
                   "llama_manifest_sha256": {str(p.relative_to(ROOT)): sha256_file(p) for p in LLAMA_MANIFESTS}},
        "inputs": "inputs.jsonl beside this file (the frozen RQ3 confirmation inputs, plus the archived open calls "
                  "of rq3-confirm-v1 for the smoke comparison)",
        "inputs_sha256": inputs_sha256, "plan_sha256": digest(plan),
        "run_rules": "L4 only. The smoke comparison must pass before the full run. Every part is run once and kept "
                     "whatever it shows; a part lost with its runtime is run again from its start, unchanged. "
                     "Nothing about the model's choices is computed or printed during the run. The analysis is run "
                     "locally, once, on the complete run.",
        "code_sha256": {n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in CODE + RUN_CODE},
        "analysis_sha256": {n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in ANALYSIS_CODE},
        "analysis_plan": analysis_plan()}


def cells():
    shown = ("B-R2", "B-strong", "C-R10", "C-high")
    return [SETUP + HELPERS, SMOKE.replace("SMOKE_N", str(SMOKE_EPISODES)).replace("SHOWN", repr(shown)), FULL,
            llama_cs.DOWNLOAD]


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


def build(manifest_dir, notebook_path, frozen_run):
    plan, inputs, records = build_inputs()
    check_texts(plan, inputs, records)
    manifest_dir, notebook_path = Path(manifest_dir), Path(notebook_path)
    blob_inputs = jsonl_bytes(inputs)
    frozen = design(plan, inputs, commit_bytes(manifest_dir / "inputs.jsonl", blob_inputs), frozen_run)
    commit_record(manifest_dir / "design.json", frozen)
    blob = payload(plan, blob_inputs, frozen)
    bootstrap = BOOTSTRAP.replace("Path('/content/study-v2')", f"Path('/content/{VERSION}-code')") \
                         .replace("PAYLOAD", repr(base64.b64encode(blob).decode())) \
                         .replace("EXPECTED", repr(hashlib.sha256(blob).hexdigest()))
    assert f"{VERSION}-code" in bootstrap
    size = frozen["size"]
    book = nb.v4.new_notebook()
    book.cells = [
        nb.v4.new_markdown_cell(
            "# Wording Sets B and C on Qwen2.5-7B, computer science\n\n"
            + ("" if frozen_run else "**PROPOSED design, not frozen: the full run is refused.**\n\n")
            + f"Confirmatory for Qwen. {size['episodes']} archived confirmation episodes ({size['targets']} target "
            f"questions in {size['duplicate_groups']} duplicate groups), {len(BRANCHES)} branches each (Sets B and C, "
            f"and Set A again as description), {size['calls']} calls, in {len(plan['wp2_parts'])} parts. Every "
            "branch continues the archived Qwen conversation. Run the first four code cells top to bottom on an L4 "
            "(the setup cell refuses any other GPU), read the smoke test (technical checks only; its comparison "
            "with the archived calls must pass), and only then tick RUN_FULL. Download each finished part. "
            "Nothing about the model's choices is printed here."),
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
