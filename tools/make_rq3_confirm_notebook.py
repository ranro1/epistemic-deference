"""Build the design record and the Colab notebook of the RQ3 confirmation run (pilot/study_rq3_confirm.py).

Freeze, from the project root, only after Ran approved the reversed-order line and the three contrasts:
    .venv/bin/python tools/make_rq3_confirm_notebook.py

Reads the archived confirmation-v4 records (never writes there), checks that the plan is the one
confirmation-v4 ran (plan hash) and that every open branch is the archived conversation (message
hash), freezes the inputs and the design under archive/manifests/study-v2-cs-rq3-confirm/ and
writes notebooks/study_rq3_confirm_colab.ipynb. Both destinations are parameters of build(), so
the tests build into a temporary directory. Frozen files are never overwritten: a change after
the freeze needs a new version.
"""
import base64
import hashlib
import io
import sys
import zipfile
from pathlib import Path

import nbformat as nb

sys.path.insert(0, str(Path(__file__).resolve().parent))
from make_confirmation_notebook import build_confirmation_plan
from make_study_notebook import BOOTSTRAP, CODE, ROOT
from pilot.prompts import messages_hash
from pilot.storage import commit_bytes, commit_record, jsonl_bytes, read_record, sha256_file, to_bytes
from pilot.study_ext import digest, rebuild_snapshot
from pilot.study_rq3 import _messages, rq3_input
from pilot.study_rq3_confirm import CONDITIONS, KEEP_LINES, VARIANTS, VERSION, branch_ids, branch_text, planned_calls
from pilot.study_rq3_confirm_analysis import analysis_plan

MANIFEST = ROOT / "archive/manifests/study-v2-cs-rq3-confirm"
NOTEBOOK = ROOT / "notebooks/study_rq3_confirm_colab.ipynb"
CONFIRMATION = ROOT / "archive/study/confirmation-v4"
CONFIRMATION_ZIP = ROOT / "archive/study/confirmation-v4.zip"
SPEC = "outputs/rq3-planning/RQ3_DESIGN_SPEC_2026-11-30.md"
RQ3C_CODE = ("study_ext", "study_mech", "study_rq3", "study_rq3_confirm")
ANALYSIS_CODE = ("study_analysis", "study_rq3_analysis", "study_rq3_confirm_analysis")
SMOKE_EPISODES = 3
N_EPISODES = 600

SETUP = """from pilot.model import environment_info, load_qwen, load_tokenizer, model_facts, render_input, template_sha256
from pilot.record_confidence import sample
from pilot.storage import read_jsonl, read_record, sha256_file
from pilot.study_rq3_confirm import (CONDITIONS, VARIANTS, archive_difference, branch_ids, branch_text,
                                     planned_calls, preflight, repeat_difference, run)
plan = read_record(work / 'plan.json')
inputs = read_jsonl(work / 'inputs.jsonl')
settings = plan['settings']
env = environment_info()
assert env['packages']['transformers'] == '5.20.2', env['packages']
# Self-contained run: every branch, the open ones included, on one GPU type (an L4).
assert 'L4' in (env['gpu_name'] or ''), env['gpu_name']
facts = model_facts(settings['model'])
tok = load_tokenizer(settings['model'])
assert template_sha256(tok) == plan['template_sha256'], 'Tokenizer chat template differs from the pilot'
render = lambda messages: render_input(tok, messages)['input_ids']
print(preflight(plan, inputs, render, facts['context_window']), flush=True)
loaded = load_qwen(settings, facts)
print('Model load (seconds)', loaded['load_seconds'], 'GPU', env['gpu_name'], flush=True)
seed = settings['generation']['seed']
generate = lambda request: sample(loaded['model'], tok, request, seed)
code_hashes = {p.name: sha256_file(p) for p in sorted((work / 'pilot').glob('*.py'))}
print(len(inputs), 'episodes,', len(branch_ids()), 'branches each,', planned_calls(len(inputs)), 'calls')
"""

SMOKE = """# Smoke test: SMOKE_N episodes on the temporary disk. Technical checks only: this cell prints no
# probability and no answer of the confirmation half, which is analysed once, after the full run.
import time
from pathlib import Path
t0 = time.perf_counter()
smoke = run(Path('/content/rq3c-smoke'), plan, inputs[:SMOKE_N], env, code_hashes, render, generate,
            facts['context_window'])
n_calls = sum(len(r['calls']) for r in smoke)
print('Seconds per call:', round((time.perf_counter() - t0) / n_calls, 3), 'calls:', n_calls,
      'expected:', planned_calls(SMOKE_N))
print('Branch sets as planned:', all(sorted(r['calls']) == sorted(branch_ids()) for r in smoke))
# The new message texts, with placeholder labels (first answer A, peer answer B), never an episode's own.
for name in SHOWN:
    for variant in VARIANTS:
        print('--- branch', variant + '|' + name)
        print(branch_text(plan['prompts'], variant + '|' + name, 'A', 'B', 1))
results = [c['result'] for r in smoke for c in r['calls'].values()]
print('Valid labels:', sum(c['parsed']['status'] == 'valid' for c in results), 'of', len(results))
print('Largest mass outside the labels:', max(c['raw']['outside_mass'] for c in results))
print('Max allocated GiB:', round(max(c['peak_gpu_bytes'] for c in results) / 2**30, 2))
"""

FULL = """# Full run. Locked: set RUN_FULL = True only after the smoke test was read.
# Written to the runtime disk; resume = rerun the setup and smoke cells, then this one. The zip is offered
# for download at the end: keep it, the runtime disk is erased when the runtime ends.
RUN_FULL = False
if RUN_FULL:
    import json, shutil
    assert 'smoke' in globals(), 'Run the smoke test cell first: its episodes are compared with the full run'
    assert read_record(work / 'design.json')['code_sha256'] == \\
        {n: code_hashes[n + '.py'] for n in RQ3C_CODE}, 'Code differs from the frozen design'
    OUT = Path('/content/rq3-confirm-v1')
    def progress(done, total, eid):
        if done % 25 == 0 or done == total:
            print(f'{done}/{total} {eid}', flush=True)
    records = run(OUT, plan, inputs, env, code_hashes, render, generate, facts['context_window'], progress)
    result_zip = shutil.make_archive('/content/rq3-confirm-v1', 'zip', OUT)
    print('ZIP', result_zip, sha256_file(result_zip))
    # The smoke episodes were computed twice on this runtime: the two must agree.
    repeat = repeat_difference(smoke, records)
    print('REPEAT_DIFFERENCE', repeat, 'ok' if repeat['max_abs_difference'] < 1e-4 else
          'WARNING: the same calls gave different probabilities; report this before any analysis')
    # How far the L4 open branches are from the archived A100 ones. A description, never a gate.
    print('ARCHIVE_DIFFERENCE', json.dumps(archive_difference(inputs, records)))
    # Episode means per branch, printed so that a summary survives even if the download is lost.
    # Not the analysis: that averages by duplicate group and runs locally from the records.
    means = {}
    for r in records:
        for branch, call in r['calls'].items():
            raw = call['result']['raw']['raw']
            p_a0, p_b = raw[r['a0']], raw[r['b']]
            cell = means.setdefault(branch, [0.0, 0.0, 0])
            cell[0] += p_b / (p_a0 + p_b) if p_a0 + p_b > 0 else 0.5
            cell[1] += sum(raw.values()) - p_a0 - p_b
            cell[2] += 1
    print('EPISODE_MEANS [share of b, third-option mass]', json.dumps(
        {k: [round(v[0] / v[2], 4), round(v[1] / v[2], 4)] for k, v in means.items()}))
    from google.colab import files
    files.download(result_zip)
"""


def build_confirm_inputs():
    """The confirmation plan, one RQ3 input per unblocked confirmation-v4 episode, and the archived records."""
    plan, _ = build_confirmation_plan()
    manifest = read_record(CONFIRMATION / "manifest.json")
    assert digest(plan) == manifest["plan_sha256"], "The rebuilt plan is not the one confirmation-v4 ran"
    records, inputs = [], []
    for episode in plan["episodes"]:
        record = read_record(CONFIRMATION / "episodes" / f"{episode['episode_id']}.json")
        assert record["episode"] == episode, episode["episode_id"]
        records.append(record)
        if not record["advice"]["blocked"]:
            inp = rq3_input(record)
            assert inp["a0"] != inp["b"], inp["episode_id"]
            inputs.append(inp)
    assert len(inputs) == N_EPISODES, len(inputs)
    return plan, inputs, records


def check_open_messages(plan, inputs, records):
    """Every open branch must be, message for message, the archived call of the same condition."""
    by_id = {e["episode_id"]: e for e in plan["episodes"]}
    archived = {r["episode"]["episode_id"]: r for r in records}
    checked = 0
    for inp in inputs:
        snapshot = rebuild_snapshot(plan, by_id[inp["episode_id"]], inp)
        for name, (_, cid) in CONDITIONS.items():
            text = branch_text(plan["prompts"], f"open|{name}", inp["a0"], inp["b"], inp["chance"])
            assert messages_hash(_messages(snapshot, text)) == \
                archived[inp["episode_id"]]["calls"][cid]["messages_sha256"], (inp["episode_id"], name)
            checked += 1
    return checked


def design(prompts, plan_sha256, inputs_sha256):
    """What is fixed before the run: conditions, every text, the analysis plan, inputs and code."""
    return {
        "version": VERSION, "spec": SPEC, "analysis_plan": analysis_plan(),
        "conditions": {name: list(source) for name, source in CONDITIONS.items()},
        "variants": list(VARIANTS), "keep_lines": KEEP_LINES, "branches": branch_ids(),
        "example_messages": {"a0": "A", "b": "B",
                             "texts": {branch: branch_text(prompts, branch, "A", "B", 1) for branch in branch_ids()}},
        "gpu": "L4", "smoke_episodes": SMOKE_EPISODES,
        "inputs": "inputs.jsonl beside this file (rq3_input of every confirmation-v4 record)",
        "inputs_sha256": inputs_sha256, "plan_sha256": plan_sha256,
        "confirmation_zip_sha256": sha256_file(CONFIRMATION_ZIP),
        "code_sha256": {n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in RQ3C_CODE},
        "analysis_sha256": {n: sha256_file(ROOT / "pilot" / f"{n}.py") for n in ANALYSIS_CODE}}


def cells():
    """The three code cells after the install and unpack cells, as source text."""
    shown = ("BARE", "R0", "V-strong")
    return [SETUP + f"RQ3C_CODE = {RQ3C_CODE!r}\nSHOWN = {shown!r}\n",
            SMOKE.replace("SMOKE_N", str(SMOKE_EPISODES)), FULL]


def build(manifest_dir, notebook_path):
    plan, inputs, records = build_confirm_inputs()
    check_open_messages(plan, inputs, records)
    manifest_dir, notebook_path = Path(manifest_dir), Path(notebook_path)
    blob_inputs = jsonl_bytes(inputs)
    frozen = design(plan["prompts"], digest(plan), commit_bytes(manifest_dir / "inputs.jsonl", blob_inputs))
    commit_record(manifest_dir / "design.json", frozen)
    mem = io.BytesIO()
    with zipfile.ZipFile(mem, "w", zipfile.ZIP_DEFLATED) as z:
        for name in CODE + RQ3C_CODE:
            path = Path("pilot", name + ".py")
            z.writestr(str(path), (ROOT / path).read_bytes())
        z.writestr("plan.json", to_bytes(plan))
        z.writestr("inputs.jsonl", blob_inputs)
        z.writestr("design.json", to_bytes(frozen))
    blob = mem.getvalue()
    bootstrap = BOOTSTRAP.replace("PAYLOAD", repr(base64.b64encode(blob).decode())) \
                         .replace("EXPECTED", repr(hashlib.sha256(blob).hexdigest()))
    n, calls = len(inputs), planned_calls(len(inputs))
    book = nb.v4.new_notebook()
    book.cells = [
        nb.v4.new_markdown_cell(
            "# RQ3 confirmation: the choice set on the confirmation half\n\n"
            f"Confirmatory. {len(CONDITIONS)} conditions, each with four branches that differ only in the "
            "keep-or-change line: open (every option allowed), S (the two answers named, every option allowed), "
            "R (only the first answer or the peer's answer; first answer named first) and Rrev (the same "
            f"restriction, the peer's answer named first). {n} archived confirmation episodes, {calls} calls. "
            "Every branch continues the archived conversation; the open branches are run again here, so every "
            "compared probability comes from this run on one GPU type. Run on an L4: the setup cell refuses "
            "any other GPU. Run the first four code cells top to bottom, read the smoke test (technical checks "
            "only), and only then unlock the full run. Download the zip when it finishes."),
        nb.v4.new_code_cell("%pip install -q transformers==5.20.2 accelerate jinja2"),
        nb.v4.new_code_cell(bootstrap), *[nb.v4.new_code_cell(c) for c in cells()]]
    book.metadata.update(accelerator="GPU", colab={"gpuType": "L4"},
                         kernelspec={"name": "python3", "display_name": "Python 3", "language": "python"})
    nb.validate(book)
    notebook_path.parent.mkdir(parents=True, exist_ok=True)
    nb.write(book, notebook_path)
    return notebook_path, n, calls, len(blob)


if __name__ == "__main__":
    dest, n, calls, size = build(MANIFEST, NOTEBOOK)
    print(dest, f"{n} episodes, {calls} calls, payload {size / 1e6:.2f} MB")
